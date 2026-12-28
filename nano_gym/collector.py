"""Concurrent RLVR rollout collector with group isolation, eligibility gating, and audit unification.

Implements five core runtime guarantees for reliable RLVR collection:
1. Strict GRPO group isolation (``RolloutGroupKey``): groups by ``run_id``,
   ``taskset``, ``task_id``, ``task_version``, ``environment_name``,
   controller-side ``task_fingerprint``, and ``group_instance_id`` so colliding
   task IDs never contaminate group advantages.
2. Orthogonal 4-way gating (Execution Status / Reward Validity / Evidence Health /
   Training Eligibility): infrastructure outages such as ``model_timeout`` or
   ``model_error`` remain ``eligible=False, retryable=True`` even when a verifier
   validly scores the untouched environment as ``0.0``.
3. Bounded physical in-flight transport concurrency & clean draining on exit.
4. Unified ``run_detailed`` + ``SnapshotVerifier`` execution so every collected
   real-model rollout can be exported as a standard offline-auditable JSONL.
5. End-to-end metadata propagation (model usage, finish_reason, logprobs, and
   prior attempt history) into rollout JSONL exports.
"""
from __future__ import annotations

import asyncio
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Sequence

from nano_gym.api import LIVE_MODEL_SCRIPT, SnapshotVerifier
from nano_gym.contracts import EpisodeKey, EpisodeRecord, Task
from nano_gym.engine import EpisodeRunner
from nano_gym.environment import Environment
from nano_gym.events import Event
from nano_gym.model import ModelAdapter
from nano_gym.openai_adapter import InFlightMetrics, InFlightTransportLimiter
from nano_gym.storage import (
    StoredEpisode,
    VerificationSnapshot,
    append_jsonl,
    current_provenance,
)
from nano_gym.verifier import Verifier

RETRYABLE_INFRA_STOP_REASONS = frozenset({
    "model_timeout",
    "model_error",
    "model_session_error",
    "tool_timeout",
    "tool_execution_error",
})


@dataclass(frozen=True)
class RolloutGroupKey:
    """Unique conditioning identity for GRPO group-relative normalization."""
    run_id: str
    taskset: str
    task_id: str
    task_version: str
    environment_name: str
    task_fingerprint: str
    group_instance_id: str


@dataclass(frozen=True)
class TrainingEligibility:
    """Explicit training gate, orthogonal to execution status and verifier score."""
    eligible: bool
    reason: str
    retryable: bool
    policy_version: str = "nano-gym.eligibility/1"


def compute_task_fingerprint(task: Task) -> str:
    """Controller-side SHA-256 fingerprint binding prompt, tools, environment, and private spec."""
    payload = {
        "environment_name": task.environment_name,
        "task_version": task.task_version,
        "public": {
            "prompt": task.public.prompt,
            "tools_allowed": list(task.public.tools_allowed),
        },
        "private": {
            "expected_final_state": task.private.expected_final_state,
            "scoring_rule": task.private.scoring_rule,
        },
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def evaluate_training_eligibility(
    record: EpisodeRecord,
    *,
    retry_on_masked: bool = True,
) -> TrainingEligibility:
    """Decide whether an EpisodeRecord may enter RL policy updates and whether to retry.

    Separates four orthogonal dimensions:
      - Execution status (did the agent loop suffer an infra/protocol failure?)
      - Reward validity (did the verifier produce a valid unmasked score?)
      - Evidence health (is the EventJournal <-> Trajectory projection healthy?)
      - Training eligibility (is this sample safe for policy gradient updates?)
    """
    if record.failure is not None:
        return TrainingEligibility(
            eligible=False,
            reason=f"episode_failure:{record.failure.stage}:{record.failure.kind}",
            retryable=not record.failure.terminal,
        )

    if record.execution.status == "failed":
        stop = record.execution.stop_reason
        if stop in RETRYABLE_INFRA_STOP_REASONS:
            return TrainingEligibility(
                eligible=False,
                reason=f"infra_failure:{stop}",
                retryable=True,
            )
        return TrainingEligibility(
            eligible=False,
            reason=f"execution_failure:{stop}",
            retryable=False,
        )

    verification = record.verification
    if verification is None or not verification.measurement_valid or verification.mask_sample:
        kind = verification.failure_kind if (verification and verification.failure_kind) else "unscoreable"
        return TrainingEligibility(
            eligible=False,
            reason=f"measurement_masked:{kind}",
            retryable=bool(retry_on_masked),
        )

    verdict = (record.evidence_health or {}).get("verdict", "missing")
    if verdict != "healthy":
        return TrainingEligibility(
            eligible=False,
            reason=f"evidence_{verdict}",
            retryable=False,
        )

    if record.cleanup_failures:
        return TrainingEligibility(
            eligible=True,
            reason="eligible_with_cleanup_warning",
            retryable=False,
        )

    return TrainingEligibility(
        eligible=True,
        reason="eligible",
        retryable=False,
    )


@dataclass(frozen=True)
class AttemptTrace:
    """Audit and metadata snapshot for a single physical attempt."""
    record: EpisodeRecord
    training_eligibility: TrainingEligibility
    call_metadata: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_key": asdict(self.record.identity),
            "capture_id": self.record.identity.capture_id,
            "execution": asdict(self.record.execution),
            "verification": asdict(self.record.verification) if self.record.verification is not None else None,
            "failure": asdict(self.record.failure) if self.record.failure is not None else None,
            "training_eligibility": asdict(self.training_eligibility),
            "call_metadata": list(self.call_metadata),
        }


@dataclass(frozen=True)
class RolloutSample:
    """One logical rollout bound to its final EpisodeRecord, retries, metadata, and GRPO advantage."""
    task_id: str
    group_key: RolloutGroupKey
    group_index: int
    record: EpisodeRecord
    reward: float | None
    mask_sample: bool
    measurement_valid: bool
    evidence_healthy: bool
    training_eligibility: TrainingEligibility
    advantage: float | None = None
    attempts_used: int = 1
    attempt_history: tuple[EpisodeRecord, ...] = ()
    attempt_traces: tuple[AttemptTrace, ...] = ()
    call_metadata: tuple[dict[str, Any], ...] = ()
    journal: tuple[Event, ...] = ()
    authority: VerificationSnapshot | None = None
    stored_episode: StoredEpisode | None = None

    def to_rl_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "nano-gym.rollout-export/2",
            "episode_key": asdict(self.record.identity),
            "capture_id": self.record.identity.capture_id,
            "group_key": asdict(self.group_key),
            "task_id": self.task_id,
            "group_index": self.group_index,
            "attempts_used": self.attempts_used,
            "reward": self.reward,
            "advantage": self.advantage,
            "mask_sample": self.mask_sample,
            "measurement_valid": self.measurement_valid,
            "evidence_healthy": self.evidence_healthy,
            "training_eligibility": asdict(self.training_eligibility),
            "execution": asdict(self.record.execution),
            "trajectory": self.record.trajectory,
            "call_metadata": list(self.call_metadata),
            "attempt_history": [trace.to_dict() for trace in self.attempt_traces],
            "authority_snapshot": asdict(self.authority) if self.authority is not None else None,
            "failure": asdict(self.record.failure) if self.record.failure is not None else None,
        }


@dataclass(frozen=True)
class TaskGroupSummary:
    """Group-level reward, eligibility, and masking statistics for one RolloutGroupKey."""
    task_id: str
    group_key: RolloutGroupKey
    total_rollouts: int
    total_attempts: int
    valid_unmasked: int
    masked_count: int
    eligible_count: int
    ineligible_count: int
    contaminated_if_unfiltered_count: int
    mean_reward: float | None
    std_reward: float | None
    healthy_count: int


@dataclass(frozen=True)
class RolloutBatchReport:
    """Aggregated concurrent rollout collection output with GRPO advantages and audit links."""
    samples: tuple[RolloutSample, ...]
    groups: tuple[TaskGroupSummary, ...]
    total_rollouts: int
    total_attempts: int
    valid_unmasked: int
    masked_count: int
    eligible_count: int
    ineligible_count: int
    contaminated_if_unfiltered_count: int
    healthy_count: int
    inflight_metrics: InFlightMetrics | None = None

    def write_rl_jsonl(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as fh:
            for sample in self.samples:
                fh.write(json.dumps(sample.to_rl_dict(), ensure_ascii=False, allow_nan=False) + "\n")
        return target

    def write_audit_jsonl(self, path: str | Path) -> Path:
        """Write offline-auditable StoredEpisode envelopes (compatible with ``nano-gym audit``)."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            target.unlink()
        for sample in self.samples:
            if sample.stored_episode is None:
                raise ValueError(f"Rollout {sample.record.identity.capture_id} has no StoredEpisode envelope")
            append_jsonl(target, sample.stored_episode)
        return target


class RolloutCollector:
    """Asynchronous concurrent rollout collector with group isolation, eligibility gating & audit."""

    def __init__(
        self,
        environment: Environment,
        verifier: Verifier,
        *,
        max_concurrency: int = 8,
        max_inflight_requests: int | None = None,
        drain_inflight_on_exit: bool = True,
        **runner_limits: Any,
    ):
        if type(max_concurrency) is not int or max_concurrency < 1:
            raise ValueError("max_concurrency must be a positive integer")
        if max_inflight_requests is not None and (type(max_inflight_requests) is not int or max_inflight_requests < 1):
            raise ValueError("max_inflight_requests must be a positive integer")
        self.environment = environment
        self.verifier = verifier
        self.max_concurrency = max_concurrency
        self.max_inflight_requests = max_inflight_requests
        self.drain_inflight_on_exit = drain_inflight_on_exit
        self.runner_limits = dict(runner_limits)

    async def collect(
        self,
        tasks: Sequence[Task],
        model: ModelAdapter,
        *,
        group_size: int = 1,
        max_retries: int = 0,
        retry_on_masked: bool = True,
        eps: float = 1e-8,
        record_audit_envelopes: bool = True,
        code_revision: str | None = None,
    ) -> RolloutBatchReport:
        if type(group_size) is not int or group_size < 1:
            raise ValueError("group_size must be a positive integer")
        if type(max_retries) is not int or max_retries < 0:
            raise ValueError("max_retries must be a non-negative integer")
        if eps < 0:
            raise ValueError("eps must be non-negative")

        semaphore = asyncio.Semaphore(self.max_concurrency)
        provenance = current_provenance(code_revision) if record_audit_envelopes else None
        inflight_cap = self.max_inflight_requests if self.max_inflight_requests is not None else self.max_concurrency

        limiter_ctx = (
            model.bind_inflight_limiter(InFlightTransportLimiter(inflight_cap))
            if hasattr(model, "bind_inflight_limiter")
            else nullcontext(None)
        )

        async def _run_one(task: Task, group_key: RolloutGroupKey, group_index: int) -> RolloutSample:
            rollout_id = (
                task.key.rollout_id
                if group_size == 1
                else f"{task.key.rollout_id}.g{group_index}"
            )
            prior_attempts: list[EpisodeRecord] = []
            prior_traces: list[AttemptTrace] = []
            final_run = None
            final_snapshot: VerificationSnapshot | None = None
            final_eligibility: TrainingEligibility | None = None
            final_task: Task | None = None

            for retry_idx in range(max_retries + 1):
                attempt_num = task.key.attempt + retry_idx
                scoped_key = EpisodeKey(
                    run_id=task.key.run_id,
                    taskset=task.key.taskset,
                    task_id=task.key.task_id,
                    rollout_id=rollout_id,
                    attempt=attempt_num,
                )
                scoped_task = replace(task, key=scoped_key)
                observer = SnapshotVerifier(self.verifier)
                runner = EpisodeRunner(self.environment, observer, **self.runner_limits)
                async with semaphore:
                    run_result = await runner.run_detailed(deepcopy(scoped_task), model)

                eligibility = evaluate_training_eligibility(
                    run_result.record, retry_on_masked=retry_on_masked,
                )
                if retry_idx < max_retries and not eligibility.eligible and eligibility.retryable:
                    prior_attempts.append(run_result.record)
                    prior_traces.append(AttemptTrace(
                        record=run_result.record,
                        training_eligibility=eligibility,
                        call_metadata=run_result.call_metadata,
                    ))
                    continue

                final_run = run_result
                final_snapshot = observer.snapshot
                final_eligibility = eligibility
                final_task = scoped_task
                break

            assert final_run is not None
            assert final_eligibility is not None
            assert final_task is not None
            record = final_run.record
            verification = record.verification
            if verification is not None:
                reward = verification.reward
                valid = verification.measurement_valid
                masked = verification.mask_sample
            else:
                reward = None
                valid = False
                masked = True

            healthy = bool(record.evidence_health and record.evidence_health.get("verdict") == "healthy")
            stored = (
                StoredEpisode(
                    deepcopy(final_task),
                    LIVE_MODEL_SCRIPT,
                    provenance,
                    record,
                    final_run.journal,
                    final_snapshot if final_snapshot is not None else VerificationSnapshot("not_reached"),
                )
                if provenance is not None
                else None
            )
            return RolloutSample(
                task_id=task.key.task_id,
                group_key=group_key,
                group_index=group_index,
                record=record,
                reward=reward,
                mask_sample=masked,
                measurement_valid=valid,
                evidence_healthy=healthy,
                training_eligibility=final_eligibility,
                attempts_used=len(prior_attempts) + 1,
                attempt_history=tuple(prior_attempts),
                attempt_traces=tuple(prior_traces),
                call_metadata=final_run.call_metadata,
                journal=final_run.journal,
                authority=final_snapshot,
                stored_episode=stored,
            )

        task_entries: list[tuple[Task, RolloutGroupKey]] = []
        for task_index, task in enumerate(tasks):
            group_key = RolloutGroupKey(
                run_id=task.key.run_id,
                taskset=task.key.taskset,
                task_id=task.key.task_id,
                task_version=task.task_version,
                environment_name=task.environment_name,
                task_fingerprint=compute_task_fingerprint(task),
                group_instance_id=f"{task.key.rollout_id}#{task_index}",
            )
            task_entries.append((task, group_key))

        inflight_metrics: InFlightMetrics | None = None
        with limiter_ctx as active_limiter:
            try:
                jobs = [
                    _run_one(task, group_key, idx)
                    for task, group_key in task_entries
                    for idx in range(group_size)
                ]
                raw_samples = await asyncio.gather(*jobs)
            finally:
                if active_limiter is not None:
                    if self.drain_inflight_on_exit:
                        await active_limiter.wait_drained()
                    inflight_metrics = active_limiter.metrics()

        # Group strictly by RolloutGroupKey while preserving input order.
        grouped: dict[RolloutGroupKey, list[RolloutSample]] = {}
        for sample in raw_samples:
            grouped.setdefault(sample.group_key, []).append(sample)

        normalized_samples: list[RolloutSample] = []
        group_summaries: list[TaskGroupSummary] = []

        for group_key, items in grouped.items():
            eligible_rewards = [
                s.reward for s in items
                if s.training_eligibility.eligible and s.reward is not None
            ]
            if eligible_rewards:
                mean_r = sum(eligible_rewards) / len(eligible_rewards)
                var_r = sum((r - mean_r) ** 2 for r in eligible_rewards) / len(eligible_rewards)
                std_r = math.sqrt(var_r)
            else:
                mean_r = None
                std_r = None

            for s in items:
                if s.training_eligibility.eligible and s.reward is not None and mean_r is not None:
                    adv = 0.0 if (std_r is None or std_r == 0.0) else (s.reward - mean_r) / (std_r + eps)
                    normalized_samples.append(replace(s, advantage=adv))
                else:
                    # Ineligible / masked / infra-failed rollouts never receive a training advantage.
                    normalized_samples.append(replace(s, advantage=None))

            valid_unmasked = sum(1 for s in items if s.measurement_valid and not s.mask_sample and s.reward is not None)
            eligible_count = len(eligible_rewards)
            contaminated_if_unfiltered = sum(
                1 for s in items
                if (s.measurement_valid and not s.mask_sample and s.reward is not None)
                and not s.training_eligibility.eligible
            )
            group_summaries.append(TaskGroupSummary(
                task_id=group_key.task_id,
                group_key=group_key,
                total_rollouts=len(items),
                total_attempts=sum(s.attempts_used for s in items),
                valid_unmasked=valid_unmasked,
                masked_count=len(items) - valid_unmasked,
                eligible_count=eligible_count,
                ineligible_count=len(items) - eligible_count,
                contaminated_if_unfiltered_count=contaminated_if_unfiltered,
                mean_reward=mean_r,
                std_reward=std_r,
                healthy_count=sum(1 for s in items if s.evidence_healthy),
            ))

        total = len(normalized_samples)
        total_attempts = sum(g.total_attempts for g in group_summaries)
        valid_total = sum(g.valid_unmasked for g in group_summaries)
        eligible_total = sum(g.eligible_count for g in group_summaries)
        contaminated_total = sum(g.contaminated_if_unfiltered_count for g in group_summaries)
        healthy_total = sum(g.healthy_count for g in group_summaries)
        return RolloutBatchReport(
            samples=tuple(normalized_samples),
            groups=tuple(group_summaries),
            total_rollouts=total,
            total_attempts=total_attempts,
            valid_unmasked=valid_total,
            masked_count=total - valid_total,
            eligible_count=eligible_total,
            ineligible_count=total - eligible_total,
            contaminated_if_unfiltered_count=contaminated_total,
            healthy_count=healthy_total,
            inflight_metrics=inflight_metrics,
        )

"""Concurrent RLVR rollout collector with mask-safe GRPO group normalization.

Mirrors the rollout collection boundary of NVIDIA NeMo Gym: expands tasks into
K rollouts per prompt, executes episodes concurrently with bounded concurrency,
excludes masked/unscoreable episodes from reward statistics, and exports
RL-ready JSONL records for GRPO / policy-gradient trainers.
"""
from __future__ import annotations

import asyncio
from dataclasses import asdict, dataclass, replace
import json
import math
from pathlib import Path
from typing import Any, Sequence

from nano_gym.contracts import EpisodeKey, EpisodeRecord, Task
from nano_gym.engine import EpisodeRunner
from nano_gym.environment import Environment
from nano_gym.model import ModelAdapter
from nano_gym.verifier import Verifier


@dataclass(frozen=True)
class RolloutSample:
    """One collected rollout bound to its EpisodeRecord and GRPO advantage."""
    task_id: str
    group_index: int
    record: EpisodeRecord
    reward: float | None
    mask_sample: bool
    measurement_valid: bool
    evidence_healthy: bool
    advantage: float | None = None

    def to_rl_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "nano-gym.rl-rollout/1",
            "episode_key": asdict(self.record.identity),
            "task_id": self.task_id,
            "group_index": self.group_index,
            "reward": self.reward,
            "advantage": self.advantage,
            "mask_sample": self.mask_sample,
            "measurement_valid": self.measurement_valid,
            "evidence_healthy": self.evidence_healthy,
            "execution": asdict(self.record.execution),
            "trajectory": self.record.trajectory,
            "failure": asdict(self.record.failure) if self.record.failure is not None else None,
        }


@dataclass(frozen=True)
class TaskGroupSummary:
    """Group-level reward and masking statistics for one prompt/task."""
    task_id: str
    total_rollouts: int
    valid_unmasked: int
    masked_count: int
    mean_reward: float | None
    std_reward: float | None
    healthy_count: int


@dataclass(frozen=True)
class RolloutBatchReport:
    """Aggregated concurrent rollout collection output with GRPO advantages."""
    samples: tuple[RolloutSample, ...]
    groups: tuple[TaskGroupSummary, ...]
    total_rollouts: int
    valid_unmasked: int
    masked_count: int
    healthy_count: int

    def write_rl_jsonl(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as fh:
            for sample in self.samples:
                fh.write(json.dumps(sample.to_rl_dict(), ensure_ascii=False, allow_nan=False) + "\n")
        return target


class RolloutCollector:
    """Asynchronous concurrent rollout collector with GRPO group normalization."""

    def __init__(
        self,
        environment: Environment,
        verifier: Verifier,
        *,
        max_concurrency: int = 8,
        **runner_limits: Any,
    ):
        if type(max_concurrency) is not int or max_concurrency < 1:
            raise ValueError("max_concurrency must be a positive integer")
        self.environment = environment
        self.verifier = verifier
        self.max_concurrency = max_concurrency
        self.runner_limits = dict(runner_limits)

    async def collect(
        self,
        tasks: Sequence[Task],
        model: ModelAdapter,
        *,
        group_size: int = 1,
        eps: float = 1e-8,
    ) -> RolloutBatchReport:
        if type(group_size) is not int or group_size < 1:
            raise ValueError("group_size must be a positive integer")
        if eps < 0:
            raise ValueError("eps must be non-negative")

        semaphore = asyncio.Semaphore(self.max_concurrency)
        runner = EpisodeRunner(self.environment, self.verifier, **self.runner_limits)

        async def _run_one(task: Task, group_index: int) -> RolloutSample:
            rollout_id = (
                task.key.rollout_id
                if group_size == 1
                else f"{task.key.rollout_id}.g{group_index}"
            )
            scoped_key = EpisodeKey(
                run_id=task.key.run_id,
                taskset=task.key.taskset,
                task_id=task.key.task_id,
                rollout_id=rollout_id,
                attempt=task.key.attempt,
            )
            scoped_task = replace(task, key=scoped_key)
            async with semaphore:
                record = await runner.run(scoped_task, model)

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
            return RolloutSample(
                task_id=task.key.task_id,
                group_index=group_index,
                record=record,
                reward=reward,
                mask_sample=masked,
                measurement_valid=valid,
                evidence_healthy=healthy,
            )

        jobs = [
            _run_one(task, idx)
            for task in tasks
            for idx in range(group_size)
        ]
        raw_samples = await asyncio.gather(*jobs)

        # Group by (task_id) while preserving input order for GRPO normalization.
        grouped: dict[str, list[RolloutSample]] = {}
        for sample in raw_samples:
            grouped.setdefault(sample.task_id, []).append(sample)

        normalized_samples: list[RolloutSample] = []
        group_summaries: list[TaskGroupSummary] = []

        for task_id, items in grouped.items():
            valid_rewards = [
                s.reward for s in items
                if s.measurement_valid and not s.mask_sample and s.reward is not None
            ]
            if valid_rewards:
                mean_r = sum(valid_rewards) / len(valid_rewards)
                var_r = sum((r - mean_r) ** 2 for r in valid_rewards) / len(valid_rewards)
                std_r = math.sqrt(var_r)
            else:
                mean_r = None
                std_r = None

            for s in items:
                if s.measurement_valid and not s.mask_sample and s.reward is not None and mean_r is not None:
                    adv = 0.0 if (std_r is None or std_r == 0.0) else (s.reward - mean_r) / (std_r + eps)
                    normalized_samples.append(replace(s, advantage=adv))
                else:
                    # Masked / invalid measurements never receive a training advantage.
                    normalized_samples.append(replace(s, advantage=None))

            group_summaries.append(TaskGroupSummary(
                task_id=task_id,
                total_rollouts=len(items),
                valid_unmasked=len(valid_rewards),
                masked_count=len(items) - len(valid_rewards),
                mean_reward=mean_r,
                std_reward=std_r,
                healthy_count=sum(1 for s in items if s.evidence_healthy),
            ))

        total = len(normalized_samples)
        valid_total = sum(g.valid_unmasked for g in group_summaries)
        healthy_total = sum(g.healthy_count for g in group_summaries)
        return RolloutBatchReport(
            samples=tuple(normalized_samples),
            groups=tuple(group_summaries),
            total_rollouts=total,
            valid_unmasked=valid_total,
            masked_count=total - valid_total,
            healthy_count=healthy_total,
        )

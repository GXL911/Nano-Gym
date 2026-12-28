"""Concurrent GRPO rollout collection demo on the real SQLite ledger environment."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
import tempfile

from nano_gym.collector import RolloutCollector
from nano_gym.contracts import ModelDecision, ToolCall
from nano_gym.environments.sqlite_sandbox import (
    SQLiteEnvironment,
    SQLiteVerifier,
    sqlite_ledger_task,
)


class _MixedPolicyModel:
    """Emits 4 distinct rollout trajectories across a GRPO group of size 4."""

    def __init__(self) -> None:
        self._rollout_counter = 0

    def new_episode(self):
        idx = self._rollout_counter
        self._rollout_counter += 1
        return _MixedSession(idx)


class _MixedSession:
    def __init__(self, idx: int) -> None:
        self.idx = idx
        self.step = 0

    async def generate(self, history, tools):
        self.step += 1
        # Rollouts 0 & 1: valid SQL transfer -> reward = 1.0
        if self.idx in (0, 1):
            if self.step == 1:
                return ModelDecision("m1", (
                    ToolCall("t1", "execute_sql", json.dumps({"sql": "UPDATE accounts SET balance = balance - 150 WHERE name = 'alice'"})),
                    ToolCall("t2", "execute_sql", json.dumps({"sql": "UPDATE accounts SET balance = balance + 150 WHERE name = 'bob'"})),
                    ToolCall("t3", "execute_sql", json.dumps({"sql": "INSERT INTO transfers (from_acct, to_acct, amount) VALUES ('alice', 'bob', 150)"})),
                ))
            return ModelDecision("m2", final_text="Transfer complete.")
        # Rollout 2: false text claim without executing SQL -> valid reward = 0.0
        return ModelDecision("m1", final_text="Transferred 150 from alice to bob!")


class _FlakyVerifier(SQLiteVerifier):
    """Simulates a measurement outage on rollout .g3 -> reward=None, mask_sample=True."""

    async def verify(self, public, private, state, trace=None):
        if state.key.rollout_id.endswith(".g3"):
            raise RuntimeError("simulated verifier outage")
        return await super().verify(public, private, state, trace)


async def _main() -> None:
    collector = RolloutCollector(
        SQLiteEnvironment(),
        _FlakyVerifier(),
        max_concurrency=4,
    )
    report = await collector.collect([sqlite_ledger_task()], _MixedPolicyModel(), group_size=4)
    with tempfile.TemporaryDirectory() as tmp:
        out_path = report.write_rl_jsonl(Path(tmp) / "rl_rollouts.jsonl")
        audit_path = report.write_audit_jsonl(Path(tmp) / "audit_episodes.jsonl")
        lines = out_path.read_text(encoding="utf-8").splitlines()
        audit_lines = audit_path.read_text(encoding="utf-8").splitlines()

    summary = {
        "total_rollouts": report.total_rollouts,
        "valid_unmasked": report.valid_unmasked,
        "eligible_count": report.eligible_count,
        "masked_count": report.masked_count,
        "contaminated_if_unfiltered_count": report.contaminated_if_unfiltered_count,
        "healthy_count": report.healthy_count,
        "jsonl_rows": len(lines),
        "audit_rows": len(audit_lines),
        "group_summary": {
            "task_id": report.groups[0].task_id,
            "taskset": report.groups[0].group_key.taskset,
            "mean_reward": round(report.groups[0].mean_reward, 4),
            "std_reward": round(report.groups[0].std_reward, 4),
        },
        "samples": [{
            "rollout_id": s.record.identity.rollout_id,
            "reward": s.reward,
            "eligible": s.training_eligibility.eligible,
            "eligibility_reason": s.training_eligibility.reason,
            "mask_sample": s.mask_sample,
            "advantage": None if s.advantage is None else round(s.advantage, 4),
        } for s in report.samples],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    asyncio.run(_main())

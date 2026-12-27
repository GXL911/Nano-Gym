"""Nano-Gym: zero-dependency agent evaluation and RLVR rollout runtime."""

from nano_gym.api import capture, run
from nano_gym.collector import RolloutBatchReport, RolloutCollector, RolloutSample, TaskGroupSummary
from nano_gym.environments.sqlite_sandbox import (
    SQLiteEnvironment,
    SQLiteVerifier,
    sqlite_ledger_task,
)
from nano_gym.openai_adapter import ModelCallMetadata, OpenAICompatibleModel

__all__ = [
    "ModelCallMetadata",
    "OpenAICompatibleModel",
    "RolloutBatchReport",
    "RolloutCollector",
    "RolloutSample",
    "SQLiteEnvironment",
    "SQLiteVerifier",
    "TaskGroupSummary",
    "capture",
    "run",
    "sqlite_ledger_task",
]

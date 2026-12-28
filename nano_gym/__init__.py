"""Nano-Gym: zero-dependency agent evaluation and RLVR rollout runtime."""

from nano_gym.api import capture, capture_model, run
from nano_gym.collector import (
    AttemptTrace,
    RolloutBatchReport,
    RolloutCollector,
    RolloutGroupKey,
    RolloutSample,
    TaskGroupSummary,
    TrainingEligibility,
    compute_task_fingerprint,
    evaluate_training_eligibility,
)
from nano_gym.environments.sqlite_sandbox import (
    SQLiteEnvironment,
    SQLiteVerifier,
    sqlite_ledger_task,
)
from nano_gym.openai_adapter import (
    InFlightMetrics,
    InFlightTransportLimiter,
    ModelCallMetadata,
    OpenAICompatibleModel,
)

__all__ = [
    "AttemptTrace",
    "InFlightMetrics",
    "InFlightTransportLimiter",
    "ModelCallMetadata",
    "OpenAICompatibleModel",
    "RolloutBatchReport",
    "RolloutCollector",
    "RolloutGroupKey",
    "RolloutSample",
    "SQLiteEnvironment",
    "SQLiteVerifier",
    "TaskGroupSummary",
    "TrainingEligibility",
    "capture",
    "capture_model",
    "compute_task_fingerprint",
    "evaluate_training_eligibility",
    "run",
    "sqlite_ledger_task",
]

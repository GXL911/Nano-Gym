"""Seed -> Agent Loop -> Verify -> Close. No environment-specific branches."""
from dataclasses import dataclass

from nano_gym.contracts import EpisodeFailure, EpisodeRecord, ExecutionSummary, Task, VerificationResult
from nano_gym.environment import Environment
from nano_gym.harness import AgentHarness, HarnessResult
from nano_gym.model import ModelAdapter
from nano_gym.tools import ToolExecutor
from nano_gym.verifier import Verifier


@dataclass(frozen=True)
class EpisodeRun:
    """P1 inspection only: closed state and debug history, not a canonical trace.

    The state is a mutable diagnostic object. EpisodeRecord remains the normal
    return type of run(); P2 will own persistent, correlated evidence.
    """
    record: EpisodeRecord
    state: object | None
    harness: HarnessResult | None


class EpisodeRunner:
    def __init__(
        self, environment: Environment, verifier: Verifier, *,
        max_model_calls: int = 8, max_tool_calls: int = 16,
    ):
        self.environment = environment
        self.verifier = verifier
        self.harness = AgentHarness(max_model_calls, max_tool_calls)

    async def run(self, task: Task, model: ModelAdapter) -> EpisodeRecord:
        return (await self.run_detailed(task, model)).record

    async def run_detailed(self, task: Task, model: ModelAdapter) -> EpisodeRun:
        execution = ExecutionSummary("failed", "not_started", 0, 0)
        if task.environment_name != self.environment.name:
            return EpisodeRun(EpisodeRecord(
                task.key, ExecutionSummary("failed", "environment_mismatch", 0, 0),
                failure=EpisodeFailure("admission", "environment_mismatch",
                                       "task and environment names differ", True),
            ), None, None)
        try:
            state = await self.environment.seed(task.key, task.public)
        except Exception as exc:
            return EpisodeRun(EpisodeRecord(
                task.key, ExecutionSummary("failed", "seed_error", 0, 0),
                failure=EpisodeFailure("seed", type(exc).__name__, str(exc) or type(exc).__name__, True),
            ), None, None)

        cleanup_failures: list[EpisodeFailure] = []
        harness_result = None
        try:
            try:
                session = model.new_episode()
                if not callable(getattr(session, "generate", None)):
                    raise TypeError("new_episode must return a model session")
            except Exception as exc:
                harness_result = self._setup_failure("model_session_error", exc)
            if harness_result is None:
                try:
                    executor = ToolExecutor(self.environment.tool_schemas(state))
                except Exception as exc:
                    harness_result = self._setup_failure("tool_schema_error", exc)
            if harness_result is None:
                harness_result = await self.harness.run(task.public, session, state, self.environment, executor)
            execution = harness_result.execution
            try:
                verification = await self.verifier.verify(task.public, task.private, state, None)
                if not isinstance(verification, VerificationResult):
                    raise TypeError("verifier must return VerificationResult")
            except Exception as exc:
                verification = VerificationResult(
                    None, False, True, failure_kind="verifier_error",
                    failure_reason=f"{type(exc).__name__}: {str(exc) or type(exc).__name__}",
                )
        finally:
            # Cancellation propagates after this attempt. Do not catch BaseException.
            try:
                await self.environment.close(task.key, state)
            except Exception as exc:
                cleanup_failures.append(EpisodeFailure(
                    "cleanup", type(exc).__name__, str(exc) or type(exc).__name__, False,
                ))
        return EpisodeRun(EpisodeRecord(
            task.key, execution, verification=verification,
            cleanup_failures=tuple(cleanup_failures),
        ), state, harness_result)

    @staticmethod
    def _setup_failure(reason: str, exc: Exception) -> HarnessResult:
        return HarnessResult(
            ExecutionSummary("failed", reason, 0, 0), (),
            error_type=type(exc).__name__, error_reason=str(exc) or type(exc).__name__,
        )

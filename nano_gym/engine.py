"""Seed -> Agent Loop -> Verify -> Close. No environment-specific branches."""
from dataclasses import asdict, dataclass, is_dataclass
import sys
from typing import Any

from nano_gym.contracts import EpisodeFailure, EpisodeRecord, ExecutionSummary, Task, VerificationResult
from nano_gym.environment import Environment
from nano_gym.events import Event, EventJournal
from nano_gym.health import HealthChecker
from nano_gym.harness import AgentHarness, HarnessResult
from nano_gym.model import ModelAdapter
from nano_gym.openai_adapter import ACTIVE_MODEL_TIMEOUT_S
from nano_gym.tools import ToolExecutor
from nano_gym.timeouts import CallTimeoutError, await_call, validate_timeout
from nano_gym.trajectory import TrajectoryProjector
from nano_gym.verifier import Verifier


@dataclass(frozen=True)
class EpisodeRun:
    """Closed state/debug history plus a detached snapshot of recorded facts.

    The state is a mutable diagnostic object. EpisodeRecord remains the normal
    return type of run(). The journal is in memory; durable storage is P5.
    """
    record: EpisodeRecord
    state: object | None
    harness: HarnessResult | None
    journal: tuple[Event, ...] = ()
    call_metadata: tuple[dict[str, Any], ...] = ()


class EpisodeRunner:
    def __init__(
        self, environment: Environment, verifier: Verifier, *,
        max_model_calls: int = 8, max_tool_calls: int = 16,
        model_timeout_s: float | None = None, tool_timeout_s: float | None = None,
        verification_timeout_s: float | None = None, close_timeout_s: float | None = None,
    ):
        self.environment = environment
        self.verifier = verifier
        self.harness = AgentHarness(max_model_calls, max_tool_calls, model_timeout_s=model_timeout_s)
        self.tool_timeout_s = validate_timeout(tool_timeout_s)
        self.verification_timeout_s = validate_timeout(verification_timeout_s)
        self.close_timeout_s = validate_timeout(close_timeout_s)
        self.projector = TrajectoryProjector()
        self.health_checker = HealthChecker()

    async def run(self, task: Task, model: ModelAdapter) -> EpisodeRecord:
        return (await self.run_detailed(task, model)).record

    async def run_detailed(self, task: Task, model: ModelAdapter) -> EpisodeRun:
        journal = EventJournal(task.key)
        journal.append("episode_start", "runner", {
            "identity": asdict(task.key), "public": asdict(task.public),
            "limits": {
                "max_model_calls": self.harness.max_model_calls, "max_tool_calls": self.harness.max_tool_calls,
                "model_timeout_s": self.harness.model_timeout_s, "tool_timeout_s": self.tool_timeout_s,
                "verification_timeout_s": self.verification_timeout_s, "close_timeout_s": self.close_timeout_s,
            },
        })
        if task.environment_name != self.environment.name:
            failure = EpisodeFailure("admission", "environment_mismatch", "task and environment names differ", True)
            journal.append("admission_error", "runner", asdict(failure))
            return self._finish(task, ExecutionSummary("failed", "environment_mismatch", 0, 0),
                                journal, failure=failure)
        journal.append("seed_started", "runner", {})
        try:
            state = await self.environment.seed(task.key, task.public)
        except Exception as exc:
            failure = EpisodeFailure("seed", type(exc).__name__, str(exc) or type(exc).__name__, True)
            journal.append("seed_error", "runner", asdict(failure))
            return self._finish(task, ExecutionSummary("failed", "seed_error", 0, 0), journal, failure=failure)

        cleanup_failures: list[EpisodeFailure] = []
        harness_result = None
        session = None
        call_metadata: tuple[dict[str, Any], ...] = ()
        try:
            # Every fallible operation after successful seed is protected.
            journal.append("seed_completed", "runner", {})
            try:
                session = model.new_episode()
                if not callable(getattr(session, "generate", None)):
                    raise TypeError("new_episode must return a model session")
            except Exception as exc:
                harness_result = self._setup_failure("model_session_error", exc)
                journal.append("session_error", "runner", {"error_type": type(exc).__name__, "error_message": str(exc)})
            if harness_result is None:
                try:
                    executor = ToolExecutor(self.environment.tool_schemas(state), timeout_s=self.tool_timeout_s)
                except Exception as exc:
                    harness_result = self._setup_failure("tool_schema_error", exc)
                    journal.append("schema_error", "runner", {"error_type": type(exc).__name__, "error_message": str(exc)})
            if harness_result is None:
                timeout_token = ACTIVE_MODEL_TIMEOUT_S.set(self.harness.model_timeout_s)
                try:
                    harness_result = await self.harness.run(task.public, session, state, self.environment, executor, journal)
                finally:
                    ACTIVE_MODEL_TIMEOUT_S.reset(timeout_token)
            raw_meta = getattr(session, "call_metadata", None) if session is not None else None
            if raw_meta:
                call_metadata = tuple(
                    asdict(item) if is_dataclass(item) else dict(item)
                    for item in raw_meta
                )
            execution = harness_result.execution
            journal.append("agent_end", "runner", {
                "execution": asdict(execution), "error_type": harness_result.error_type,
                "error_reason": harness_result.error_reason,
            })
            journal.append("verify_started", "runner", {})
            # Read-only prefix projection is available before scoring. The final
            # projection below also includes verification and cleanup outcomes.
            before_verify = self._project(journal.snapshot(), journal.episode_id)
            try:
                verification = await await_call(
                    lambda: self.verifier.verify(task.public, task.private, state, before_verify),
                    self.verification_timeout_s, "verification",
                )
                if not isinstance(verification, VerificationResult):
                    raise TypeError("verifier must return VerificationResult")
            except Exception as exc:
                journal.append("verify_error", "runner", {"error_type": type(exc).__name__, "error_message": str(exc)})
                verification = VerificationResult(
                    None, False, True,
                    failure_kind="verifier_timeout" if isinstance(exc, CallTimeoutError) else "verifier_error",
                    failure_reason=f"{type(exc).__name__}: {str(exc) or type(exc).__name__}",
                )
            journal.append("verify", "runner", {"result": asdict(verification)})
        finally:
            # A logging error in cleanup must not replace an active exception
            # (including cancellation). With no active exception it is raised,
            # rather than returning a record with fabricated complete evidence.
            active_error = sys.exception()
            try:
                await self._close(task, state, journal, cleanup_failures)
            except Exception as audit_error:
                if active_error is None:
                    raise
                active_error.add_note(f"Cleanup evidence error: {type(audit_error).__name__}: {audit_error}")
        return self._finish(task, execution, journal, state=state, harness=harness_result,
                            verification=verification, cleanup_failures=tuple(cleanup_failures),
                            seeded=True, call_metadata=call_metadata)

    async def _close(self, task: Task, state: object, journal: EventJournal,
                     cleanup_failures: list[EpisodeFailure]) -> None:
        audit_errors: list[Exception] = []

        def observe(kind: str, payload: dict) -> None:
            try:
                journal.append(kind, "runner", payload)
            except Exception as exc:
                audit_errors.append(exc)

        observe("close_started", {})
        try:
            await await_call(lambda: self.environment.close(task.key, state), self.close_timeout_s, "close")
        except Exception as exc:
            timed_out = isinstance(exc, CallTimeoutError)
            cleanup_failures.append(EpisodeFailure(
                "cleanup", "close_timeout" if timed_out else type(exc).__name__, str(exc) or type(exc).__name__, False,
            ))
            observe("close_result", {"status": "timeout" if timed_out else "failed", "error_type": type(exc).__name__})
        else:
            observe("close_result", {"status": "completed", "error_type": None})
        if audit_errors:
            raise audit_errors[0]

    def _project(self, events: tuple[Event, ...], episode_id: str) -> dict:
        try:
            return self.projector.project(events, episode_id)
        except Exception as exc:
            # Explicit failure view, never an empty view presented as complete.
            return {
                "schema_version": "0.1", "episode_id": episode_id,
                "projection_status": "failed", "recorded_event_count": len(events),
                "model_calls": [], "tool_calls": [], "conversation": [], "lifecycle": [],
                "gaps": [{"code": "trajectory_projection_failed", "severity": "unhealthy",
                          "source_event_ids": [event.event_id for event in events],
                          "error_type": type(exc).__name__}],
            }

    def _finish(
        self, task: Task, execution: ExecutionSummary, journal: EventJournal, *,
        state: object | None = None, harness: HarnessResult | None = None,
        verification: VerificationResult | None = None, failure: EpisodeFailure | None = None,
        cleanup_failures: tuple[EpisodeFailure, ...] = (), seeded: bool = False,
        call_metadata: tuple[dict[str, Any], ...] = (),
    ) -> EpisodeRun:
        journal.append("episode_end", "runner", {
            "event_count_before_end": len(journal), "execution": asdict(execution), "seeded": seeded,
            "verification": asdict(verification) if verification is not None else None,
            "failure": asdict(failure) if failure is not None else None,
            "cleanup_failures": [asdict(error) for error in cleanup_failures],
        })
        events = journal.snapshot()
        trace = self._project(events, journal.episode_id)
        health = self.health_checker.check(events, trace)
        return EpisodeRun(EpisodeRecord(
            task.key, execution, verification=verification, failure=failure,
            cleanup_failures=cleanup_failures, trajectory=trace, evidence_health=health,
        ), state, harness, events, call_metadata)

    @staticmethod
    def _setup_failure(reason: str, exc: Exception) -> HarnessResult:
        return HarnessResult(
            ExecutionSummary("failed", reason, 0, 0), (),
            error_type=type(exc).__name__, error_reason=str(exc) or type(exc).__name__,
        )

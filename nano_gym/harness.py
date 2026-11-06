"""A bounded, sequential Agent Loop. It never receives PrivateSpec."""
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from typing import Any

from nano_gym.contracts import ExecutionSummary, ModelDecision, PublicTask
from nano_gym.environment import Environment
from nano_gym.events import EventJournal
from nano_gym.model import ModelSession
from nano_gym.timeouts import CallTimeoutError, await_call, validate_timeout
from nano_gym.tools import ToolExecutor, not_executed


@dataclass(frozen=True)
class HarnessResult:
    execution: ExecutionSummary
    history: tuple[dict[str, Any], ...]
    final_text: str | None = None
    error_type: str | None = None
    error_reason: str | None = None


class AgentHarness:
    def __init__(self, max_model_calls: int = 8, max_tool_calls: int = 16, *, model_timeout_s: float | None = None):
        for count in (max_model_calls, max_tool_calls):
            if type(count) is not int or count < 0:
                raise ValueError("call budgets must be non-negative integers")
        self.max_model_calls = max_model_calls
        self.max_tool_calls = max_tool_calls
        self.model_timeout_s = validate_timeout(model_timeout_s)

    async def run(
        self, public: PublicTask, model: ModelSession, state: object,
        environment: Environment, executor: ToolExecutor,
        journal: EventJournal | None = None,
    ) -> HarnessResult:
        history: list[dict[str, Any]] = [{"role": "user", "content": public.prompt}]
        model_calls = tool_calls = 0
        model_ids: set[str] = set()
        tool_ids: set[str] = set()
        invocation_id = None

        def record(kind: str, payload: dict, model_id: str | None = None, tool_id: str | None = None) -> None:
            if journal is not None:
                journal.append(kind, "harness", payload, invocation_id=invocation_id,
                               model_call_id=model_id, tool_call_id=tool_id)

        def skip(call, error_type: str, reason: str, model_id: str) -> None:
            observation = not_executed(call, error_type, reason)
            history.append(observation.to_history())
            record("tool_not_executed", asdict(observation), model_id, call.tool_call_id)

        def finish(status: str, reason: str, final: str | None = None,
                   error: Exception | None = None) -> HarnessResult:
            return HarnessResult(
                ExecutionSummary(status, reason, model_calls, tool_calls),
                tuple(deepcopy(history)), final,
                type(error).__name__ if error else None,
                (str(error) or type(error).__name__) if error else None,
            )

        try:
            tools = executor.visible_schemas(public.tools_allowed)
            while model_calls < self.max_model_calls:
                model_calls += 1  # Count attempts, including calls that raise.
                invocation_id = f"model-{model_calls}"
                record("model_call", {"history": history, "tools": tools})
                try:
                    decision = await await_call(
                        lambda: model.generate(deepcopy(history), deepcopy(tools)), self.model_timeout_s, "model",
                    )
                except Exception as exc:
                    record("model_error", {"error_type": type(exc).__name__, "error_message": str(exc)})
                    return finish("failed", "model_timeout" if isinstance(exc, CallTimeoutError) else "model_error", error=exc)
                if not isinstance(decision, ModelDecision):
                    record("model_error", {"error_type": "TypeError", "returned_type": type(decision).__name__,
                                           "error_message": "model must return ModelDecision"})
                    return finish("failed", "model_protocol_error",
                                  error=TypeError("model must return ModelDecision"))

                # Preserve the whole generated batch before checking tool budget.
                history.append({"role": "assistant", **asdict(decision)})
                record("model_output", {"decision": asdict(decision)}, decision.model_call_id)
                for call in decision.tool_calls:
                    record("tool_requested", {"tool_name": call.tool_name, "arguments_json": call.arguments_json},
                           decision.model_call_id, call.tool_call_id)
                new_ids = {call.tool_call_id for call in decision.tool_calls}
                if decision.model_call_id in model_ids or tool_ids & new_ids:
                    record("model_protocol_error", {"error_type": "DuplicateCallID"}, decision.model_call_id)
                    for call in decision.tool_calls:
                        skip(call, "ModelProtocolError", "duplicate call ID within Episode", decision.model_call_id)
                    return finish("failed", "model_protocol_error",
                                  error=ValueError("duplicate call ID within Episode"))
                model_ids.add(decision.model_call_id)
                tool_ids.update(new_ids)
                if decision.final_text is not None:
                    return finish("completed", "final_answer", decision.final_text)

                for index, call in enumerate(decision.tool_calls):
                    if tool_calls >= self.max_tool_calls:
                        for pending in decision.tool_calls[index:]:
                            skip(pending, "ToolBudgetExceeded", "tool request budget exhausted", decision.model_call_id)
                        return finish("incomplete", "max_tool_calls")

                    tool_calls += 1  # Parsing/rejection consumes a request slot.
                    observation = await executor.execute(
                        call, state, environment, public.tools_allowed, journal=journal,
                        invocation_id=invocation_id, model_call_id=decision.model_call_id,
                    )
                    history.append(observation.to_history())
                    record("tool_result", asdict(observation), decision.model_call_id, call.tool_call_id)
                    if observation.status in ("outcome_unknown", "timeout"):
                        for pending in decision.tool_calls[index + 1:]:
                            skip(pending, "EpisodeStopped", "earlier tool outcome is unknown", decision.model_call_id)
                        return replace(
                            finish("failed", "tool_timeout" if observation.status == "timeout" else "tool_execution_error"),
                            error_type=observation.error_type,
                            error_reason=observation.error_message,
                        )
                # Exhausting the tool budget still allows a model final answer.
            return finish("incomplete", "max_model_calls")
        except Exception as exc:
            record("harness_error", {"error_type": type(exc).__name__, "error_message": str(exc)})
            return finish("failed", "harness_error", error=exc)

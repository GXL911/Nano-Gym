"""A bounded, sequential Agent Loop. It never receives PrivateSpec."""
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from typing import Any

from nano_gym.contracts import ExecutionSummary, ModelDecision, PublicTask
from nano_gym.environment import Environment
from nano_gym.model import ModelSession
from nano_gym.tools import ToolExecutor, not_executed


@dataclass(frozen=True)
class HarnessResult:
    execution: ExecutionSummary
    history: tuple[dict[str, Any], ...]
    final_text: str | None = None
    error_type: str | None = None
    error_reason: str | None = None


class AgentHarness:
    def __init__(self, max_model_calls: int = 8, max_tool_calls: int = 16):
        for count in (max_model_calls, max_tool_calls):
            if type(count) is not int or count < 0:
                raise ValueError("call budgets must be non-negative integers")
        self.max_model_calls = max_model_calls
        self.max_tool_calls = max_tool_calls

    async def run(
        self, public: PublicTask, model: ModelSession, state: object,
        environment: Environment, executor: ToolExecutor,
    ) -> HarnessResult:
        history: list[dict[str, Any]] = [{"role": "user", "content": public.prompt}]
        model_calls = tool_calls = 0
        model_ids: set[str] = set()
        tool_ids: set[str] = set()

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
                try:
                    decision = await model.generate(deepcopy(history), deepcopy(tools))
                except Exception as exc:
                    return finish("failed", "model_error", error=exc)
                if not isinstance(decision, ModelDecision):
                    return finish("failed", "model_protocol_error",
                                  error=TypeError("model must return ModelDecision"))

                # Preserve the whole generated batch before checking tool budget.
                history.append({"role": "assistant", **asdict(decision)})
                new_ids = {call.tool_call_id for call in decision.tool_calls}
                if decision.model_call_id in model_ids or tool_ids & new_ids:
                    return finish("failed", "model_protocol_error",
                                  error=ValueError("duplicate call ID within Episode"))
                model_ids.add(decision.model_call_id)
                tool_ids.update(new_ids)
                if decision.final_text is not None:
                    return finish("completed", "final_answer", decision.final_text)

                for index, call in enumerate(decision.tool_calls):
                    if tool_calls >= self.max_tool_calls:
                        for pending in decision.tool_calls[index:]:
                            history.append(not_executed(
                                pending, "ToolBudgetExceeded", "tool request budget exhausted",
                            ).to_history())
                        return finish("incomplete", "max_tool_calls")

                    tool_calls += 1  # Parsing/rejection consumes a request slot.
                    observation = await executor.execute(call, state, environment, public.tools_allowed)
                    history.append(observation.to_history())
                    if observation.status == "outcome_unknown":
                        for pending in decision.tool_calls[index + 1:]:
                            history.append(not_executed(
                                pending, "EpisodeStopped", "earlier tool outcome is unknown",
                            ).to_history())
                        return replace(
                            finish("failed", "tool_execution_error"),
                            error_type=observation.error_type,
                            error_reason=observation.error_message,
                        )
                # Exhausting the tool budget still allows a model final answer.
            return finish("incomplete", "max_model_calls")
        except Exception as exc:
            return finish("failed", "harness_error", error=exc)

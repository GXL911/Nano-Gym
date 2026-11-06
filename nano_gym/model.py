"""A reusable script template creates a fresh cursor for every Episode."""
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Iterable, Protocol

from nano_gym.contracts import ModelDecision


class ModelSession(Protocol):
    async def generate(
        self, history: list[dict[str, Any]], tools: list[dict[str, Any]],
    ) -> ModelDecision: ...


class ModelAdapter(Protocol):
    def new_episode(self) -> ModelSession: ...


class ScriptExhaustedError(RuntimeError):
    pass


@dataclass(frozen=True)
class ScriptedStep:
    decision: ModelDecision
    requires_tool_results: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.decision, ModelDecision):
            raise ValueError("a script step requires ModelDecision")


class ScriptedSession:
    def __init__(self, steps: tuple[ScriptedStep, ...]):
        self._steps = steps
        self.cursor = 0
        self.inputs: list[dict[str, Any]] = []

    async def generate(
        self, history: list[dict[str, Any]], tools: list[dict[str, Any]],
    ) -> ModelDecision:
        self.inputs.append(deepcopy({"history": history, "tools": tools}))
        if self.cursor >= len(self._steps):
            raise ScriptExhaustedError("script exhausted before a final answer")
        step = self._steps[self.cursor]
        observed = {item["tool_call_id"] for item in history if item.get("role") == "tool"}
        if not set(step.requires_tool_results) <= observed:
            raise ValueError("required tool result is missing from model history")
        self.cursor += 1
        return step.decision


class ScriptedModel:
    def __init__(self, steps: Iterable[ScriptedStep | ModelDecision]):
        self._steps = tuple(
            step if isinstance(step, ScriptedStep) else ScriptedStep(step)
            for step in steps
        )

    def new_episode(self) -> ScriptedSession:
        return ScriptedSession(self._steps)

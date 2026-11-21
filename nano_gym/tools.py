"""Parse, validate, dispatch, and report. A request is not execution proof."""
from copy import deepcopy
from dataclasses import asdict, dataclass
import json
from typing import Any

from nano_gym.contracts import ToolCall
from nano_gym.environment import Environment, ToolBusinessError
from nano_gym.events import EventJournal
from nano_gym.timeouts import CallTimeoutError, await_call, validate_timeout


class ToolArgumentError(ValueError):
    pass


@dataclass(frozen=True)
class ToolObservation:
    tool_call_id: str
    tool_name: str
    status: str
    dispatch_attempted: bool
    execution_started: bool | None
    result: Any = None
    error_type: str | None = None
    error_message: str | None = None

    def to_history(self) -> dict[str, Any]:
        return {"role": "tool", **deepcopy(asdict(self))}


def not_executed(call: ToolCall, error_type: str, reason: str) -> ToolObservation:
    return ToolObservation(
        call.tool_call_id, call.tool_name, "not_executed", False, False,
        error_type=error_type, error_message=reason,
    )


class ToolExecutor:
    """P1 supports flat object schemas with string fields and no extra keys.

    Reject unsupported schema constraints at setup, rather than claiming to
    implement a general JSON Schema validator. Add a new supported type only
    when an actual environment needs it.
    """

    def __init__(self, schemas: list[dict[str, Any]], *, timeout_s: float | None = None):
        self.timeout_s = validate_timeout(timeout_s)
        self._schemas: dict[str, dict[str, Any]] = {}
        if not isinstance(schemas, list):
            raise ValueError("tool schemas must be a list")
        for schema in deepcopy(schemas):
            name = schema["name"]
            params = schema["parameters"]
            if not isinstance(name, str) or not name.strip() or name in self._schemas:
                raise ValueError("tool schema names must be nonblank and unique")
            if params.get("type") != "object" or params.get("additionalProperties") is not False:
                raise ValueError("P1 requires object schemas without additional properties")
            if set(params) - {"type", "properties", "required", "additionalProperties"}:
                raise ValueError("unsupported object schema constraint")
            properties = params.get("properties")
            required = params.get("required", [])
            if not isinstance(properties, dict) or not all(
                isinstance(key, str) and value == {"type": "string"}
                for key, value in properties.items()
            ):
                raise ValueError("P1 supports string properties only")
            if not isinstance(required, list) or not all(
                isinstance(key, str) and key in properties for key in required
            ):
                raise ValueError("invalid required properties")
            self._schemas[name] = schema

    def visible_schemas(self, allowed: tuple[str, ...]) -> list[dict[str, Any]]:
        return deepcopy([schema for name, schema in self._schemas.items() if name in allowed])

    async def execute(
        self, call: ToolCall, state: object, environment: Environment,
        allowed: tuple[str, ...],
        *, journal: EventJournal | None = None, invocation_id: str | None = None,
        model_call_id: str | None = None,
    ) -> ToolObservation:
        context = {"invocation_id": invocation_id, "model_call_id": model_call_id,
                   "tool_call_id": call.tool_call_id}
        if journal is not None:
            journal.append("tool_processing", "executor", {
                "tool_name": call.tool_name, "arguments_json": call.arguments_json,
            }, **context)
        observation = await self._execute(call, state, environment, allowed, journal, context)
        if journal is not None:
            journal.append("tool_execution", "executor", asdict(observation), **context)
        return observation

    async def _execute(
        self, call: ToolCall, state: object, environment: Environment,
        allowed: tuple[str, ...], journal: EventJournal | None, context: dict[str, str | None],
    ) -> ToolObservation:
        try:
            args = json.loads(call.arguments_json, parse_constant=self._reject_constant)
            if not isinstance(args, dict):
                raise ToolArgumentError("tool arguments must be a JSON object")
        except (ValueError, TypeError, RecursionError) as exc:
            return self._error(call, "failed_invalid_arguments", exc, False, False)

        if call.tool_name not in allowed:
            return not_executed(call, "ToolNotAllowedError", "tool is not allowed by the public task")
        if call.tool_name not in self._schemas:
            return not_executed(call, "UnknownToolError", "tool has no registered schema")
        try:
            params = self._schemas[call.tool_name]["parameters"]
            if set(params.get("required", [])) - set(args):
                raise ToolArgumentError("required argument is missing")
            if set(args) - set(params["properties"]):
                raise ToolArgumentError("unexpected argument")
            if any(not isinstance(value, str) for value in args.values()):
                raise ToolArgumentError("argument values must be strings")
        except ToolArgumentError as exc:
            return self._error(call, "failed_invalid_arguments", exc, False, False)

        # A write failure here precedes the environment call. Let it propagate
        # through the runner's cleanup rather than recording a tool outcome.
        if journal is not None:
            journal.append("tool_dispatch", "executor", {
                "tool_name": call.tool_name, "arguments": args,
            }, **context)
        try:
            result = await await_call(lambda: environment.execute(state, call.tool_name, args), self.timeout_s, "tool")
            json.dumps(result, allow_nan=False)
            return ToolObservation(
                call.tool_call_id, call.tool_name, "completed", True, True,
                result=deepcopy(result),
            )
        except CallTimeoutError as exc:
            return self._error(call, "timeout", exc, True, None)
        except ToolBusinessError as exc:
            return self._error(call, "failed_tool_error", exc, True, True)
        except Exception as exc:
            # Dispatch was attempted. An unexpected exception does not tell us
            # whether the business operation began or committed a side effect.
            return self._error(call, "outcome_unknown", exc, True, None)

    @staticmethod
    def _reject_constant(value: str) -> None:
        raise ToolArgumentError(f"non-standard JSON constant: {value}")

    @staticmethod
    def _error(
        call: ToolCall, status: str, exc: Exception,
        dispatched: bool, started: bool | None,
    ) -> ToolObservation:
        return ToolObservation(
            call.tool_call_id, call.tool_name, status, dispatched, started,
            error_type=type(exc).__name__, error_message=str(exc) or type(exc).__name__,
        )

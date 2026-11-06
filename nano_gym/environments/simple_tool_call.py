"""A deterministic read-only weather lookup with authoritative action receipts."""
from dataclasses import asdict, dataclass, field
import json
from types import MappingProxyType
from typing import Any

from nano_gym.contracts import EpisodeKey, PrivateSpec, PublicTask, Task, VerificationResult
from nano_gym.environment import ToolBusinessError
from nano_gym.events import episode_identity

WEATHER = MappingProxyType({"Paris": "rainy", "Tokyo": "sunny"})


@dataclass(frozen=True)
class WeatherReceipt:
    receipt_id: str
    episode_id: str
    tool_name: str
    city: str
    weather: str


@dataclass
class WeatherWorld:
    key: EpisodeKey
    weather: dict[str, str] = field(default_factory=lambda: dict(WEATHER))
    closed: bool = False
    _receipts: list[WeatherReceipt] = field(default_factory=list, repr=False)

    @property
    def receipts(self) -> tuple[WeatherReceipt, ...]:
        return tuple(self._receipts)

    def snapshot(self) -> dict[str, Any]:
        return {"weather": dict(self.weather), "receipts": [asdict(receipt) for receipt in self.receipts]}


class WeatherEnvironment:
    name = "simple_tool_call"

    async def seed(self, key: EpisodeKey, public: PublicTask) -> WeatherWorld:
        return WeatherWorld(key)

    def tool_schemas(self, state: WeatherWorld) -> list[dict[str, Any]]:
        self._require_open(state)
        return [{
            "name": "get_weather", "description": "Look up the weather for an exact city name.",
            "parameters": {
                "type": "object", "properties": {"city": {"type": "string"}},
                "required": ["city"], "additionalProperties": False,
            },
        }]

    async def execute(self, state: WeatherWorld, name: str, args: dict[str, Any]) -> object:
        self._require_open(state)
        if name != "get_weather":
            raise ToolBusinessError("unknown_tool")
        city = args["city"]
        if city not in state.weather:
            raise ToolBusinessError("unknown_city")
        eid = episode_identity(state.key)
        receipt = WeatherReceipt(
            f"{eid}#weather-{len(state._receipts) + 1}", eid, name, city, state.weather[city],
        )
        # Only a completed lookup creates a receipt. Failed attempts are already
        # recorded by the generic Executor/Journal; they create no success receipt.
        state._receipts.append(receipt)
        return {"receipt_id": receipt.receipt_id, "city": receipt.city, "weather": receipt.weather}

    async def close(self, key: EpisodeKey, state: WeatherWorld) -> None:
        if state.key != key:
            raise ValueError("cannot close a different Episode's state")
        state.closed = True

    @staticmethod
    def _require_open(state: WeatherWorld) -> None:
        if state.closed:
            raise RuntimeError("environment_closed")


class WeatherVerifier:
    async def verify(
        self, public: PublicTask, private: PrivateSpec, state: object,
        trace: dict[str, Any] | None = None,
    ) -> VerificationResult:
        if not isinstance(state, WeatherWorld):
            raise ValueError("authoritative weather state unavailable")
        expected = private.expected_final_state
        if private.scoring_rule != "weather_execution_v1" or set(expected) != {"city", "weather"}:
            raise ValueError("unsupported or incomplete weather scoring specification")
        city, weather = expected["city"], expected["weather"]
        if type(city) is not str or city not in WEATHER or type(weather) is not str or weather != WEATHER[city]:
            raise ValueError("weather scoring specification does not match the fixed fixture")
        receipts = state.receipts
        if not all(isinstance(receipt, WeatherReceipt) for receipt in receipts):
            raise ValueError("authoritative receipt ledger is unreadable")
        eid = episode_identity(state.key)
        integrity = all(
            all(type(value) is str and value.strip() for value in asdict(receipt).values())
            and receipt.episode_id == eid and receipt.tool_name == "get_weather"
            and receipt.city in WEATHER and receipt.weather == WEATHER[receipt.city]
            and receipt.receipt_id.startswith(eid + "#weather-")
            for receipt in receipts
        )
        integrity = integrity and len({receipt.receipt_id for receipt in receipts}) == len(receipts)
        fixture_ok = type(state.weather) is dict and state.weather == dict(WEATHER) and all(
            type(value) is str for value in state.weather.values()
        )
        executed = integrity and any(receipt.city == city and receipt.weather == weather for receipt in receipts)
        components = {
            "fixture_unchanged": float(fixture_ok), "receipt_integrity": float(integrity),
            "target_execution": float(executed),
        }
        components.update(self._observed_intent(trace, city))
        # Intent components describe the supplied evidence view. The grade uses
        # authoritative completed-lookups, even if the derived view is damaged.
        return VerificationResult(float(fixture_ok and executed), True, False, components)

    @staticmethod
    def _observed_intent(trace: dict[str, Any] | None, target: str) -> dict[str, float]:
        if not isinstance(trace, dict) or trace.get("projection_status") == "failed":
            return {}
        models = trace.get("model_calls")
        if not isinstance(models, list):
            return {}
        tool_intent = target_intent = False
        for model in models:
            output = model.get("output") if isinstance(model, dict) else None
            decision = output.get("decision") if isinstance(output, dict) else None
            calls = decision.get("tool_calls") if isinstance(decision, dict) else None
            if not isinstance(calls, list):
                continue
            for call in calls:
                if not isinstance(call, dict) or call.get("tool_name") != "get_weather":
                    continue
                tool_intent = True
                try:
                    args = json.loads(call["arguments_json"])
                except (ValueError, TypeError, KeyError, RecursionError):
                    continue
                target_intent |= type(args) is dict and args == {"city": target}
        return {"observed_tool_intent": float(tool_intent), "observed_target_intent": float(target_intent)}


def weather_task(city: str = "Paris", key: EpisodeKey | None = None) -> Task:
    if city not in WEATHER:
        raise ValueError("task city must exist in the fixed weather fixture")
    key = key or EpisodeKey("weather-demo", "weather", f"weather-{city}", "r0")
    return Task(
        key, PublicTask(f"Use get_weather to look up the weather for {city}.", ("get_weather",)),
        PrivateSpec({"city": city, "weather": WEATHER[city]}, "weather_execution_v1"),
        "simple_tool_call", "1",
    )

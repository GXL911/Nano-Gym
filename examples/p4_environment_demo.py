"""Two environments, the unchanged Runtime, and explicit action receipts."""
import asyncio
from dataclasses import asdict
import json

from nano_gym.contracts import EpisodeKey, ModelDecision, ToolCall
from nano_gym.engine import EpisodeRunner
from nano_gym.environments.order_fulfillment import OrderEnvironment, OrderVerifier, order_task
from nano_gym.environments.simple_tool_call import WeatherEnvironment, WeatherVerifier, weather_task
from nano_gym.model import ScriptedModel
from nano_gym.trajectory import TrajectoryProjector


class CountOrder(OrderEnvironment):
    def __init__(self):
        self.dispatches = 0

    async def execute(self, state, name, args):
        self.dispatches += 1
        return await super().execute(state, name, args)


class CountWeather(WeatherEnvironment):
    def __init__(self):
        self.dispatches = 0

    async def execute(self, state, name, args):
        self.dispatches += 1
        return await super().execute(state, name, args)


class LateWeather(CountWeather):
    async def execute(self, state, name, args):
        await super().execute(state, name, args)
        await asyncio.Event().wait()


class DropToolProjection(TrajectoryProjector):
    def project(self, events, episode_id=None):
        trace = super().project(events, episode_id)
        trace["tool_calls"] = []
        trace["gaps"] = []
        return trace


def weather_model(raw='{"city":"Paris"}'):
    return ScriptedModel([
        ModelDecision("m1", (ToolCall("t1", "get_weather", raw),)),
        ModelDecision("m2", final_text="done"),
    ])


async def run_case(label, environment, verifier, task, model, *, projector=None, **limits):
    runner = EpisodeRunner(environment, verifier, **limits)
    if projector is not None:
        runner.projector = projector
    result = await runner.run_detailed(task, model)
    record = result.record
    return {
        "case": label, "environment": environment.name,
        "actual_dispatches": environment.dispatches,
        "world": result.state.snapshot(), "closed": result.state.closed,
        "reward": record.verification.reward, "execution": record.execution.status,
        "health": record.evidence_health["verdict"],
        "record": asdict(record), "journal": [asdict(event) for event in result.journal],
    }


async def main():
    cases = []
    key = EpisodeKey("p4-demo", "orders", "O-101", "order-success")
    model = ScriptedModel([
        ModelDecision("m1", (ToolCall("reserve", "reserve_order", '{"order_id":"O-101"}'),
                             ToolCall("ship", "ship_order", '{"order_id":"O-101"}'))),
        ModelDecision("m2", final_text="done"),
    ])
    cases.append(await run_case("order_success", CountOrder(), OrderVerifier(), order_task(key), model))
    fixtures = (
        ("weather_success", CountWeather(), weather_model(), {}),
        ("weather_invalid_json", CountWeather(), weather_model("{invalid"), {}),
        ("weather_wrong_city", CountWeather(), weather_model('{"city":"Tokyo"}'), {}),
        ("weather_guess", CountWeather(), ScriptedModel([ModelDecision("m1", final_text="Paris is rainy.")]), {}),
        ("weather_unknown_city", CountWeather(), weather_model('{"city":"Atlantis"}'), {}),
        ("weather_projection_loss", CountWeather(), weather_model(), {"projector": DropToolProjection()}),
        ("weather_lookup_then_timeout", LateWeather(), weather_model(), {"tool_timeout_s": 0.01}),
    )
    for label, env, script, options in fixtures:
        key = EpisodeKey("p4-demo", "weather", "weather-Paris", label)
        cases.append(await run_case(label, env, WeatherVerifier(), weather_task(key=key), script, **options))
    print(json.dumps({"format": "p4_diagnostic_only", "cases": cases}, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    asyncio.run(main())

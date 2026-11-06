"""Two built-in environments and four finite scripts, not a plugin registry."""
import json

from nano_gym.contracts import EpisodeKey, ModelDecision, ToolCall
from nano_gym.environments.order_fulfillment import OrderEnvironment, OrderVerifier, order_task
from nano_gym.environments.simple_tool_call import WeatherEnvironment, WeatherVerifier, weather_task
from nano_gym.model import ScriptedStep
from nano_gym.storage import ScriptSpec

ENVIRONMENTS = ("order", "weather")
SCENARIOS = ("success", "claim-only", "invalid-json", "repair-json")


def fixture(environment: str, scenario: str, key: EpisodeKey):
    if environment not in ENVIRONMENTS or scenario not in SCENARIOS:
        raise ValueError("unknown built-in environment or scenario")
    if environment == "order":
        env, verifier, task = OrderEnvironment(), OrderVerifier(), order_task(key)
        calls = (
            ToolCall("reserve", "reserve_order", json.dumps({"order_id": key.task_id})),
            ToolCall("ship", "ship_order", json.dumps({"order_id": key.task_id})),
        )
    else:
        env, verifier, task = WeatherEnvironment(), WeatherVerifier(), weather_task(key=key)
        calls = (ToolCall("weather", "get_weather", '{"city":"Paris"}'),)
    final = ModelDecision("final", final_text="Task completed.")
    if scenario == "claim-only":
        steps = (ScriptedStep(final),)
    elif scenario == "success":
        steps = (ScriptedStep(ModelDecision("action", calls)), ScriptedStep(final, tuple(call.tool_call_id for call in calls)))
    else:
        bad = ToolCall("bad-json", calls[0].tool_name, "{invalid")
        steps = (ScriptedStep(ModelDecision("bad-action", (bad,))),)
        if scenario == "repair-json":
            steps += (ScriptedStep(ModelDecision("repair", calls), ("bad-json",)),)
        steps += (ScriptedStep(final),)
    return task, ScriptSpec(f"{environment}-{scenario}", "1", steps), env, verifier

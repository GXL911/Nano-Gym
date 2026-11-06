"""Show a real parser failure, then deliberately damage only derived views."""
import asyncio
from copy import deepcopy
from dataclasses import asdict
import json

from nano_gym.contracts import EpisodeKey, ModelDecision, ToolCall
from nano_gym.engine import EpisodeRunner
from nano_gym.environments.order_fulfillment import OrderEnvironment, OrderVerifier, order_task
from nano_gym.health import HealthChecker
from nano_gym.model import ScriptedModel


class CountingEnvironment(OrderEnvironment):
    def __init__(self):
        self.dispatches = 0

    async def execute(self, state, name, args):
        self.dispatches += 1
        return await super().execute(state, name, args)


async def execute(raw: str, shipment: bool = False) -> dict:
    env = CountingEnvironment()
    calls = (ToolCall("t1", "reserve_order", raw),)
    if shipment:
        calls += (ToolCall("t2", "ship_order", raw),)
    model = ScriptedModel([ModelDecision("m1", calls), ModelDecision("m2", final_text="done")])
    key = EpisodeKey("p2-demo", "orders", "O-101", "shipment" if shipment else "invalid-json")
    result = await EpisodeRunner(env, OrderVerifier()).run_detailed(order_task(key), model)
    damaged = deepcopy(result.record.trajectory)
    damaged["tool_calls"].clear()
    damaged["gaps"].clear()  # The checker must not depend on projector self-reporting.
    damaged_health = HealthChecker().check(result.journal, damaged)
    return {
        "reward": result.record.verification.reward,
        "actual_environment_dispatches": env.dispatches,
        "tool_requests": sum(event.kind == "tool_requested" for event in result.journal),
        "executor_outcomes": sum(event.kind == "tool_execution" for event in result.journal),
        "complete_health": result.record.evidence_health,
        "damaged_health": damaged_health,
        "record": asdict(result.record),
        "journal": [asdict(event) for event in result.journal],
    }


async def main() -> None:
    report = {
        "format": "p2_diagnostic_only",
        "invalid_json": await execute("{invalid"),
        "successful_shipment": await execute('{"order_id":"O-101"}', shipment=True),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    asyncio.run(main())

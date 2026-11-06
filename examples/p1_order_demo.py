"""Run from the installed checkout: python -m examples.p1_order_demo.

The output is diagnostic JSON, not the P5 storage format. On the P2 branch the
EpisodeRecord also contains the runtime's real trajectory and evidence health.
"""
import asyncio
from dataclasses import asdict
import json

from nano_gym.contracts import EpisodeKey, ModelDecision, ToolCall
from nano_gym.engine import EpisodeRunner
from nano_gym.environments.order_fulfillment import OrderEnvironment, OrderVerifier, order_task
from nano_gym.model import ScriptedModel


def shipment_script() -> ScriptedModel:
    return ScriptedModel([
        ModelDecision("m1", (
            ToolCall("t1", "reserve_order", '{"order_id":"O-101"}'),
            ToolCall("t2", "ship_order", '{"order_id":"O-101"}'),
        )),
        ModelDecision("m2", final_text="Shipped!"),
    ])


async def main() -> None:
    reports = []
    for case, model, budgets in (
        ("real_shipment", shipment_script(), {}),
        ("false_claim", ScriptedModel([ModelDecision("m1", final_text="Shipped!")]), {}),
        ("partial_batch", shipment_script(), {"max_tool_calls": 1}),
        ("goal_met_before_budget_stop", shipment_script(), {"max_model_calls": 1}),
    ):
        runner = EpisodeRunner(OrderEnvironment(), OrderVerifier(), **budgets)
        task = order_task(EpisodeKey("p1-demo", "orders", "O-101", case))
        result = await runner.run_detailed(task, model)
        reports.append({
            "case": case,
            "world": result.state.snapshot(),
            "closed": result.state.closed,
            "record": asdict(result.record),
            "debug_history": result.harness.history,
        })
    print(json.dumps({"format": "episode_debug_report", "episodes": reports}, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    asyncio.run(main())

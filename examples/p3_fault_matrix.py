"""Deterministic local fault injection, not production failure recovery."""
import asyncio
from dataclasses import asdict, replace
import json

from nano_gym.contracts import EpisodeKey, ModelDecision, ToolCall
from nano_gym.engine import EpisodeRunner
from nano_gym.environments.order_fulfillment import OrderEnvironment, OrderVerifier, order_task
from nano_gym.model import ScriptedModel
from nano_gym.trajectory import TrajectoryProjector

SCENARIOS = (
    "success", "false_claim", "admission_error", "seed_error", "session_error", "schema_error",
    "model_error_before", "invalid_json", "business_order", "tool_error_after_reserve",
    "model_error_after_ship", "state_unavailable", "verifier_error", "model_budget", "tool_budget",
    "model_timeout", "tool_timeout_before", "tool_timeout_after_ship", "verifier_timeout",
    "close_timeout", "projection_loss",
)


def model_steps(case):
    names = ("ship_order", "reserve_order") if case == "business_order" else ("reserve_order", "ship_order")
    calls = tuple(ToolCall(f"t{index + 1}", name, '{"order_id":"O-101"}') for index, name in enumerate(names))
    if case == "invalid_json":
        calls = (ToolCall("t1", "reserve_order", "{invalid"),)
    final = ModelDecision("m2", final_text="done")
    return [final] if case == "false_claim" else [ModelDecision("m1", calls), final]


class FaultModel(ScriptedModel):
    def __init__(self, case):
        super().__init__(model_steps(case))
        self.case = case
        self.attempts = 0

    def new_episode(self):
        if self.case == "session_error":
            raise RuntimeError("injected session failure")
        session = super().new_episode()
        owner = self

        class Session:
            async def generate(self, history, tools):
                owner.attempts += 1
                if owner.case == "model_error_before" or (owner.case == "model_error_after_ship" and owner.attempts == 2):
                    raise RuntimeError("injected model failure")
                if owner.case == "model_timeout":
                    await asyncio.Event().wait()
                return await session.generate(history, tools)

        return Session()


class FaultEnvironment(OrderEnvironment):
    def __init__(self, case, close_fails=False, close_hangs=False):
        self.case, self.close_fails, self.close_hangs = case, close_fails, close_hangs
        self.world = None
        self.dispatches = self.close_attempts = 0

    async def seed(self, key, public):
        if self.case == "seed_error":
            raise RuntimeError("injected seed failure")
        self.world = await super().seed(key, public)
        return self.world

    def tool_schemas(self, state):
        if self.case == "schema_error":
            raise RuntimeError("injected schema failure")
        return super().tool_schemas(state)

    async def execute(self, state, name, args):
        self.dispatches += 1
        if self.case == "tool_timeout_before":
            await asyncio.Event().wait()
        result = await super().execute(state, name, args)
        if self.case == "tool_error_after_reserve" and name == "reserve_order":
            raise RuntimeError("injected error after reserve committed")
        if self.case == "tool_timeout_after_ship" and name == "ship_order":
            await asyncio.Event().wait()
        if self.case == "state_unavailable" and name == "ship_order":
            del state.order_id
        return result

    async def close(self, key, state):
        self.close_attempts += 1
        if self.close_fails:
            raise RuntimeError("injected close failure")
        if self.case == "close_timeout" or self.close_hangs:
            await asyncio.Event().wait()
        await super().close(key, state)


class FaultVerifier(OrderVerifier):
    def __init__(self, case):
        self.case, self.attempts = case, 0

    async def verify(self, public, private, state, trace):
        self.attempts += 1
        if self.case == "verifier_error":
            raise RuntimeError("injected verifier failure")
        if self.case == "verifier_timeout":
            await asyncio.Event().wait()
        return await super().verify(public, private, state, trace)


async def run_scenario(case, *, close_fails=False, close_hangs=False):
    if case not in SCENARIOS:
        raise ValueError("unknown fault scenario")
    env = FaultEnvironment(case, close_fails, close_hangs)
    verifier, model = FaultVerifier(case), FaultModel(case)
    budgets = {}
    if case == "model_budget":
        budgets["max_model_calls"] = 1
    if case == "tool_budget":
        budgets["max_tool_calls"] = 1
    for name, stage in (("model_timeout", "model"), ("tool_timeout_before", "tool"),
                        ("tool_timeout_after_ship", "tool"), ("verifier_timeout", "verification"),
                        ("close_timeout", "close")):
        if case == name:
            budgets[stage + "_timeout_s"] = 0.01
    if close_hangs:
        budgets["close_timeout_s"] = 0.01
    key = EpisodeKey("p3-matrix", "orders", "O-101", case + ("-close-fails" if close_fails else "-close-hangs" if close_hangs else ""))
    task = order_task(key)
    if case == "admission_error":
        task = replace(task, environment_name="different-environment")
    runner = EpisodeRunner(env, verifier, **budgets)
    if case == "projection_loss":
        class BrokenProjection(TrajectoryProjector):
            def project(self, events, episode_id=None):
                trace = super().project(events, episode_id)
                trace["tool_calls"] = []
                trace["gaps"] = []
                return trace
        runner.projector = BrokenProjection()
    result = await runner.run_detailed(task, model)
    record = result.record
    verification = record.verification
    summary = {
        "case": case, "close_fails": close_fails, "close_hangs": close_hangs,
        "execution": asdict(record.execution),
        "outcome": "verification" if verification is not None else "failure",
        "reward": verification.reward if verification is not None else None,
        "mask_sample": verification.mask_sample if verification is not None else None,
        "failure_stage": record.failure.stage if record.failure is not None else None,
        "verification_failure_kind": verification.failure_kind if verification is not None else None,
        "world_status": env.world.status if env.world is not None else None,
        "world_closed": env.world.closed if env.world is not None else None,
        "model_attempts": model.attempts, "environment_dispatches": env.dispatches,
        "verify_attempts": verifier.attempts, "close_attempts": env.close_attempts,
        "cleanup_kinds": [failure.kind for failure in record.cleanup_failures],
        "evidence_health": record.evidence_health["verdict"],
    }
    return {"summary": summary, "record": asdict(record), "journal": [asdict(event) for event in result.journal]}


async def main():
    cases = []
    for close_fails in (False, True):
        for case in SCENARIOS:
            cases.append((await run_scenario(case, close_fails=close_fails))["summary"])
    print(json.dumps({"format": "p3_fault_matrix_diagnostic", "cases": cases}, indent=2, allow_nan=False))


if __name__ == "__main__":
    asyncio.run(main())

"""P1 integration/negative tests against the real P0 contracts."""
import asyncio
from dataclasses import asdict, replace
import json

import pytest

from nano_gym.contracts import EpisodeKey, ModelDecision, PrivateSpec, PublicTask, ToolCall, VerificationResult
from nano_gym.engine import EpisodeRunner
from nano_gym.environment import ToolBusinessError
from nano_gym.environments.order_fulfillment import OrderEnvironment, OrderVerifier, order_task
from nano_gym.model import ScriptedModel, ScriptedStep


class CountingEnvironment(OrderEnvironment):
    """Independent witness at the actual Environment execution boundary."""
    def __init__(self):
        self.calls = []

    async def execute(self, state, name, args):
        self.calls.append((name, state.status, id(state)))
        return await super().execute(state, name, args)


def decision(mid, *names, raw='{"order_id":"O-101"}'):
    return ModelDecision(mid, tuple(ToolCall(f"{mid}-t{i}", name, raw) for i, name in enumerate(names)))


def final(mid="final"):
    return ModelDecision(mid, final_text="Shipped!")


def success():
    return ScriptedModel([decision("m1", "reserve_order", "ship_order"), final()])


def run(model=None, *, env=None, verifier=None, task=None, **budgets):
    runner = EpisodeRunner(env or OrderEnvironment(), verifier or OrderVerifier(), **budgets)
    return asyncio.run(runner.run_detailed(task or order_task(), model if model is not None else success()))


def observations(result):
    return [item for item in result.harness.history if item["role"] == "tool"]


def test_actual_shipment_and_false_claim_have_different_authoritative_states():
    shipped = run()
    claimed = run(ScriptedModel([final()]))
    assert shipped.state.snapshot() == {
        "order_id": "O-101", "quantity": 2, "available": 3,
        "reserved": 0, "shipped": 2, "status": "shipped",
    }
    assert shipped.record.verification.reward == 1.0
    assert claimed.state.status == "pending" and claimed.state.available == 5
    assert claimed.record.verification.reward == 0.0
    assert claimed.record.execution.tool_calls == 0
    for result in (shipped, claimed):
        assert result.record.execution.status == "completed"
        assert result.record.verification.measurement_valid
        assert result.record.trajectory is not None
        assert result.record.evidence_health["verdict"] == "healthy"
        assert result.state.closed


def test_separate_model_turns_receive_real_tool_feedback():
    model = ScriptedModel([
        decision("m1", "reserve_order"),
        ScriptedStep(decision("m2", "ship_order"), ("m1-t0",)),
        ScriptedStep(final(), ("m2-t0",)),
    ])
    result = run(model)
    assert result.record.execution.model_calls == 3
    assert result.record.verification.reward == 1.0


def test_batch_is_sequential_and_observation_snapshots_do_not_change():
    env = CountingEnvironment()
    result = run(env=env)
    obs = observations(result)
    assert [item["result"]["status"] for item in obs] == ["reserved", "shipped"]
    assert [item["role"] for item in result.harness.history] == [
        "user", "assistant", "tool", "tool", "assistant",
    ]
    assert result.record.execution.model_calls == 2
    assert env.calls == [
        ("reserve_order", "pending", id(result.state)),
        ("ship_order", "reserved", id(result.state)),
    ]


def test_wrong_order_is_a_recoverable_business_error_without_automatic_shipment():
    result = run(ScriptedModel([decision("m1", "ship_order", "reserve_order"), final()]))
    assert observations(result)[0]["status"] == "failed_tool_error"
    assert observations(result)[0]["execution_started"] is True
    assert result.state.status == "reserved" and result.state.reserved == 2
    assert result.record.verification.reward == 0.0
    assert result.record.execution.status == "completed"


def test_model_can_correct_wrong_order_on_a_later_turn():
    result = run(ScriptedModel([
        decision("m1", "ship_order", "reserve_order"),
        ScriptedStep(decision("m2", "ship_order"), ("m1-t0", "m1-t1")), final(),
    ]))
    assert result.record.verification.reward == 1.0


def test_repeated_reserve_and_ship_are_business_idempotent():
    result = run(ScriptedModel([
        decision("m1", "reserve_order", "reserve_order", "ship_order", "ship_order", "reserve_order"), final(),
    ]))
    assert result.record.verification.reward == 1.0
    assert result.state.available == 3 and result.state.shipped == 2
    assert result.record.execution.tool_calls == 5


@pytest.mark.parametrize("raw,error_type", [
    ('{"order_id":', "JSONDecodeError"),
    ("[]", "ToolArgumentError"), ("null", "ToolArgumentError"),
    ("{}", "ToolArgumentError"), ('{"order_id":2}', "ToolArgumentError"),
    ('{"order_id":"O-101","quantity":0}', "ToolArgumentError"),
    ('{"order_id":NaN}', "ToolArgumentError"),
])
def test_invalid_arguments_never_dispatch_but_can_be_scored(raw, error_type):
    env = CountingEnvironment()
    result = run(ScriptedModel([decision("m1", "reserve_order", raw=raw), final()]), env=env)
    obs = observations(result)[0]
    assert obs["error_type"] == error_type
    assert obs["dispatch_attempted"] is False and obs["execution_started"] is False
    assert result.state.available == 5
    assert result.record.execution.tool_calls == 1
    assert result.record.verification.reward == 0.0 and not result.record.verification.mask_sample
    assert result.harness.history[1]["tool_calls"][0]["arguments_json"] == raw
    assert env.calls == []


def test_parser_error_is_in_next_model_input_and_model_can_repair_it():
    class CheckingModel(ScriptedModel):
        def new_episode(self):
            session = super().new_episode()
            original = session.generate

            async def generate(history, tools):
                if session.cursor == 1:
                    assert history[-1]["error_type"] == "JSONDecodeError"
                    assert history[-1]["dispatch_attempted"] is False
                return await original(history, tools)

            session.generate = generate
            return session

    result = run(CheckingModel([
        decision("bad", "reserve_order", raw="{invalid"),
        decision("good", "reserve_order", "ship_order"), final(),
    ]))
    assert result.record.verification.reward == 1.0
    assert result.record.execution.tool_calls == 3


@pytest.mark.parametrize("name,allowed,error", [
    ("reserve_order", (), "ToolNotAllowedError"),
    ("delete_everything", ("delete_everything",), "UnknownToolError"),
])
def test_whitelist_and_registry_both_prevent_dispatch(name, allowed, error):
    task = replace(order_task(), public=PublicTask("Ship the order.", allowed))
    env = CountingEnvironment()
    result = run(ScriptedModel([decision("m1", name), final()]), task=task, env=env)
    assert observations(result)[0]["error_type"] == error
    assert not observations(result)[0]["dispatch_attempted"]
    assert result.state.status == "pending"
    assert env.calls == []


def test_partial_batch_budget_preserves_both_request_and_skipped_tail():
    result = run(max_tool_calls=1)
    assert len(result.harness.history[1]["tool_calls"]) == 2
    obs = observations(result)
    assert [item["status"] for item in obs] == ["completed", "not_executed"]
    assert obs[1]["tool_call_id"] == "m1-t1" and obs[1]["error_type"] == "ToolBudgetExceeded"
    assert not obs[1]["dispatch_attempted"]
    assert result.record.execution.tool_calls == 1
    assert result.record.execution.stop_reason == "max_tool_calls"
    assert result.state.status == "reserved" and result.record.verification.reward == 0.0


def test_invalid_json_consumes_a_tool_request_budget_slot():
    result = run(ScriptedModel([
        decision("bad", "reserve_order", raw="{invalid"),
        decision("good", "reserve_order", "ship_order"), final(),
    ]), max_tool_calls=1)
    assert result.record.execution.tool_calls == 1
    assert result.record.execution.stop_reason == "max_tool_calls"
    assert all(not item["dispatch_attempted"] for item in observations(result))


@pytest.mark.parametrize("tool_budget", [0, 2])
def test_exhausted_tool_budget_does_not_block_a_final_answer(tool_budget):
    result = run(ScriptedModel([final()]) if tool_budget == 0 else success(), max_tool_calls=tool_budget)
    assert result.record.execution.status == "completed"
    assert result.record.execution.stop_reason == "final_answer"


def test_zero_tool_budget_retains_all_unexecuted_requests():
    result = run(max_tool_calls=0)
    assert result.record.execution.tool_calls == 0
    assert len(observations(result)) == 2
    assert result.state.status == "pending"


def test_zero_model_budget_still_seeds_verifies_and_closes():
    result = run(max_model_calls=0)
    assert result.record.execution.model_calls == 0
    assert result.record.execution.stop_reason == "max_model_calls"
    assert result.record.verification.reward == 0.0 and result.state.closed


def test_completed_goal_can_score_one_after_model_budget_exhaustion():
    result = run(max_model_calls=1)
    assert result.record.execution.status == "incomplete"
    assert result.record.execution.model_calls == 1
    assert result.record.verification.reward == 1.0
    assert result.harness.final_text is None


def test_model_error_after_side_effect_preserves_count_state_and_score():
    # The second attempted generate raises ScriptExhaustedError after shipment.
    result = run(ScriptedModel([decision("m1", "reserve_order", "ship_order")]))
    assert result.record.execution.status == "failed"
    assert result.record.execution.stop_reason == "model_error"
    assert result.record.execution.model_calls == 2
    assert result.harness.error_type == "ScriptExhaustedError"
    assert result.record.verification.reward == 1.0 and result.record.failure is None
    assert result.state.closed


@pytest.mark.parametrize("bad", [-1, True, 1.5])
def test_invalid_budgets_are_rejected_before_execution(bad):
    with pytest.raises(ValueError):
        EpisodeRunner(OrderEnvironment(), OrderVerifier(), max_model_calls=bad)
    with pytest.raises(ValueError):
        EpisodeRunner(OrderEnvironment(), OrderVerifier(), max_tool_calls=bad)


def test_template_reuse_has_independent_state_and_model_cursor():
    model = success()
    first = run(model)
    second = run(model, task=order_task(EpisodeKey("same-run", "orders", "O-101", "r1")))
    assert first.state is not second.state
    assert first.state.snapshot() == second.state.snapshot()
    assert first.record.execution == second.record.execution
    first.state.available = -100
    assert second.state.available == 3
    session_a, session_b = model.new_episode(), model.new_episode()
    assert session_a is not session_b and session_a.inputs is not session_b.inputs
    asyncio.run(session_a.generate([], []))
    assert session_a.cursor == 1 and session_b.cursor == 0


def test_private_spec_never_reaches_any_model_input_or_schema():
    seen = []

    class SpyModel(ScriptedModel):
        def new_episode(self):
            session = super().new_episode()
            original = session.generate

            async def generate(history, tools):
                seen.append(json.dumps({"history": history, "tools": tools}))
                return await original(history, tools)

            session.generate = generate
            return session

    task = replace(order_task(), private=PrivateSpec({"SECRET_ORACLE": "private-sentinel"}, "secret-rule"))
    result = run(SpyModel([decision("m1", "ship_order"), decision("m2", "reserve_order", "ship_order"), final()]), task=task)
    assert len(seen) == 3
    assert all("private-sentinel" not in item and "SECRET_ORACLE" not in item and "secret-rule" not in item for item in seen)
    assert result.record.verification.reward is None  # Deliberately unsupported private spec.


def test_model_cannot_mutate_the_harness_history_or_executor_schemas():
    class MutatingModel(ScriptedModel):
        def new_episode(self):
            session = super().new_episode()
            original = session.generate

            async def generate(history, tools):
                if session.cursor == 0:
                    history.clear()
                    tools[0]["parameters"]["required"] = []
                return await original(history, tools)

            session.generate = generate
            return session

    result = run(MutatingModel([decision("m1", "reserve_order", raw="{}"), final()]))
    assert result.harness.history[0]["role"] == "user"
    assert observations(result)[0]["error_type"] == "ToolArgumentError"
    assert result.state.status == "pending"


@pytest.mark.parametrize("repeat_model_id", [False, True])
def test_cross_decision_duplicate_ids_stop_without_second_dispatch(repeat_model_id):
    first = decision("m1", "reserve_order")
    second = ModelDecision(
        "m1" if repeat_model_id else "m2",
        (ToolCall("fresh" if repeat_model_id else "m1-t0", "ship_order", '{"order_id":"O-101"}'),),
    )
    result = run(ScriptedModel([first, second, final()]))
    assert result.record.execution.stop_reason == "model_protocol_error"
    assert result.record.execution.tool_calls == 1 and result.state.status == "reserved"
    assert result.record.verification.reward == 0.0


def test_invalid_model_return_is_a_protocol_error_and_is_counted():
    class BadModel:
        def new_episode(self):
            return self

        async def generate(self, history, tools):
            return {"final_text": "done"}

    result = run(BadModel())
    assert result.record.execution.stop_reason == "model_protocol_error"
    assert result.record.execution.model_calls == 1
    assert result.state.closed and result.record.verification.reward == 0.0


@pytest.mark.parametrize("stage", ["session", "schemas"])
def test_setup_exceptions_after_seed_still_verify_and_close(stage):
    class BrokenModel:
        def new_episode(self):
            raise RuntimeError("session failed")

    class BrokenEnvironment(OrderEnvironment):
        def tool_schemas(self, state):
            raise RuntimeError("schema failed")

    result = run(BrokenModel() if stage == "session" else success(),
                 env=BrokenEnvironment() if stage == "schemas" else OrderEnvironment())
    assert result.record.execution.stop_reason == ("model_session_error" if stage == "session" else "tool_schema_error")
    assert result.record.execution.model_calls == 0
    assert result.record.verification.reward == 0.0 and result.state.closed


def test_seed_failure_never_calls_model_or_close():
    class BrokenEnvironment(OrderEnvironment):
        async def seed(self, key, public):
            raise RuntimeError("seed failed")

        async def close(self, key, state):
            pytest.fail("no successfully seeded state to close")

    result = run(env=BrokenEnvironment())
    assert result.record.failure.stage == "seed"
    assert result.record.verification is None and result.state is None
    assert result.record.execution.model_calls == 0


def test_environment_mismatch_is_rejected_before_seed():
    class MustNotSeed(OrderEnvironment):
        async def seed(self, key, public):
            pytest.fail("mismatched environment must not seed")

    result = run(env=MustNotSeed(), task=replace(order_task(), environment_name="weather"))
    assert result.record.failure.stage == "admission"


@pytest.mark.parametrize("bad_return", [False, True])
def test_verifier_failure_is_unscorable_and_close_failure_is_secondary(bad_return):
    class BrokenVerifier:
        async def verify(self, public, private, state, trace):
            if bad_return:
                return None
            raise RuntimeError("state reader unavailable")

    class BrokenClose(OrderEnvironment):
        async def close(self, key, state):
            await super().close(key, state)
            raise RuntimeError("close failed")

    result = run(env=BrokenClose(), verifier=BrokenVerifier())
    assert result.record.execution.status == "completed"
    assert result.record.verification.reward is None
    assert result.record.verification.mask_sample
    assert result.record.failure is None
    assert result.record.cleanup_failures[0].stage == "cleanup"


def test_close_failure_preserves_a_valid_successful_score():
    class BrokenClose(OrderEnvironment):
        async def close(self, key, state):
            raise RuntimeError("close failed")

    result = run(env=BrokenClose())
    assert result.record.verification.reward == 1.0
    assert not result.record.verification.mask_sample
    assert len(result.record.cleanup_failures) == 1


@pytest.mark.parametrize("field,value", [
    ("order_id", "another-order"), ("quantity", 1), ("available", 3.0), ("shipped", 99),
])
def test_protected_business_fields_cannot_be_changed_without_affecting_score(field, value):
    class CorruptingEnvironment(OrderEnvironment):
        async def execute(self, state, name, args):
            result = await super().execute(state, name, args)
            if name == "ship_order":
                setattr(state, field, value)
            return result

    result = run(env=CorruptingEnvironment())
    assert result.record.verification.reward == 0.0
    assert result.record.verification.measurement_valid


@pytest.mark.parametrize("business_error", [False, True])
def test_exception_after_state_change_does_not_roll_back_or_imply_no_execution(business_error):
    class PartialEffectEnvironment(OrderEnvironment):
        async def execute(self, state, name, args):
            result = await super().execute(state, name, args)
            if name == "ship_order":
                if business_error:
                    raise ToolBusinessError("business failure after commit")
                raise RuntimeError("unexpected failure after commit")
            return result

    result = run(env=PartialEffectEnvironment())
    obs = observations(result)[-1]
    assert result.state.status == "shipped" and result.record.verification.reward == 1.0
    assert obs["dispatch_attempted"] is True
    assert obs["execution_started"] is (True if business_error else None)
    assert result.record.execution.status == ("completed" if business_error else "failed")


def test_unknown_outcome_stops_remaining_batch_requests():
    class BrokenEnvironment(OrderEnvironment):
        async def execute(self, state, name, args):
            await super().execute(state, name, args)
            raise RuntimeError("failed after reserve")

    result = run(env=BrokenEnvironment())
    assert result.state.status == "reserved"
    assert result.record.execution.tool_calls == 1
    assert observations(result)[-1]["status"] == "not_executed"
    assert result.state.closed


def test_local_close_is_idempotent_and_prevents_more_tool_actions():
    result = run()
    env = OrderEnvironment()
    asyncio.run(env.close(result.state.key, result.state))
    with pytest.raises(RuntimeError, match="closed"):
        asyncio.run(env.execute(result.state, "reserve_order", {"order_id": "O-101"}))


def test_cancellation_propagates_after_close_attempt():
    closed = []

    class EnvironmentWithClose(OrderEnvironment):
        async def close(self, key, state):
            closed.append(key)
            await super().close(key, state)

    class CancelledModel:
        def new_episode(self):
            return self

        async def generate(self, history, tools):
            raise asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        run(CancelledModel(), env=EnvironmentWithClose())
    assert len(closed) == 1


def test_normal_run_returns_the_existing_serializable_episode_record():
    runner = EpisodeRunner(OrderEnvironment(), OrderVerifier())
    record = asyncio.run(runner.run(order_task(), success()))
    payload = json.loads(json.dumps(asdict(record), allow_nan=False))
    assert payload["verification"]["reward"] == 1.0
    assert len(payload["trajectory"]["tool_calls"]) == 2
    assert payload["evidence_health"]["verdict"] == "healthy"


def test_unknown_order_is_a_business_rejection_without_stock_changes():
    result = run(ScriptedModel([
        decision("m1", "reserve_order", raw='{"order_id":"wrong-order"}'), final(),
    ]))
    assert observations(result)[0]["error_message"] == "unknown_order"
    assert result.state.available == 5 and result.record.verification.reward == 0.0


def test_insufficient_stock_is_a_scoreable_business_failure():
    class EmptyStock(OrderEnvironment):
        async def seed(self, key, public):
            state = await super().seed(key, public)
            state.available = 1
            return state

    result = run(env=EmptyStock())
    assert observations(result)[0]["error_message"] == "insufficient_stock"
    assert result.state.available == 1 and result.state.reserved == 0
    assert result.record.verification.reward == 0.0


@pytest.mark.parametrize("fault", ["duplicate", "unsupported"])
def test_invalid_environment_schemas_fail_setup_before_model_generation(fault):
    class BadSchemas(OrderEnvironment):
        def tool_schemas(self, state):
            schemas = super().tool_schemas(state)
            if fault == "duplicate":
                schemas.append(schemas[0])
            else:
                schemas[0]["parameters"]["minProperties"] = 1
            return schemas

    result = run(env=BadSchemas())
    assert result.record.execution.stop_reason == "tool_schema_error"
    assert result.record.execution.model_calls == 0 and result.state.closed


def test_missing_authoritative_state_is_unscorable_not_a_zero():
    class MissingStateField(OrderEnvironment):
        async def execute(self, state, name, args):
            result = await super().execute(state, name, args)
            if name == "ship_order":
                del state.order_id
            return result

    result = run(env=MissingStateField())
    assert result.record.verification.reward is None
    assert result.record.verification.mask_sample and result.state.closed


def test_unexpected_tool_exception_keeps_original_error_type():
    class AdapterFault(Exception):
        pass

    class BrokenEnvironment(OrderEnvironment):
        async def execute(self, state, name, args):
            raise AdapterFault("adapter failed")

    result = run(env=BrokenEnvironment())
    assert result.harness.error_type == "AdapterFault"
    assert observations(result)[0]["error_type"] == "AdapterFault"

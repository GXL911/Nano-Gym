"""P4 proves reuse with action-based authority rather than order state."""
import asyncio
from dataclasses import FrozenInstanceError, replace
import json

import pytest

from nano_gym.contracts import EpisodeKey, ModelDecision, PrivateSpec, PublicTask, ToolCall
from nano_gym.engine import EpisodeRunner
from nano_gym.environments.order_fulfillment import OrderEnvironment, OrderVerifier, order_task
from nano_gym.environments.simple_tool_call import (
    WEATHER, WeatherEnvironment, WeatherVerifier, weather_task,
)
from nano_gym.model import ScriptedModel
from nano_gym.trajectory import TrajectoryProjector


def weather_script(raw='{"city":"Paris"}'):
    return ScriptedModel([
        ModelDecision("m1", (ToolCall("t1", "get_weather", raw),)),
        ModelDecision("m2", final_text="done"),
    ])


def order_script():
    return ScriptedModel([
        ModelDecision("m1", (ToolCall("t1", "reserve_order", '{"order_id":"O-101"}'),
                             ToolCall("t2", "ship_order", '{"order_id":"O-101"}'))),
        ModelDecision("m2", final_text="done"),
    ])


class CountingWeather(WeatherEnvironment):
    def __init__(self):
        self.dispatches = 0

    async def execute(self, state, name, args):
        self.dispatches += 1
        return await super().execute(state, name, args)


def run_weather(model=None, *, env=None, verifier=None, task=None, **limits):
    return asyncio.run(EpisodeRunner(env or WeatherEnvironment(), verifier or WeatherVerifier(), **limits).run_detailed(
        task or weather_task(), model if model is not None else weather_script(),
    ))


@pytest.mark.parametrize("city,weather", [("Paris", "rainy"), ("Tokyo", "sunny")])
def test_actual_target_lookup_succeeds_for_both_fixed_cities(city, weather):
    env = CountingWeather()
    result = run_weather(weather_script(json.dumps({"city": city})), task=weather_task(city), env=env)
    assert result.record.verification.reward == 1.0
    assert env.dispatches == 1 and len(result.state.receipts) == 1
    assert result.state.receipts[0].city == city and result.state.receipts[0].weather == weather
    assert result.state.weather == dict(WEATHER) and result.state.closed
    assert result.record.evidence_health["verdict"] == "healthy"


@pytest.mark.parametrize("raw,dispatches,receipts,reward,tool_intent,target_intent", [
    ('{"city":"Paris"}', 1, 1, 1.0, 1.0, 1.0),
    ("{invalid", 0, 0, 0.0, 1.0, 0.0),
    ('{"city":"Tokyo"}', 1, 1, 0.0, 1.0, 0.0),
    ('{"city":"Atlantis"}', 1, 0, 0.0, 1.0, 0.0),
    ('{"city":"paris"}', 1, 0, 0.0, 1.0, 0.0),
    ("[]", 0, 0, 0.0, 1.0, 0.0),
    ("{}", 0, 0, 0.0, 1.0, 0.0),
    ('{"city":"Paris","receipt_id":"fake"}', 0, 0, 0.0, 1.0, 0.0),
])
def test_intent_execution_and_target_success_are_separate(raw, dispatches, receipts, reward, tool_intent, target_intent):
    env = CountingWeather()
    result = run_weather(weather_script(raw), env=env)
    score = result.record.verification
    assert env.dispatches == dispatches and len(result.state.receipts) == receipts
    assert score.reward == reward and score.measurement_valid and not score.mask_sample
    assert score.components["observed_tool_intent"] == tool_intent
    assert score.components["observed_target_intent"] == target_intent
    assert score.components["target_execution"] == reward
    assert all(0 <= value <= 1 for value in score.components.values())
    assert result.record.evidence_health["verdict"] == "healthy"


def test_correct_weather_in_final_text_does_not_create_an_execution_receipt():
    env = CountingWeather()
    result = run_weather(ScriptedModel([ModelDecision("m1", final_text="Paris is rainy.")]), env=env)
    assert env.dispatches == 0 and result.state.receipts == ()
    assert result.record.verification.reward == 0.0
    assert result.record.verification.components["observed_tool_intent"] == 0.0


def test_receipt_id_explicitly_connects_authority_and_canonical_tool_result():
    result = run_weather()
    receipt = result.state.receipts[0]
    tool = result.record.trajectory["tool_calls"][0]
    assert tool["tool_call_id"] == "t1"
    assert tool["execution"]["result"]["receipt_id"] == receipt.receipt_id
    assert tool["observation"]["result"]["receipt_id"] == receipt.receipt_id
    assert receipt.episode_id == result.record.trajectory["episode_id"]
    assert any(event.event_id == tool["execution_event_id"] for event in result.journal)


@pytest.mark.parametrize("env_type,verifier_type,task_factory,model_factory,task_id", [
    (OrderEnvironment, OrderVerifier, order_task, order_script, "O-101"),
    (WeatherEnvironment, WeatherVerifier, lambda key: weather_task("Paris", key), weather_script, "weather-Paris"),
])
def test_same_runner_and_template_are_reusable_with_isolated_states(env_type, verifier_type, task_factory, model_factory, task_id):
    runner = EpisodeRunner(env_type(), verifier_type())
    model = model_factory()
    first_key = EpisodeKey("reuse", runner.environment.name, task_id, "r1")
    second_key = replace(first_key, rollout_id="r2")
    first = asyncio.run(runner.run_detailed(task_factory(first_key), model))
    second = asyncio.run(runner.run_detailed(task_factory(second_key), model))
    assert type(first.state) is type(second.state) and first.state is not second.state
    assert first.state.key == first_key and second.state.key == second_key
    assert first.record.execution == second.record.execution
    assert first.record.verification.reward == second.record.verification.reward == 1.0
    assert first.record.evidence_health["verdict"] == second.record.evidence_health["verdict"] == "healthy"
    assert first.state.closed and second.state.closed


def test_weather_data_and_receipt_ledgers_are_episode_local():
    model = weather_script()
    first = run_weather(model, task=weather_task(key=EpisodeKey("isolation", "weather", "Paris", "r1")))
    second = run_weather(model, task=weather_task(key=EpisodeKey("isolation", "weather", "Paris", "r2")))
    assert first.state.weather is not second.state.weather
    assert first.state.receipts[0].receipt_id != second.state.receipts[0].receipt_id
    first.state.weather["Paris"] = "changed"
    first.state._receipts.clear()
    assert second.state.weather["Paris"] == "rainy" and len(second.state.receipts) == 1
    assert WEATHER["Paris"] == "rainy"


def test_returned_tool_payload_cannot_mutate_authoritative_frozen_receipt():
    env, task = WeatherEnvironment(), weather_task()
    state = asyncio.run(env.seed(task.key, task.public))
    payload = asyncio.run(env.execute(state, "get_weather", {"city": "Paris"}))
    payload["weather"] = "forged"
    assert state.receipts[0].weather == "rainy"
    with pytest.raises(FrozenInstanceError):
        state.receipts[0].weather = "forged"


def test_private_truth_is_only_visible_to_model_after_a_legitimate_tool_result():
    seen = []

    class SpyModel(ScriptedModel):
        def new_episode(self):
            session = super().new_episode()
            generate = session.generate

            async def spy(history, tools):
                seen.append(json.dumps({"history": history, "tools": tools}))
                return await generate(history, tools)

            session.generate = spy
            return session

    model = SpyModel([
        ModelDecision("m1", (ToolCall("t1", "get_weather", '{"city":"Paris"}'),)),
        ModelDecision("m2", final_text="done"),
    ])
    result = run_weather(model)
    assert result.record.verification.reward == 1.0
    assert "rainy" not in seen[0] and "sunny" not in seen[0]
    assert "rainy" in seen[1]
    assert all("expected_final_state" not in value and "scoring_rule" not in value and "weather_execution_v1" not in value for value in seen)


def test_ordered_multi_query_batch_uses_distinct_receipts_and_can_meet_target():
    model = ScriptedModel([
        ModelDecision("m1", (ToolCall("tokyo", "get_weather", '{"city":"Tokyo"}'),
                             ToolCall("paris", "get_weather", '{"city":"Paris"}'))),
        ModelDecision("m2", final_text="done"),
    ])
    result = run_weather(model)
    assert [receipt.city for receipt in result.state.receipts] == ["Tokyo", "Paris"]
    assert len({receipt.receipt_id for receipt in result.state.receipts}) == 2
    assert result.record.verification.reward == 1.0 and result.record.execution.tool_calls == 2
    cut = run_weather(model, max_tool_calls=1)
    assert cut.record.verification.reward == 0.0
    assert cut.state.receipts[0].city == "Tokyo"
    assert cut.record.trajectory["tool_calls"][1]["status"] == "not_executed"


@pytest.mark.parametrize("limit", [{"max_model_calls": 0}, {"max_tool_calls": 0}])
def test_shared_budgets_stop_without_receipts_and_still_close(limit):
    env = CountingWeather()
    result = run_weather(env=env, **limit)
    assert result.record.execution.status == "incomplete"
    assert env.dispatches == 0 and result.state.receipts == () and result.state.closed
    assert result.record.verification.reward == 0.0


def test_model_error_after_lookup_can_retain_a_reliable_positive_score():
    result = run_weather(ScriptedModel([ModelDecision("m1", (ToolCall("t1", "get_weather", '{"city":"Paris"}'),))]))
    assert result.record.execution.stop_reason == "model_error"
    assert result.record.execution.model_calls == 2
    assert result.record.verification.reward == 1.0 and result.state.closed


def test_completed_lookup_receipt_survives_timeout_before_delivery_of_result():
    class LateReturn(WeatherEnvironment):
        async def execute(self, state, name, args):
            await super().execute(state, name, args)
            await asyncio.Event().wait()

    result = run_weather(env=LateReturn(), tool_timeout_s=0.01)
    assert result.record.execution.stop_reason == "tool_timeout"
    assert result.record.verification.reward == 1.0 and len(result.state.receipts) == 1
    assert result.record.trajectory["tool_calls"][0]["execution_started"] is None
    assert result.record.evidence_health["verdict"] == "healthy"


@pytest.mark.parametrize("env_type,task_factory,model_factory", [
    (OrderEnvironment, order_task, order_script),
    (WeatherEnvironment, lambda: weather_task(), weather_script),
])
def test_shared_verifier_failure_and_cleanup_failure_keep_result_channels(env_type, task_factory, model_factory):
    class BrokenClose(env_type):
        async def close(self, key, state):
            await super().close(key, state)
            raise RuntimeError("close failed")

    class BrokenVerifier:
        async def verify(self, public, private, state, trace):
            raise RuntimeError("verifier unavailable")

    result = asyncio.run(EpisodeRunner(BrokenClose(), BrokenVerifier()).run_detailed(task_factory(), model_factory()))
    assert result.record.verification.reward is None and result.record.verification.mask_sample
    assert result.record.failure is None and len(result.record.cleanup_failures) == 1
    assert result.record.evidence_health["verdict"] == "healthy" and result.state.closed


def test_successful_weather_score_survives_a_missing_tool_projection():
    class DropTools(TrajectoryProjector):
        def project(self, events, episode_id=None):
            trace = super().project(events, episode_id)
            trace["tool_calls"] = []
            trace["gaps"] = []
            return trace

    runner = EpisodeRunner(WeatherEnvironment(), WeatherVerifier())
    runner.projector = DropTools()
    result = asyncio.run(runner.run_detailed(weather_task(), weather_script()))
    assert result.record.verification.reward == 1.0
    assert result.record.evidence_health["verdict"] == "unhealthy"


def test_projection_crash_does_not_mask_a_score_with_authoritative_receipts():
    class BrokenProjector:
        def project(self, events, episode_id=None):
            raise RuntimeError("broken projector")

    runner = EpisodeRunner(WeatherEnvironment(), WeatherVerifier())
    runner.projector = BrokenProjector()
    result = asyncio.run(runner.run_detailed(weather_task(), weather_script()))
    assert result.record.verification.reward == 1.0
    assert "observed_tool_intent" not in result.record.verification.components
    assert result.record.evidence_health["verdict"] == "unhealthy"


def test_fabricated_trajectory_success_without_authoritative_receipt_cannot_score_one():
    env, task = WeatherEnvironment(), weather_task()
    state = asyncio.run(env.seed(task.key, task.public))
    fake = {"model_calls": [{"output": {"decision": {"tool_calls": [{
        "tool_name": "get_weather", "arguments_json": '{"city":"Paris"}',
    }]}}}], "tool_calls": [{"status": "completed", "result": {"city": "Paris", "weather": "rainy"}}]}
    score = asyncio.run(WeatherVerifier().verify(task.public, task.private, state, fake))
    assert score.components["observed_target_intent"] == 1.0
    assert score.reward == 0.0 and state.receipts == ()


def test_foreign_episode_receipt_is_not_a_valid_action_for_the_new_episode():
    first = run_weather(task=weather_task(key=EpisodeKey("foreign", "weather", "Paris", "r1")))

    class LeakingEnvironment(WeatherEnvironment):
        async def seed(self, key, public):
            state = await super().seed(key, public)
            state._receipts.extend(first.state.receipts)
            return state

    result = run_weather(ScriptedModel([ModelDecision("m1", final_text="rainy")]), env=LeakingEnvironment(),
                         task=weather_task(key=EpisodeKey("foreign", "weather", "Paris", "r2")))
    assert result.record.verification.reward == 0.0
    assert result.record.verification.components["receipt_integrity"] == 0.0


@pytest.mark.parametrize("corruption", ["fixture", "duplicate", "receipt_weather"])
def test_protected_fixture_and_receipt_invariants_are_part_of_the_score(corruption):
    class CorruptingEnvironment(WeatherEnvironment):
        async def execute(self, state, name, args):
            result = await super().execute(state, name, args)
            if corruption == "fixture":
                state.weather["Tokyo"] = "changed"
            elif corruption == "duplicate":
                state._receipts.append(state.receipts[0])
            else:
                state._receipts[0] = replace(state.receipts[0], weather="changed")
            return result

    result = run_weather(env=CorruptingEnvironment())
    assert result.record.verification.reward == 0.0 and result.record.verification.measurement_valid


def test_unreadable_ledger_is_masked_while_an_observed_empty_ledger_scores_zero():
    class MissingLedger(WeatherEnvironment):
        async def seed(self, key, public):
            state = await super().seed(key, public)
            state._receipts = None
            return state

    final_only = ScriptedModel([ModelDecision("m1", final_text="rainy")])
    missing = run_weather(final_only, env=MissingLedger())
    empty = run_weather(final_only)
    assert missing.record.verification.reward is None and missing.record.verification.mask_sample
    assert empty.record.verification.reward == 0.0 and not empty.record.verification.mask_sample


@pytest.mark.parametrize("private", [
    PrivateSpec({"city": "Paris", "weather": "rainy"}, "unknown-rule"),
    PrivateSpec({"city": "Paris"}, "weather_execution_v1"),
    PrivateSpec({"city": "Paris", "weather": "incorrect-oracle"}, "weather_execution_v1"),
])
def test_invalid_scoring_specification_is_not_mislabeled_as_agent_failure(private):
    result = run_weather(task=replace(weather_task(), private=private))
    assert result.record.verification.reward is None and result.record.verification.mask_sample


def test_weather_close_is_idempotent_and_blocks_later_actions():
    result = run_weather()
    env = WeatherEnvironment()
    asyncio.run(env.close(result.state.key, result.state))
    with pytest.raises(RuntimeError, match="closed"):
        asyncio.run(env.execute(result.state, "get_weather", {"city": "Paris"}))
    assert len(result.state.receipts) == 1

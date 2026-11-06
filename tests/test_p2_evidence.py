"""Evidence integrity is tested by preserving source facts and damaging views."""
import asyncio
from copy import deepcopy
from dataclasses import asdict, replace
import json

import pytest

from nano_gym.contracts import EpisodeKey, ModelDecision, ToolCall
from nano_gym.engine import EpisodeRunner
from nano_gym.environments.order_fulfillment import OrderEnvironment, OrderVerifier, order_task
from nano_gym.events import EventJournal, episode_identity
from nano_gym.health import HealthChecker
from nano_gym.model import ScriptedModel
from nano_gym.trajectory import TrajectoryProjector


def script(raw='{"order_id":"O-101"}', *, batch=False):
    calls = (ToolCall("t1", "reserve_order", raw),)
    if batch:
        calls += (ToolCall("t2", "ship_order", raw),)
    return ScriptedModel([ModelDecision("m1", calls), ModelDecision("m2", final_text="done")])


def run(model=None, env=None, verifier=None, **budgets):
    runner = EpisodeRunner(env or OrderEnvironment(), verifier or OrderVerifier(), **budgets)
    return asyncio.run(runner.run_detailed(order_task(), model or script(batch=True)))


def codes(health):
    return {item["code"] for item in health["findings"]}


def check(result, trace=None, events=None):
    return HealthChecker().check(result.journal if events is None else events,
                                 result.record.trajectory if trace is None else trace)


def test_identity_uses_full_key_and_does_not_alias_capture_ids_or_delimiters():
    keys = [
        EpisodeKey("a|b", "c", "task", "r0"), EpisodeKey("a", "b|c", "task", "r0"),
        EpisodeKey("a", "b|c", "other", "r0"), EpisodeKey("a", "b|c", "other", "r0", 1),
    ]
    assert len({episode_identity(key) for key in keys}) == 4
    assert len({key.capture_id for key in keys}) == 2


def test_journal_snapshots_are_isolated_from_inputs_and_from_readers():
    journal = EventJournal(order_task().key)
    payload = {"nested": {"value": 1}}
    journal.append("sample", "runner", payload)
    payload["nested"]["value"] = 2
    snapshot = journal.snapshot()
    snapshot[0].payload["nested"]["value"] = 3
    assert journal.snapshot()[0].payload["nested"]["value"] == 1
    assert json.loads(json.dumps(journal.to_dicts()))[0]["seq"] == 1


@pytest.mark.parametrize("payload", [{"x": float("nan")}, {"x": object()}])
def test_journal_rejects_unserializable_facts_without_consuming_sequence(payload):
    journal = EventJournal(order_task().key)
    with pytest.raises((ValueError, TypeError)):
        journal.append("sample", "runner", payload)
    assert len(journal) == 0


def test_invalid_json_preserves_failed_processing_and_zero_actual_dispatch():
    class CountExecute(OrderEnvironment):
        calls = 0

        async def execute(self, state, name, args):
            self.calls += 1
            return await super().execute(state, name, args)

    env = CountExecute()
    result = run(script("{invalid"), env=env)
    assert env.calls == 0
    assert sum(event.kind == "tool_requested" for event in result.journal) == 1
    assert sum(event.kind == "tool_execution" for event in result.journal) == 1
    assert sum(event.kind == "tool_dispatch" for event in result.journal) == 0
    tool = result.record.trajectory["tool_calls"][0]
    assert tool["arguments_json"] == "{invalid"
    assert tool["error_type"] == "JSONDecodeError"
    assert tool["dispatch_attempted"] is False and tool["execution_started"] is False
    assert tool["status"] == "failed_invalid_arguments"
    assert result.record.verification.reward == 0.0
    assert result.record.evidence_health["verdict"] == "healthy"


def test_pending_request_is_unobserved_and_not_inferred_to_have_executed():
    result = run(script())
    cut = next(index for index, event in enumerate(result.journal) if event.kind == "tool_requested") + 1
    prefix = result.journal[:cut]
    trace = TrajectoryProjector().project(prefix)
    assert trace["tool_calls"][0]["status"] == "unobserved"
    assert trace["tool_calls"][0]["dispatch_attempted"] is None
    health = HealthChecker().check(prefix, trace)
    assert health["verdict"] == "unobserved" and not health["findings"]


def test_budget_tail_is_known_not_executed_with_no_executor_processing_event():
    result = run(max_tool_calls=1)
    tail = result.record.trajectory["tool_calls"][1]
    assert tail["status"] == "not_executed" and tail["dispatch_attempted"] is False
    assert "processing_event_id" not in tail and "execution_event_id" not in tail
    assert sum(event.kind == "tool_requested" for event in result.journal) == 2
    assert sum(event.kind == "tool_processing" for event in result.journal) == 1
    assert result.record.evidence_health["verdict"] == "healthy"


def test_deleting_an_existing_execution_from_trace_is_found_without_projector_gap():
    result = run(script("{invalid"))
    original = deepcopy(result.journal)
    trace = deepcopy(result.record.trajectory)
    trace["tool_calls"].clear()
    trace["gaps"].clear()
    health = check(result, trace)
    assert "projection_missing_tool_execution" in codes(health)
    assert health["verdict"] == "unhealthy"
    assert result.journal == original


def test_deleting_only_execution_fields_is_also_detected():
    result = run()
    trace = deepcopy(result.record.trajectory)
    del trace["tool_calls"][0]["execution_event_id"]
    del trace["tool_calls"][0]["execution"]
    assert "projection_missing_tool_execution" in codes(check(result, trace))


def test_same_number_of_records_with_swapped_ids_is_not_healthy():
    result = run()
    trace = deepcopy(result.record.trajectory)
    trace["tool_calls"][0]["tool_call_id"], trace["tool_calls"][1]["tool_call_id"] = "t2", "t1"
    assert "projection_correlation_conflict" in codes(check(result, trace))


def test_retaining_event_id_but_rewriting_error_as_success_is_detected():
    result = run(script("{invalid"))
    trace = deepcopy(result.record.trajectory)
    row = trace["tool_calls"][0]
    row["error_type"] = row["execution"]["error_type"] = None
    row["status"] = row["execution"]["status"] = "completed"
    assert "projection_payload_conflict" in codes(check(result, trace))


def test_duplicate_projection_reference_is_detected():
    result = run()
    trace = deepcopy(result.record.trajectory)
    trace["tool_calls"].append(deepcopy(trace["tool_calls"][0]))
    assert "projection_missing_or_duplicate_event" in codes(check(result, trace))


@pytest.mark.parametrize("collection,fake", [
    ("model_calls", {"status": "completed", "output": {"decision": {"tool_calls": []}}}),
    ("tool_calls", {"status": "completed", "execution": {"status": "completed", "dispatch_attempted": True}}),
    ("lifecycle", {"event_id": "invented", "kind": "verify", "source": "runner", "payload": {}}),
    ("conversation", {"source_event_id": "invented", "role": "assistant", "content": "invented"}),
])
def test_fabricated_projection_records_are_rejected(collection, fake):
    result = run()
    trace = deepcopy(result.record.trajectory)
    trace[collection].append(fake)
    health = check(result, trace)
    assert health["verdict"] == "unhealthy"
    assert "projection_unbacked_record" in codes(health)


def test_projector_preserves_conflicting_duplicate_evidence_as_gap():
    result = run()
    event = next(event for event in result.journal if event.kind == "tool_execution")
    events = result.journal + (replace(event, payload={**event.payload, "status": "different"}),)
    trace = TrajectoryProjector().project(events)
    assert any(gap["code"] == "duplicate_evidence" for gap in trace["gaps"])
    assert check(result, trace, events)["verdict"] == "unhealthy"


def test_missing_correlation_id_is_not_repaired_by_position():
    result = run()
    events = tuple(replace(event, tool_call_id=None) if event.kind == "tool_requested" and event.tool_call_id == "t1"
                   else event for event in result.journal)
    trace = TrajectoryProjector().project(events)
    assert any(row["tool_call_id"] is None for row in trace["tool_calls"])
    assert any(gap["code"] == "missing_tool_identity" for gap in trace["gaps"])
    assert check(result, trace, events)["verdict"] == "unhealthy"


def test_association_uses_ids_even_when_source_input_order_is_reversed():
    result = run()
    trace = TrajectoryProjector().project(tuple(reversed(result.journal)))
    tools = {row["tool_call_id"]: row for row in trace["tool_calls"]}
    assert tools["t1"]["execution"]["result"]["status"] == "reserved"
    assert tools["t2"]["execution"]["result"]["status"] == "shipped"
    # This is not a valid ordered Journal, despite correct ID-based joins.
    assert check(result, trace, tuple(reversed(result.journal)))["verdict"] == "unhealthy"


def test_episode_identity_conflict_is_reported_without_rewriting_source():
    result = run()
    events = tuple(replace(event, episode_id="other-episode") if event.kind == "tool_execution" else event
                   for event in result.journal)
    trace = TrajectoryProjector().project(events)
    assert any(row["episode_id"] == "other-episode" for row in trace["tool_calls"])
    assert check(result, trace, events)["verdict"] == "unhealthy"


def test_missing_middle_journal_event_is_detected_by_sequence_and_counts():
    result = run()
    events = tuple(event for event in result.journal if not (event.kind == "tool_processing" and event.tool_call_id == "t1"))
    trace = TrajectoryProjector().project(events)
    health = check(result, trace, events)
    assert "journal_sequence_gap_or_conflict" in codes(health)
    assert "execution_count_mismatch" in codes(health)


def test_missing_tail_seal_makes_completeness_unobserved():
    result = run()
    prefix = result.journal[:-1]
    health = check(result, TrajectoryProjector().project(prefix), prefix)
    assert health["verdict"] == "unobserved" and "lifecycle" in health["unobserved_checks"]


def test_empty_source_does_not_support_a_healthy_claim():
    health = HealthChecker().check((), TrajectoryProjector().project(()))
    assert health["verdict"] == "unobserved" and health["unobserved_checks"]


def test_known_error_takes_priority_over_missing_evidence():
    result = run()
    trace = deepcopy(result.record.trajectory)
    trace["tool_calls"].clear()
    prefix = result.journal[:-1]
    health = check(result, trace, prefix)
    assert health["verdict"] == "unhealthy" and health["unobserved_checks"]


def test_healthy_projection_does_not_mutate_source_or_reward():
    result = run(script("{invalid"))
    before = deepcopy(result.journal)
    record = deepcopy(asdict(result.record))
    assert check(result)["verdict"] == "healthy"
    assert result.journal == before and asdict(result.record) == record


def test_verifier_receives_prefix_and_final_trace_contains_verify_and_close():
    class InspectVerifier(OrderVerifier):
        async def verify(self, public, private, state, trace):
            assert len(trace["tool_calls"]) == 2
            assert all(row["status"] == "completed" for row in trace["tool_calls"])
            assert not any(row["kind"] in ("verify", "close_result") for row in trace["lifecycle"])
            return await super().verify(public, private, state, trace)

    result = run(verifier=InspectVerifier())
    assert result.record.verification.reward == 1.0
    assert {row["kind"] for row in result.record.trajectory["lifecycle"]} >= {"verify", "close_result", "episode_end"}


def test_successful_score_survives_a_projector_that_silently_drops_tools():
    class DroppingProjector(TrajectoryProjector):
        def project(self, events, episode_id=None):
            trace = super().project(events, episode_id)
            trace["tool_calls"] = []
            trace["gaps"] = []
            return trace

    runner = EpisodeRunner(OrderEnvironment(), OrderVerifier())
    runner.projector = DroppingProjector()
    result = asyncio.run(runner.run_detailed(order_task(), script(batch=True)))
    assert result.record.verification.reward == 1.0
    assert result.record.evidence_health["verdict"] == "unhealthy"
    assert "projection_missing_tool_execution" in codes(result.record.evidence_health)


def test_projector_crash_is_explicit_and_does_not_erase_score_or_raw_events():
    class BrokenProjector:
        def project(self, events, episode_id=None):
            raise RuntimeError("projection failed")

    runner = EpisodeRunner(OrderEnvironment(), OrderVerifier())
    runner.projector = BrokenProjector()
    result = asyncio.run(runner.run_detailed(order_task(), script(batch=True)))
    assert result.record.verification.reward == 1.0 and result.state.closed
    assert result.record.trajectory["projection_status"] == "failed"
    assert result.record.evidence_health["verdict"] == "unhealthy"
    assert any(event.kind == "tool_execution" for event in result.journal)


def test_measurement_failure_can_have_complete_evidence():
    class BrokenVerifier:
        async def verify(self, public, private, state, trace):
            raise RuntimeError("unavailable")

    result = run(verifier=BrokenVerifier())
    assert result.record.verification.reward is None and result.record.verification.mask_sample
    assert result.record.evidence_health["verdict"] == "healthy"


def test_model_error_before_decision_keeps_runtime_invocation_identity():
    result = run(ScriptedModel([]))
    errors = [event for event in result.journal if event.kind == "model_error"]
    assert errors[0].invocation_id == "model-1" and errors[0].model_call_id is None
    assert result.record.trajectory["model_calls"][0]["status"] == "failed"
    assert result.record.evidence_health["verdict"] == "healthy"


@pytest.mark.parametrize("trace", [{"schema_version": "wrong"}, {"model_calls": None}])
def test_malformed_projection_never_becomes_healthy(trace):
    result = run()
    assert check(result, trace)["verdict"] == "unhealthy"


def test_zero_model_budget_has_evidence_for_observed_zero_calls():
    result = run(max_model_calls=0)
    assert result.record.trajectory["model_calls"] == []
    assert result.record.evidence_health["verdict"] == "healthy"


def test_source_correlation_conflict_is_detected_even_if_projector_gaps_are_removed():
    result = run()
    events = tuple(replace(event, model_call_id="wrong-model") if event.kind == "tool_requested" else event
                   for event in result.journal)
    trace = TrajectoryProjector().project(events)
    trace["gaps"] = []
    assert "tool_model_reference_conflict" in codes(check(result, trace, events))


def test_missing_model_invocation_is_detected_without_trusting_projector_gap():
    result = run(ScriptedModel([ModelDecision("m1", final_text="done")]))
    events = tuple(replace(event, invocation_id=None) if event.kind in ("model_call", "model_output") else event
                   for event in result.journal)
    trace = TrajectoryProjector().project(events)
    trace["gaps"] = []
    assert "missing_model_invocation_id" in codes(check(result, trace, events))


@pytest.mark.parametrize("field,value,expected", [
    ("seeded", False, "seed_lifecycle_conflict"),
    ("verification", None, "verification_evidence_conflict"),
])
def test_end_receipt_cannot_contradict_observed_lifecycle(field, value, expected):
    result = run()
    events = result.journal[:-1] + (replace(result.journal[-1], payload={**result.journal[-1].payload, field: value}),)
    trace = TrajectoryProjector().project(events)
    assert expected in codes(check(result, trace, events))


def test_false_execution_flag_cannot_be_replaced_with_numeric_zero():
    result = run(script("{invalid"))
    trace = deepcopy(result.record.trajectory)
    row = trace["tool_calls"][0]
    row["dispatch_attempted"] = row["execution"]["dispatch_attempted"] = 0
    health = check(result, trace)
    assert health["verdict"] == "unhealthy"
    assert "projection_payload_conflict" in codes(health)

"""Persisted evidence must retain failures and permit independent rechecks."""
import asyncio
from dataclasses import asdict, replace
import json
import subprocess
import sys

import pytest

import nano_gym
from nano_gym.api import SnapshotVerifier, capture
from nano_gym.audit import audit_episode
from nano_gym.cli import main
from nano_gym.contracts import EpisodeKey, EpisodeRecord, ModelDecision, VerificationResult
from nano_gym.engine import EpisodeRunner
from nano_gym.environments.order_fulfillment import OrderEnvironment
from nano_gym.environments.simple_tool_call import WeatherEnvironment, WeatherVerifier, WeatherWorld
from nano_gym.events import Event
from nano_gym.fixtures import fixture
from nano_gym.model import ScriptedModel
from nano_gym.storage import (
    LEGACY_SCHEMA_VERSION, SCHEMA_VERSION, StorageError, StoredEpisode, VerificationSnapshot,
    append_jsonl, current_provenance, dumps_episode, loads_episode, read_jsonl,
)
from nano_gym.trajectory import TrajectoryProjector


def built(environment="weather", scenario="success", *, key=None, env=None, verifier=None, **limits):
    key = key or EpisodeKey("p5-tests", environment, "O-101" if environment == "order" else "weather-Paris", "r0")
    task, script, default_env, default_verifier = fixture(environment, scenario, key)
    return asyncio.run(capture(task, script, env or default_env, verifier or default_verifier, **limits))


def audit(episode):
    return asyncio.run(audit_episode(episode))


@pytest.mark.parametrize("environment", ["order", "weather"])
@pytest.mark.parametrize("scenario,reward", [("success", 1.0), ("claim-only", 0.0), ("invalid-json", 0.0), ("repair-json", 1.0)])
def test_typed_roundtrip_and_offline_regrade(environment, scenario, reward, tmp_path):
    episode = built(environment, scenario)
    path = tmp_path / "episodes.jsonl"
    append_jsonl(path, episode)
    restored, = read_jsonl(path)
    assert asdict(restored) == asdict(episode)
    assert isinstance(restored.record, EpisodeRecord) and isinstance(restored.journal[0], Event)
    assert isinstance(restored.script.steps[0].decision, ModelDecision)
    assert type(restored.script.steps) is tuple and type(restored.record.cleanup_failures) is tuple
    assert restored.record.verification.reward == reward
    assert audit(restored)["status"] == "passed"
    if "json" in scenario:
        raw = restored.script.steps[0].decision.tool_calls[0].arguments_json
        assert raw == "{invalid"
        failed = next(event for event in restored.journal if event.kind == "tool_execution")
        assert failed.payload["error_type"] == "JSONDecodeError"
        assert failed.payload["dispatch_attempted"] is False


def test_public_run_facade_returns_the_original_record_contract():
    task, script, env, verifier = fixture("order", "success", EpisodeKey("api", "orders", "O-101", "r0"))
    record = asyncio.run(nano_gym.run(task, ScriptedModel(script.steps), env, verifier))
    assert type(record) is EpisodeRecord and record.verification.reward == 1


def test_mask_is_not_zero_and_is_not_replaced_by_an_offline_positive_score(tmp_path):
    class BrokenVerifier:
        async def verify(self, *args):
            raise RuntimeError("oracle unavailable")

    masked = built(verifier=BrokenVerifier())
    zero = built(scenario="claim-only", key=EpisodeKey("zero", "weather", "weather-Paris", "r0"))
    path = tmp_path / "mixed.jsonl"
    append_jsonl(path, masked)
    append_jsonl(path, zero)
    first, second = read_jsonl(path)
    assert first.record.verification.reward is None and first.record.verification.mask_sample
    assert second.record.verification.reward == 0 and not second.record.verification.mask_sample
    report = audit(first)
    assert report["status"] == "unobserved" and report["score"]["recomputed"] is None
    assert first.record.verification.reward is None


def test_close_failure_and_verification_time_state_survive_roundtrip():
    class MutatingClose(OrderEnvironment):
        async def close(self, key, state):
            await super().close(key, state)
            state.shipped = 0
            raise RuntimeError("cleanup failed after mutation")

    episode = loads_episode(dumps_episode(built("order", env=MutatingClose())))
    assert episode.authority.data["shipped"] == 2 and episode.authority.data["closed"] is False
    assert episode.record.cleanup_failures[0].stage == "cleanup"
    assert episode.record.verification.reward == 1
    assert audit(episode)["status"] == "passed"


def test_return_timeout_keeps_success_receipt_that_tool_result_cannot_reconstruct():
    from nano_gym.environments.simple_tool_call import WeatherEnvironment

    class LateReturn(WeatherEnvironment):
        async def execute(self, state, name, args):
            await super().execute(state, name, args)
            await asyncio.Event().wait()

    episode = loads_episode(dumps_episode(built(env=LateReturn(), tool_timeout_s=0.01)))
    assert episode.record.execution.status == "failed" and episode.record.verification.reward == 1
    assert len(episode.authority.data["_receipts"]) == 1
    assert episode.record.trajectory["tool_calls"][0]["execution"]["result"] is None
    assert audit(episode)["status"] == "passed"


def test_budget_tail_and_gap_are_preserved():
    episode = loads_episode(dumps_episode(built("order", max_tool_calls=1)))
    assert episode.record.execution.tool_calls == 1 and episode.record.verification.reward == 0
    assert episode.record.trajectory["tool_calls"][1]["status"] == "not_executed"
    assert audit(episode)["status"] == "passed"
    wire = asdict(episode)
    wire["record"]["trajectory"]["gaps"].append({"code": "test_preserved_gap", "severity": "unhealthy", "source_event_ids": []})
    altered = loads_episode(json.dumps(wire))
    assert altered.record.trajectory["gaps"][-1]["code"] == "test_preserved_gap"
    assert audit(altered)["status"] == "failed"


def test_admission_failure_remains_a_failure_not_a_masked_score():
    task, script, env, verifier = fixture("weather", "success", EpisodeKey("admission", "weather", "Paris", "r0"))
    episode = asyncio.run(capture(replace(task, environment_name="wrong"), script, env, verifier))
    restored = loads_episode(dumps_episode(episode))
    assert restored.record.verification is None and restored.record.failure.stage == "admission"
    assert restored.authority.status == "not_reached" and audit(restored)["status"] == "passed"


def test_damaged_projection_is_saved_as_observed_and_detected_after_loading():
    task, script, env, verifier = fixture("weather", "success", EpisodeKey("damage", "weather", "Paris", "r0"))
    observer = SnapshotVerifier(verifier)
    runner = EpisodeRunner(env, observer)

    class Drop(TrajectoryProjector):
        def project(self, events, episode_id=None):
            result = super().project(events, episode_id)
            result["tool_calls"] = []
            return result

    runner.projector = Drop()
    result = asyncio.run(runner.run_detailed(task, ScriptedModel(script.steps)))
    saved = StoredEpisode(task, script, current_provenance(), result.record, result.journal, observer.snapshot)
    restored = loads_episode(dumps_episode(saved))
    report = audit(restored)
    assert restored.record.verification.reward == 1 and restored.record.evidence_health["verdict"] == "unhealthy"
    assert report["score"]["status"] == "matched" and report["status"] == "failed"
    assert report["checks"]["projection_rebuild"] == "failed"


@pytest.mark.parametrize("change", ["record_reward", "private_target", "health", "snapshot_key", "receipt", "script"])
def test_structurally_valid_but_conflicting_artifacts_fail_audit(change):
    wire = asdict(built())
    if change == "record_reward":
        wire["record"]["verification"]["reward"] = 0.0
    elif change == "private_target":
        wire["task"]["private"]["expected_final_state"] = {"city": "Tokyo", "weather": "sunny"}
    elif change == "health":
        wire["record"]["evidence_health"]["verdict"] = "unhealthy"
    elif change == "snapshot_key":
        wire["authority"]["data"]["key"]["run_id"] = "foreign"
    elif change == "receipt":
        wire["authority"]["data"]["_receipts"] = []
    else:
        wire["script"]["steps"][0]["decision"]["tool_calls"][0]["arguments_json"] = '{"city":"Tokyo"}'
    restored = loads_episode(json.dumps(wire))
    assert audit(restored)["status"] == "failed"


def test_unknown_implementation_does_not_silently_apply_current_scorer():
    episode = built()
    episode = replace(episode, provenance=replace(episode.provenance, source_sha256="0" * 64))
    assert audit(episode)["status"] == "unobserved"
    assert audit(episode)["score"]["recomputed"] is None


@pytest.mark.parametrize("override", ["subclass", "instance", "class"])
def test_custom_verifier_score_is_preserved_without_substituting_builtin(override, tmp_path, monkeypatch):
    class HalfCredit(WeatherVerifier):
        async def verify(self, *args):
            return VerificationResult(0.5, True, False)

    verifier = HalfCredit()
    if override == "instance":
        verifier = WeatherVerifier()
        verifier.verify = HalfCredit().verify
    elif override == "class":
        verifier = WeatherVerifier()
        monkeypatch.setattr(WeatherVerifier, "verify", HalfCredit.verify)
    path = tmp_path / "custom.jsonl"
    append_jsonl(path, built(verifier=verifier))
    episode, = read_jsonl(path)
    report = audit(episode)
    assert episode.authority.verifier_id is None and episode.record.verification.reward == 0.5
    assert report["status"] == "unobserved" and report["score"]["recomputed"] is None
    assert "original verifier" in report["score"]["reason"]


def test_world_subclass_with_distinct_behavior_cannot_be_regraded_as_a_builtin_world():
    class HiddenReceiptsWorld(WeatherWorld):
        @property
        def receipts(self):
            return ()

    class HiddenReceiptsEnvironment(WeatherEnvironment):
        async def seed(self, key, public):
            return HiddenReceiptsWorld(key)

    episode = built(env=HiddenReceiptsEnvironment())
    assert episode.authority.status == "unavailable" and episode.record.verification.reward == 0.0
    assert audit(episode)["score"]["status"] == "unobserved"


def test_legacy_record_remains_readable_and_can_share_file_with_current_record(tmp_path):
    current = built()
    wire = asdict(current)
    wire["schema_version"] = LEGACY_SCHEMA_VERSION
    del wire["authority"]["verifier_id"]
    path = tmp_path / "mixed.jsonl"
    legacy_line = json.dumps(wire) + "\n"
    path.write_bytes(legacy_line.encode("utf-8"))
    legacy, = read_jsonl(path)
    assert legacy.record.verification.reward == 1.0 and legacy.authority.verifier_id is None
    assert json.loads(dumps_episode(legacy)) == json.loads(legacy_line)
    assert audit(legacy)["score"]["status"] == "unobserved"
    second = built(key=replace(current.task.key, rollout_id="second"))
    append_jsonl(path, second)
    assert path.read_bytes().startswith(legacy_line.encode("utf-8"))
    first, second = read_jsonl(path)
    assert (first.schema_version, second.schema_version) == (LEGACY_SCHEMA_VERSION, SCHEMA_VERSION)
    assert audit(second)["score"]["status"] == "matched"


def test_history_that_contradicts_a_recorded_tool_result_fails_even_if_projection_matches():
    episode = built(scenario="repair-json")
    events = []
    for event in episode.journal:
        if event.kind == "model_call" and event.invocation_id == "model-2":
            history = [dict(item, error_type="DifferentError") if item["role"] == "tool" else item
                       for item in event.payload["history"]]
            event = replace(event, payload=dict(event.payload, history=history))
        events.append(event)
    projector = TrajectoryProjector()
    prefix_len = next(event.seq for event in events if event.kind == "verify_started")
    altered = replace(
        episode,
        journal=tuple(events),
        record=replace(episode.record, trajectory=projector.project(events)),
        authority=replace(episode.authority, trace=projector.project(events[:prefix_len])),
    )
    report = audit(loads_episode(dumps_episode(altered)))
    assert report["checks"]["projection_rebuild"] == report["checks"]["script_feedback_binding"] == "passed"
    assert report["status"] == "failed"
    assert "model_input_history_conflict" in {item["code"] for item in report["evidence_health"]["findings"]}


def test_offline_audit_does_not_execute_tools_or_modify_saved_facts(monkeypatch):
    from nano_gym.environments.simple_tool_call import WeatherEnvironment
    episode = built()
    before = dumps_episode(episode)

    async def forbidden(*args):
        raise AssertionError("offline audit must not dispatch")

    monkeypatch.setattr(WeatherEnvironment, "execute", forbidden)
    assert audit(episode)["status"] == "passed"
    assert dumps_episode(episode) == before


def test_missing_authority_is_unobserved_not_zero():
    episode = replace(built(), authority=VerificationSnapshot("unavailable", trace=built().authority.trace, reason="lost snapshot"))
    report = audit(episode)
    assert episode.record.verification.reward == 1 and report["score"]["status"] == "unobserved"


@pytest.mark.parametrize("change", ["version", "extra", "reward_bool", "masked_zero", "xor", "seq_bool", "attempt_bool", "cleanup", "unknown_state"])
def test_reader_rejects_invalid_nested_contracts_without_coercion(change):
    wire = asdict(built())
    if change == "version":
        wire["schema_version"] = "future/999"
    elif change == "extra":
        wire["surprise"] = True
    elif change == "reward_bool":
        wire["record"]["verification"]["reward"] = True
    elif change == "masked_zero":
        wire["record"]["verification"].update(reward=0, measurement_valid=False, mask_sample=True, failure_kind="missing")
    elif change == "xor":
        wire["record"]["failure"] = {"stage": "seed", "kind": "failure", "reason": "test", "terminal": True}
    elif change == "seq_bool":
        wire["journal"][0]["seq"] = True
    elif change == "attempt_bool":
        wire["record"]["identity"]["attempt"] = True
    elif change == "cleanup":
        wire["record"]["cleanup_failures"] = [None]
    else:
        wire["authority"]["state_type"] = "future_state/1"
    with pytest.raises(StorageError):
        loads_episode(json.dumps(wire))


@pytest.mark.parametrize("bad", ['{"schema_version":1,"schema_version":2}', '{"x":NaN}', '{"x":Infinity}', '{"x":1e999}', '{broken', '[]'])
def test_strict_json_rejects_ambiguous_or_nonfinite_input(bad):
    with pytest.raises(StorageError):
        loads_episode(bad)


def test_writer_validation_failure_leaves_existing_file_untouched(tmp_path):
    path = tmp_path / "episodes.jsonl"
    episode = built()
    append_jsonl(path, episode)
    before = path.read_bytes()
    episode.record.verification.components["bad"] = float("nan")
    with pytest.raises(StorageError):
        append_jsonl(path, episode)
    assert path.read_bytes() == before


@pytest.mark.parametrize("bad_row", ["\n", "{partial\n", '{"schema_version":"future"}\n'])
def test_bad_row_has_path_and_line_number_and_append_never_repairs_it(bad_row, tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text(dumps_episode(built()) + "\n" + bad_row, encoding="utf-8")
    before = path.read_bytes()
    with pytest.raises(StorageError, match=r"bad.jsonl:2:"):
        read_jsonl(path)
    with pytest.raises(StorageError):
        append_jsonl(path, built(key=EpisodeKey("other", "weather", "weather-Paris", "r0")))
    assert path.read_bytes() == before


def test_invalid_utf8_is_reported(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_bytes(b"\xff")
    with pytest.raises(StorageError, match="invalid UTF-8"):
        read_jsonl(path)


def test_full_identity_dedup_and_final_line_without_newline(tmp_path):
    path = tmp_path / "episodes.jsonl"
    first = built()
    path.write_text(dumps_episode(first), encoding="utf-8")
    with pytest.raises(StorageError, match="duplicate"):
        append_jsonl(path, first)
    second = built(key=replace(first.task.key, run_id="other-run"))
    third = built(key=replace(first.task.key, attempt=1))
    append_jsonl(path, second)
    append_jsonl(path, third)
    assert len(read_jsonl(path)) == 3 and len(path.read_text().splitlines()) == 3
    with path.open("a", encoding="utf-8") as stream:
        stream.write(dumps_episode(first) + "\n")
    with pytest.raises(StorageError, match="duplicate full Episode"):
        read_jsonl(path)


def test_external_cancellation_propagates_without_a_complete_saved_episode():
    class CancelVerifier:
        async def verify(self, *args):
            raise asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        built(verifier=CancelVerifier())


@pytest.mark.parametrize("environment", ["order", "weather"])
def test_module_cli_runs_outside_checkout_then_inspects_and_audits(environment, tmp_path):
    path = tmp_path / "episodes.jsonl"
    def invoke(*args):
        return subprocess.run([sys.executable, "-m", "nano_gym", *args], cwd=tmp_path, text=True, capture_output=True)
    ran = invoke("run", "--environment", environment, "--scenario", "repair-json", "--output", str(path))
    assert ran.returncode == 0, ran.stderr
    report = invoke("audit", str(path))
    assert report.returncode == 0, report.stderr + report.stdout
    assert json.loads(report.stdout)["episodes"][0]["score"]["status"] == "matched"
    inspected = invoke("inspect", str(path))
    assert inspected.returncode == 0 and json.loads(inspected.stdout)["episodes"][0]["verification"]["reward"] == 1


def test_cli_exit_codes_distinguish_audit_failure_and_bad_input(tmp_path, capsys):
    path = tmp_path / "episodes.jsonl"
    episode = built()
    append_jsonl(path, replace(episode, provenance=replace(episode.provenance, source_sha256="0" * 64)))
    assert main(["audit", str(path)]) == 1
    assert main(["inspect", str(path)]) == 0
    path.write_text("{broken", encoding="utf-8")
    assert main(["audit", str(path)]) == 2
    assert "episodes.jsonl:1" in capsys.readouterr().err


@pytest.mark.parametrize("masked", [True, False])
def test_authority_identity_conflict_is_failed_even_when_scoring_is_unobserved(masked):
    class BrokenVerifier:
        async def verify(self, *args):
            raise RuntimeError("oracle unavailable")

    wire = asdict(built(verifier=BrokenVerifier()) if masked else built())
    wire["authority"]["data"]["key"]["run_id"] = "foreign-run"
    if not masked:
        wire["provenance"]["source_sha256"] = "0" * 64
    report = audit(loads_episode(json.dumps(wire)))
    assert report["status"] == "failed"
    assert report["checks"]["authority_identity"] == "failed"
    assert report["score"]["status"] == "unobserved" and report["score"]["recomputed"] is None


def test_declared_feedback_must_have_been_present_before_a_successful_script_output():
    wire = asdict(built())
    wire["script"]["steps"][0]["requires_tool_results"] = ["never-observed"]
    report = audit(loads_episode(json.dumps(wire)))
    assert report["checks"]["script_output_binding"] == "passed"
    assert report["checks"]["script_feedback_binding"] == "failed" and report["status"] == "failed"


def test_full_chain_keeps_committed_lookup_timeout_cleanup_and_offline_score(tmp_path):
    from nano_gym.environments.simple_tool_call import WeatherEnvironment

    class LateAndBrokenClose(WeatherEnvironment):
        async def execute(self, state, name, args):
            await super().execute(state, name, args)
            await asyncio.Event().wait()

        async def close(self, key, state):
            await super().close(key, state)
            raise RuntimeError("injected cleanup failure")

    episode = built(env=LateAndBrokenClose(), tool_timeout_s=0.01)
    path = tmp_path / "combined.jsonl"
    append_jsonl(path, episode)
    restored, = read_jsonl(path)
    assert restored.record.execution.stop_reason == "tool_timeout"
    assert restored.record.verification.reward == 1 and len(restored.authority.data["_receipts"]) == 1
    assert len(restored.record.cleanup_failures) == 1
    assert audit(restored)["status"] == "passed"

"""P0-D contract tests: outcome XOR, failure semantics, explicit evidence."""
from dataclasses import asdict
import json

import pytest

from nano_gym.contracts import (
    EpisodeKey, EpisodeFailure, ExecutionSummary, EpisodeRecord, VerificationResult,
)


def key():
    return EpisodeKey("demo", "orders", "O-101", "r1")


def summary(status="completed", **kw):
    return ExecutionSummary(status, "final_answer", kw.get("model_calls", 1), kw.get("tool_calls", 0))


def scored(value=1.0):
    return VerificationResult(value, True, False)


def unscored():
    return VerificationResult(None, False, True, failure_kind="verifier_unavailable")


def failure(stage="agent"):
    return EpisodeFailure(stage, "agent_run_error", "exited", False)


def record(**kw):
    return EpisodeRecord(key(), summary(), **kw)


def test_valid_scored_result_and_valid_zero():
    for reward in (0.0, 1.0):
        r = record(verification=scored(reward))
        assert r.failure is None and r.verification.reward == reward
        assert r.trajectory is None and r.evidence_health is None


def test_unscorable_verification_is_not_episode_failure():
    r = record(verification=unscored())
    assert r.failure is None
    assert r.verification.mask_sample
    assert r.verification.reward is None


def test_failure_requires_no_verification():
    r = record(failure=failure("seed"))
    assert r.verification is None


@pytest.mark.parametrize("kwargs", [{}, {"verification": scored(), "failure": failure()}])
def test_xor_outcomes(kwargs):
    with pytest.raises(ValueError, match="exactly one"):
        record(**kwargs)


def test_cleanup_failure_does_not_override_main_result():
    cleanup = EpisodeFailure("cleanup", "session_release_failed", "close timeout", False)
    r = record(verification=scored(), cleanup_failures=(cleanup,))
    assert r.verification.reward == 1.0
    assert r.failure is None
    assert len(r.cleanup_failures) == 1


def test_cleanup_failure_with_episode_failure():
    cleanup = EpisodeFailure("cleanup", "session_release_failed", "close timeout", True)
    r = record(failure=failure("seed"), cleanup_failures=(cleanup,))
    assert r.failure.stage == "seed"


def test_evidence_absence_not_automatically_healthy():
    r = record(verification=scored())
    assert r.trajectory is None and r.evidence_health is None
    with pytest.raises(ValueError, match="requires observed trajectory"):
        record(verification=scored(), evidence_health={"verdict": "healthy"})


def test_explicit_evidence_is_accepted_and_snapshotted():
    trajectory = {"schema_version":"0.1", "model_calls": []}
    health = {"verdict":"unobserved", "findings": []}
    r = record(verification=scored(), trajectory=trajectory, evidence_health=health)
    trajectory["schema_version"] = "WRONG"
    health["verdict"] = "healthy"
    assert r.trajectory["schema_version"] == "0.1"
    assert r.evidence_health["verdict"] == "unobserved"
    assert json.loads(json.dumps(asdict(r), allow_nan=False))["evidence_health"]["verdict"] == "unobserved"


@pytest.mark.parametrize("data", [[], {}, {"x": object()}, {"x": float("nan")}])
def test_invalid_trajectory_rejected(data):
    with pytest.raises(ValueError, match="trajectory"):
        record(verification=scored(), trajectory=data)


@pytest.mark.parametrize("bad", ["healthy", {"verdict":"unknown"}, {"verdict": "healthy", "x": object()}])
def test_invalid_health_rejected(bad):
    with pytest.raises(ValueError, match="evidence_health"):
        record(verification=scored(), trajectory={"schema_version":"0.1"}, evidence_health=bad)


@pytest.mark.parametrize("count", [-1, 1.5, True, "3"])
def test_negative_noninteger_counters_rejected(count):
    with pytest.raises(ValueError, match="model_calls"):
        summary(model_calls=count)
    with pytest.raises(ValueError, match="tool_calls"):
        summary(tool_calls=count)


@pytest.mark.parametrize("kwargs", [
    dict(stage="wat",kind="error",reason="bad",terminal=True),
    dict(stage="agent",kind="",reason="bad",terminal=True),
    dict(stage="agent",kind="error",reason=" ",terminal=True),
    dict(stage="agent",kind="error",reason="bad",terminal=1),
])
def test_invalid_failure_rejected(kwargs):
    with pytest.raises(ValueError):
        EpisodeFailure(**kwargs)


def test_summary_status_and_reason_validated():
    with pytest.raises(ValueError):
        ExecutionSummary("unknown", "reason", 0, 0)
    with pytest.raises(ValueError):
        ExecutionSummary("completed", " ", 0, 0)


def test_cleanup_stage_validated():
    with pytest.raises(ValueError, match="cleanup_failures"):
        record(verification=scored(), cleanup_failures=(failure("agent"),))


def test_no_private_task_oracle_in_serialized_record():
    r = record(verification=scored())
    payload = json.dumps(asdict(r), allow_nan=False)
    assert "expected_final_state" not in payload

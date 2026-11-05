"""Acceptance tests: start RED, fill __post_init__ and reach GREEN.

Run in stages:
  python -m pytest -q tests/test_p0_contracts.py -k key
  python -m pytest -q tests/test_p0_contracts.py -k decision
  python -m pytest -q tests/test_p0_contracts.py -k verification
  python -m pytest -q tests/test_p0_contracts.py -k record
"""

import json
import math
from dataclasses import asdict

import pytest

from nano_gym.contracts import (
    EpisodeFailure, EpisodeKey, EpisodeRecord, ExecutionSummary, ModelDecision,
    PrivateSpec, PublicTask, Task, ToolCall, VerificationResult,
)


def key(*, rollout_id="r0", attempt=0, task_id="O-101"):
    return EpisodeKey(
        run_id="demo-001", taskset="orders", task_id=task_id,
        rollout_id=rollout_id, attempt=attempt,
    )


def execution():
    return ExecutionSummary(
        status="completed", stop_reason="final_answer", model_calls=3, tool_calls=2,
    )


def valid_reward(reward=1.0):
    return VerificationResult(
        reward=reward, measurement_valid=True, mask_sample=False,
        components={"state": reward},
    )


def test_key_capture_id_distinguishes_attempts():
    assert key(attempt=0).capture_id == "r0"
    assert key(attempt=2).capture_id == "r0-a2"
    assert key(attempt=0) != key(attempt=2)


@pytest.mark.parametrize("bad", ["", " ", "bad/id", "r0-a1"])
def test_key_rejects_bad_rollout_id(bad):
    with pytest.raises(ValueError):
        key(rollout_id=bad)


def test_key_rejects_negative_attempt():
    with pytest.raises(ValueError):
        key(attempt=-1)


def test_key_rejects_empty_task_id():
    with pytest.raises(ValueError):
        key(task_id="  ")


def test_task_public_private_are_distinct():
    task = Task(
        key=key(),
        public=PublicTask(
            prompt="请将订单 O-101 发货", tools_allowed=("reserve_order", "ship_order"),
        ),
        private=PrivateSpec(
            expected_final_state={"status": "shipped", "available": 3},
            scoring_rule="order_state_v1",
        ),
        environment_name="order_fulfillment", task_version="1",
    )
    # Future AgentHarness gets ONLY task.public, not the whole task.
    exposed = json.dumps(asdict(task.public), ensure_ascii=False)
    assert "shipped" not in exposed
    assert "order_state_v1" not in exposed
    assert task.private.expected_final_state["available"] == 3


def test_decision_valid_tool_call_or_final_answer():
    call = ToolCall(
        tool_call_id="t1", tool_name="reserve_order",
        arguments_json='{"order_id":"O-101"}',
    )
    assert ModelDecision(model_call_id="m1", tool_calls=(call,)).final_text is None
    assert ModelDecision(model_call_id="m2", final_text="已发货").tool_calls == ()


@pytest.mark.parametrize("kwargs", [
    {},
    {"final_text": "done", "tool_calls": (ToolCall("t1", "reserve_order", "{}"),)},
])
def test_decision_rejects_empty_or_ambiguous_action(kwargs):
    with pytest.raises(ValueError):
        ModelDecision(model_call_id="m1", **kwargs)


def test_decision_rejects_duplicate_tool_call_ids():
    calls = (ToolCall("t1", "reserve_order", "{}"), ToolCall("t1", "ship_order", "{}"))
    with pytest.raises(ValueError):
        ModelDecision(model_call_id="m1", tool_calls=calls)


def test_verification_zero_is_a_valid_score():
    v = valid_reward(0.0)
    assert v.measurement_valid and not v.mask_sample and v.reward == 0.0


@pytest.mark.parametrize("invalid_reward", [-0.1, 1.1, math.nan, math.inf])
def test_verification_rejects_invalid_numeric_reward(invalid_reward):
    with pytest.raises(ValueError):
        valid_reward(invalid_reward)


def test_verification_requires_mask_for_unmeasurable_result():
    v = VerificationResult(
        reward=None, measurement_valid=False, mask_sample=True,
        components={}, failure_kind="verifier_unavailable",
        failure_reason="Cannot read authoritative state",
    )
    assert v.reward is None and v.mask_sample
    with pytest.raises(ValueError):
        VerificationResult(
            reward=0.0, measurement_valid=False, mask_sample=True,
            failure_kind="verifier_unavailable",
        )
    with pytest.raises(ValueError):
        VerificationResult(
            reward=None, measurement_valid=False, mask_sample=False,
            failure_kind="verifier_unavailable",
        )
    with pytest.raises(ValueError):
        VerificationResult(
            reward=None, measurement_valid=False, mask_sample=True,
        )


def test_record_serializes_without_fake_trajectory_or_oracle():
    record = EpisodeRecord(identity=key(), execution=execution(), verification=valid_reward())
    payload = json.loads(json.dumps(asdict(record), ensure_ascii=False))
    assert payload["identity"]["attempt"] == 0
    assert payload["verification"]["reward"] == 1.0
    assert payload["trajectory"] is None
    assert payload["evidence_health"] is None
    assert "expected_final_state" not in payload


def test_record_requires_verification_xor_failure():
    failure = EpisodeFailure(stage="seed", kind="resource_unavailable", reason="No state", terminal=True)
    with pytest.raises(ValueError):
        EpisodeRecord(identity=key(), execution=execution())
    with pytest.raises(ValueError):
        EpisodeRecord(identity=key(), execution=execution(), verification=valid_reward(), failure=failure)
    record = EpisodeRecord(identity=key(), execution=execution(), failure=failure)
    assert record.verification is None and record.failure == failure

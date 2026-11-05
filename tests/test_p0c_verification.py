"""P0-C: scoring validity, diagnostic components, and negative contracts.

No model API, HTTP, tool execution, or verifier backend is involved.
"""

import json
from dataclasses import FrozenInstanceError, asdict

import pytest

from nano_gym.contracts import VerificationResult


def scored(reward=1.0, **kwargs):
    return VerificationResult(
        reward=reward,
        measurement_valid=True,
        mask_sample=False,
        **kwargs,
    )


def unscored(**kwargs):
    return VerificationResult(
        reward=None,
        measurement_valid=False,
        mask_sample=True,
        failure_kind="verifier_unavailable",
        **kwargs,
    )


@pytest.mark.parametrize("reward", [0.0, 0.25, 0.5, 1.0, 0, 1, 1e-12])
def test_valid_rewards_include_zero_and_one(reward):
    result = scored(reward, components={"state": reward})
    assert result.measurement_valid is True
    assert result.mask_sample is False
    assert result.reward == reward
    assert isinstance(result.reward, float)
    assert isinstance(result.components["state"], float)


@pytest.mark.parametrize("bad", [None, -1, -0.01, 1.000001, 100, float("nan"), float("inf"), -float("inf"), True, False, "0", "1.0", [], {}])
def test_valid_reward_rejects_invalid_values(bad):
    with pytest.raises(ValueError, match="reward"):
        scored(bad)


@pytest.mark.parametrize("bad", [0, 1, None, "yes", "", [], 3])
def test_measurement_valid_requires_actual_bool(bad):
    with pytest.raises(ValueError, match="measurement_valid"):
        VerificationResult(reward=0.0, measurement_valid=bad, mask_sample=False)


@pytest.mark.parametrize("bad", [0, 1, None, "no", {}, 3.14])
def test_mask_sample_requires_actual_bool(bad):
    with pytest.raises(ValueError, match="mask_sample"):
        VerificationResult(reward=0.0, measurement_valid=True, mask_sample=bad)


def test_valid_measurement_must_not_be_masked():
    with pytest.raises(ValueError, match="must not be masked"):
        VerificationResult(reward=1.0, measurement_valid=True, mask_sample=True)


def test_valid_measurement_cannot_have_missing_reward():
    with pytest.raises(ValueError, match="requires a numeric reward"):
        VerificationResult(reward=None, measurement_valid=True, mask_sample=False)


def test_unscored_verification_is_not_zero():
    result = unscored(failure_reason="authoritative state missing")
    assert result.reward is None
    assert result.measurement_valid is False
    assert result.mask_sample is True
    assert result.failure_kind == "verifier_unavailable"


def test_unscored_cannot_be_unmasked():
    with pytest.raises(ValueError, match="must be masked"):
        VerificationResult(reward=None, measurement_valid=False, mask_sample=False, failure_kind="verifier_unavailable")


@pytest.mark.parametrize("bad", [0, 0.0, 0.5, 1, -0.1, float("nan")])
def test_unscored_cannot_carry_even_placeholder_reward(bad):
    with pytest.raises(ValueError, match="reward=None"):
        VerificationResult(reward=bad, measurement_valid=False, mask_sample=True, failure_kind="verifier_unavailable")


@pytest.mark.parametrize("kind", [None, "", "   ", 9, False])
def test_unscored_needs_nonblank_failure_kind(kind):
    with pytest.raises(ValueError, match="failure_kind"):
        VerificationResult(reward=None, measurement_valid=False, mask_sample=True, failure_kind=kind)


@pytest.mark.parametrize("reason", ["", "   ", 2, True, []])
def test_failure_reason_if_provided_must_be_nonblank_string(reason):
    with pytest.raises(ValueError, match="failure_reason"):
        unscored(failure_reason=reason)


def test_nonfatal_failure_kind_does_not_automatically_mask_valid_reward():
    result = scored(
        0.0,
        failure_kind="agent_tool_argument_error",
        failure_reason="The model supplied invalid JSON, but the world was verified",
    )
    assert result.reward == 0.0
    assert not result.mask_sample
    assert result.failure_kind == "agent_tool_argument_error"


def test_unscored_may_retain_partial_components_as_diagnostics():
    result = unscored(components={"communication": 1.0, "state": 0.0})
    assert result.reward is None
    assert result.mask_sample
    assert result.components == {"communication": 1.0, "state": 0.0}


def test_components_do_not_define_a_universal_aggregate_formula():
    result = scored(0.4, components={"state": 1.0, "communication": 0.0})
    assert result.reward == 0.4
    # The environment's scoring_rule owns how to combine components.


@pytest.mark.parametrize("bad", [None, [], (), 3, "state"])
def test_components_must_be_dict(bad):
    with pytest.raises(ValueError, match="components must be a dict"):
        scored(0.5, components=bad)


@pytest.mark.parametrize("name", ["", "   ", None, 0, False])
def test_component_name_must_be_nonblank_string(name):
    with pytest.raises(ValueError, match="component names"):
        scored(0.5, components={name: 0.5})


@pytest.mark.parametrize("bad", [-0.01, 1.01, float("nan"), float("inf"), -float("inf"), None, "0.5", True, False, [], {}])
def test_component_score_must_be_finite_unit_interval(bad):
    with pytest.raises(ValueError, match="components"):
        scored(0.5, components={"state": bad})


def test_component_inputs_are_snapshotted_not_referenced():
    supplied = {"state": 1.0}
    result = scored(1.0, components=supplied)
    supplied["state"] = -999
    assert result.components == {"state": 1.0}


def test_score_object_is_frozen_at_top_level():
    result = scored(1.0)
    with pytest.raises(FrozenInstanceError):
        result.reward = 0.0


def test_missing_measurement_is_json_null_and_no_nan():
    result = unscored(failure_reason="read timeout")
    raw = json.dumps(asdict(result), allow_nan=False)
    decoded = json.loads(raw)
    assert decoded["reward"] is None
    assert decoded["mask_sample"] is True
    assert decoded["failure_kind"] == "verifier_unavailable"


def test_metric_denominator_excludes_masked_results_but_counts_zero():
    samples = [scored(1.0), scored(0.0), unscored()]
    eligible = [r.reward for r in samples if not r.mask_sample]
    assert eligible == [1.0, 0.0]
    assert sum(eligible) / len(eligible) == 0.5
    # This is a teaching example, not a metrics aggregator implementation.


def test_large_integer_is_rejected_as_out_of_range_without_overflow():
    with pytest.raises(ValueError, match="reward"):
        scored(10**10000)

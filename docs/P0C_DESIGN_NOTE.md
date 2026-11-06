# Nano-Gym P0-C · VerificationResult Contract

**Historical stage note:** P0-C and P0-D are now complete; the sections below retain the original P0-C-stage discussion, including then-pending work. Current P1 status is in README. This note documents **our** Nano-Gym v0.1 contract, not a claim of wire compatibility with NVIDIA NeMo Gym.

## 1. The scientific question

The agent made a mistake, or did the measurement system fail? An invalid JSON tool request can be a **scoreable failure** if the verifier can reliably establish that the task's target state was not achieved. A missing database snapshot or unavailable judge can make the evaluation **unscoreable**. Conflating those outcomes biases evaluation metrics.

This contract describes a *measurement*; the future Verifier will perform the task-specific assessment. P0-C does not implement a Verifier, a metrics aggregator, or a ToolExecutor.

## 2. Comparison with reviewed source implementations

| Source | Observed practice | What Nano-Gym keeps or simplifies |
|---|---|---|
| [NVIDIA NeMo Gym v0.7.0 `BaseVerifyResponse`](https://github.com/NVIDIA-NeMo/Gym/blob/v0.7.0/nemo_gym/base_resources_server.py) | Numeric `reward`, independent `mask_sample` and diagnostic `failure_kind`/`failure_reason`. A degraded but valid measurement may be unmasked. | Keep distinct validity and diagnostic axes. **Choose `reward=None` for masked results** instead of retaining a numeric placeholder. |
| [NeMo Gym `failure_kinds.py`](https://github.com/NVIDIA-NeMo/Gym/blob/v0.7.0/nemo_gym/failure_kinds.py) | Shared low-cardinality failure labels; failure classification does not itself determine retry/masking. | Require a nonblank label when unscoreable; do not implement the full shared registry yet. |
| [Inspect AI scoring policy](https://inspect.aisi.org.uk/scoring-policy.html) | Distinguishes scored incorrect, unscored (NaN), and scorer exceptions. Partial scorer outcomes can survive other scorer errors. | Use `None` rather than NaN as a transparent representation of missing **aggregate** reward; optionally preserve validated partial component scores. |
| [τ²-Bench evaluation](https://github.com/sierra-research/tau2-bench/blob/main/docs/evaluation.md) | Reward components are selected using a task's `reward_basis`, and for those tasks the final reward is a product. The reference action trajectory is not generally the required action sequence. | Keep `components` and `reward` separate; the environment-specific `PrivateSpec.scoring_rule` chooses the aggregation rule later. |

**Source-review boundary:** We inspected these interfaces and their published contract descriptions. Nano-Gym does not reproduce full scorer pipelines or training framework integrations.

## 3. P0-C schema (unchanged from P0 starter)

```python
@dataclass(frozen=True)
class VerificationResult:
    reward: float | None
    measurement_valid: bool
    mask_sample: bool
    components: dict[str, float] = field(default_factory=dict)
    failure_kind: str | None = None
    failure_reason: str | None = None
```

### Contract matrix

| Condition | `reward` | `measurement_valid` | `mask_sample` | `failure_kind` |
|---|---|---|---|---|
| Correct and reliably checked | 1.0 | True | False | Optional |
| Incorrect and reliably checked | 0.0 | True | False | Optional |
| Partial credit / reliably checked | 0.25 | True | False | Optional |
| Verifier unable to judge | None | False | True | **Required** |
| Masked result with numeric reward | forbidden | False | True | — |
| Unmasked result with missing reward | forbidden | True | False | — |

### Numeric and type validation

- Exact booleans for `measurement_valid` and `mask_sample` (`1` and `0` do not silently substitute for `True` / `False`).
- `reward` and each **reported** component score accept built-in `int` or `float` in `[0.0, 1.0]`; they reject bool, NaN, infinity, out-of-range values, and nonnumeric strings. Accepted scores normalize to `float`.
- In v0.1 component *scores* are normalized to `[0,1]`; later numeric diagnostics with other ranges must use a different field/schema rather than silently violate this definition.
- Component keys must be nonblank strings. The input dictionary is copied on construction to reduce external aliasing.
- `failure_kind` and `failure_reason` are optional for **valid** results; if supplied, they must be nonblank strings. `failure_kind` is **required** for invalid measurement. A diagnostic failure does not automatically imply masking.
- `components` may contain validated **partial diagnostic measurements** even when `reward=None`. These do not make the aggregate result eligible for scoring.

### What this intentionally does not do

- Derive `reward` from component values. Different tasksets and `scoring_rule` values can combine components differently.
- Treat `failure_kind` as a retry policy or mask policy.
- Decide whether an Agent error or a Verifier error occurred: this is decided by the future Verifier and execution layer using observed facts, not by guessing from a string.
- Implement aggregate metrics, `Score.unscored()`, reward shaping, tokens/logprobs, RL targets, or any HTTP endpoint.
- Promise deep immutability: `@dataclass(frozen=True)` freezes field **rebinding** only; nested `components` is still mutable after construction. The constructor snapshots the caller's input, but a caller should treat `result.components` as read-only. A future schema hardening task can use an immutable representation and explicit JSON serializers if needed.

## 4. Four examples

```python
# The task is correct; judge was available.
VerificationResult(reward=1.0, measurement_valid=True, mask_sample=False,
                   components={'state': 1.0})

# Agent failed with an invalid tool call, but authoritative state was verified.
VerificationResult(reward=0.0, measurement_valid=True, mask_sample=False,
                   components={'state': 0.0}, failure_kind='agent_tool_argument_error')

# The task is genuinely uncertain because state verification is impossible.
VerificationResult(reward=None, measurement_valid=False, mask_sample=True,
                   failure_kind='verifier_unavailable',
                   failure_reason='Authoritative world state missing')

# We can retain a valid partial diagnostic, but not claim an aggregate reward.
VerificationResult(reward=None, measurement_valid=False, mask_sample=True,
                   components={'communication': 1.0},
                   failure_kind='verifier_unavailable')
```

## 5. Why two booleans?

`measurement_valid` answers whether a trustworthy measurement exists; `mask_sample` answers whether downstream aggregate metrics must exclude the episode. In our teaching contract they are complements, so `measurement_valid == (not mask_sample)` must hold. It is intentionally redundant to provide a familiar bridge to NeMo Gym's `mask_sample` and to test for inconsistency. A later version might derive one property from the other to remove redundancy; P0-C does **not** change the starter's schema.

The scoreable-failure vs unscoreable-failure distinction is independent of Episode `execution.status` and evidence health. These are different axes; P0-D will assemble them.

## 6. Verification steps

```bash
python -m pytest -q tests/test_p0c_verification.py
python -m pytest -q tests/test_p0_contracts.py -k 'not record'
python examples/p0c_demo.py
python -m pytest -q
```

The final full-suite command has **one intentional failure** until P0-D implements the XOR invariant in `EpisodeRecord.__post_init__()`. Do not alter that test to make it green.

The demo includes 1 valid success, 1 valid zero, 1 masked sample; the mean over the two unmasked samples is `0.50`. This is a pedagogical denominator example, not a production metrics function.

## 7. Thought exercise

Suppose `reward=None, measurement_valid=False, mask_sample=True`, but `components={'communication': 1.0}`. Can the sample contribute `1.0` to the overall success rate? **No.** The partial component is diagnostic; there is no valid aggregate reward. This principle should be tested again when P1 introduces an actual Verifier and when P5 adds aggregation.

## 8. GitHub publication

The user chose `https://github.com/GXL911/Nano-Gym.git` as the future remote. **Do not initialize/push it during P0-C.** Finish and review P0-D, check `.gitignore`, then commit the existing project files (not only README) and push them as the initial project snapshot. No AI/tool attribution metadata is added by default; comply with any applicable disclosure or contribution requirements.

# P0-D: Episode outcome envelope

This module intentionally does not run an Agent. It validates the shape and meaning of a saved episode outcome.

## Core invariant

`(verification is None) != (failure is None)` must be true: exactly one outcome channel.

A `VerificationResult(reward=None, measurement_valid=False, mask_sample=True, ...)` is still a verifier result, not necessarily an Episode failure. A valid score of `0.0` is not equivalent to failure to measure.

## Separate concerns

- `ExecutionSummary` contains observed run status and non-negative model/tool call counts; completed execution does not prove a correct task or complete telemetry.
- `EpisodeFailure` describes a handled failure, with stage, kind, reason, and terminality. Stages use `admission`, `seed`, `agent`, `verification`, `cleanup`.
- `cleanup_failures` is supplementary: failures during close must not erase a score or an earlier causal failure. Entries must be cleanup-stage failures.
- `trajectory=None` and `evidence_health=None` are expected for P0. A missing trajectory must not be replaced by fabricated empty evidence. Evidence attachments must be explicitly supplied and JSON-serializable. Health verdicts in v0.1 are `healthy`, `unhealthy`, `unobserved`.
- A caller-supplied trajectory/evidence dict is deep-copied during record creation, so later changes to the original dictionary do not alter the recorded snapshot. This does not promise full deep immutability because the public dictionary can still be mutated after construction.

## Limits and non-goals

- P0 does **not** validate that an explicitly supplied trajectory accurately represents the runtime. This belongs to P2's evidence projector/health checker.
- P0 does not implement crash-safe persistence, replay, automatic retries, or exactly-once effects.
- This is an educational contract. It is not wire-compatible with the NeMo Gym `BaseEpisodeResponse`.

## Reference implementations

- NVIDIA-NeMo/Gym v0.7.0: `nemo_gym/episode_types.py`, `nemo_gym/rollout_outcomes.py`, `nemo_gym/rollout_observability.py`.
- Inspect AI: `src/inspect_ai/log/_log.py`.

## Tests

`python -m pytest -q` -> 173 passed in the original P0-D validation environment.

# Nano-Gym — Educational Agent Evaluation Runtime

Teaching implementation, modeled after the **core contracts** (not full API compatibility) of NVIDIA NeMo Gym v0.7.0. The design baseline is [`docs/ARCHITECTURE_CONTRACT_v0.1.md`](docs/ARCHITECTURE_CONTRACT_v0.1.md).

## Current stage: P0 complete (P0-A through P0-D)

| Stage | Status | Scope |
|---|---|---|
| P0-A | Complete | `EpisodeKey` identity checks |
| P0-B | Complete | `ToolCall`, `ModelDecision`, ordered multi-tool requests |
| P0-C | **Complete** | `VerificationResult`: scored/unscored, mask validity, reward/components constraints |
| P0-D | **Complete** | `EpisodeRecord`, outcome XOR, execution/failure validation, explicit evidence |
| P1 | Not started | Episode runner, harness, environment, verifier |

## Install and run (Python 3.11+)

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'

# Complete P0 test suite
python -m pytest -q

# Show scored failure vs unscoreable sample
python examples/p0c_demo.py

# Expected: all tests pass (173 tests at initial P0-D delivery)
```

P0-D enforces exactly one of VerificationResult or EpisodeFailure, preserves cleanup failures as secondary information, and does not fabricate trajectory/evidence health.

## Key P0-C decision

A failed **agent** can receive a valid `reward=0.0`; an unavailable **measurement** must be represented by `reward=None`, `measurement_valid=False`, `mask_sample=True` with a `failure_kind`. A diagnostic `failure_kind` does not automatically mean a result should be masked. Task-specific component aggregation is not part of P0-C.

For original sources and rationale, read [`docs/P0C_DESIGN_NOTE.md`](docs/P0C_DESIGN_NOTE.md).

## Planned repository

GitHub repository: `https://github.com/GXL911/Nano-Gym.git`. P0 is complete. P1 (the runner and environment execution) has not started yet.

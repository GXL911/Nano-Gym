# Nano-Gym — Educational Agent Evaluation Runtime

Teaching implementation, modeled after the **core contracts** (not full API compatibility) of NVIDIA NeMo Gym v0.7.0. The design baseline is [`docs/ARCHITECTURE_CONTRACT_v0.1.md`](docs/ARCHITECTURE_CONTRACT_v0.1.md).

## Current stage: P4 second environment implemented

P1–P3 are merged into main at `5d0c631`; see the [integration record](docs/MERGE_RECORD_P1_P3.md). P4 is the current implementation branch, with core Runtime files unchanged from that baseline.

| Stage | Status | Scope |
|---|---|---|
| P0-A | Complete | `EpisodeKey` identity checks |
| P0-B | Complete | `ToolCall`, `ModelDecision`, ordered multi-tool requests |
| P0-C | **Complete** | `VerificationResult`: scored/unscored, mask validity, reward/components constraints |
| P0-D | **Complete** | `EpisodeRecord`, outcome XOR, execution/failure validation, explicit evidence |
| P1 | Implemented | Scripted sessions, ordered tools, order state, independent verifier, lifecycle and boundary tests |
| P2 | Implemented | In-memory EventJournal, ID-based projection, independent source/view integrity checks |
| P3 | Implemented | Fault matrix, cleanup protection, optional cooperative call deadlines, cancellation boundaries |
| P4 | Implemented | Fixed weather lookup, authoritative action receipts and cross-environment reuse |
| P5 | Planned | JSONL/CLI, schema round-trip and final source-comparison delivery |

## Install and run (Python 3.11+)

```powershell
python -m venv .venv
# PowerShell (no activation required)
.\.venv\Scripts\python.exe -m pip install -e '.[dev]'
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m examples.p1_order_demo
.\.venv\Scripts\python.exe -m examples.p2_evidence_demo
.\.venv\Scripts\python.exe -m examples.p3_fault_matrix
.\.venv\Scripts\python.exe -m examples.p4_environment_demo
```

On Linux/macOS:

```bash
source .venv/bin/activate
python -m pip install -e '.[dev]'

# Complete P0 + P1 test suite
python -m pytest -q

# Show scored failure vs unscoreable sample
python examples/p0c_demo.py

python -m examples.p1_order_demo
python -m examples.p2_evidence_demo
python -m examples.p3_fault_matrix
python -m examples.p4_environment_demo
```

The P1 demo prints diagnostic JSON for real shipment (valid 1.0), a false claim (valid 0.0), a partial tool batch (incomplete, valid 0.0), and a completed shipment before model-budget termination (incomplete, valid 1.0). It is not the future P5 JSONL format.

```python
from nano_gym.engine import EpisodeRunner
from nano_gym.environments.order_fulfillment import OrderEnvironment, OrderVerifier, order_task
from nano_gym.model import ScriptedModel
from nano_gym.contracts import ModelDecision

# Inside an async function: final text alone cannot change the World.
record = await EpisodeRunner(OrderEnvironment(), OrderVerifier()).run(
    order_task(), ScriptedModel([ModelDecision("m1", final_text="Shipped!")]),
)
assert record.verification.reward == 0.0
```

`model_calls` counts attempted generation calls. `tool_calls` counts requests entering the executor, including rejected arguments, not successful tool executions. `run_detailed()` additionally returns the closed state, debug History and a detached Journal snapshot. P2 populates `EpisodeRecord.trajectory` and `evidence_health` from real runtime events; the P1 checkpoint left them as `None`. Direct P0 records still do not infer evidence automatically.

The P2 demo runs invalid JSON with an independent Environment dispatch count of zero, then removes tool records from a copied trajectory. The intact view is healthy; the damaged view is unhealthy. It also shows a successful state score retained alongside unhealthy projection evidence. These four enabled checks cover recorded facts and projection integrity, not NeMo Gym's full policy-model/token health catalog.

Start learning with [order state and tool order](docs/P1_WALKTHROUGH.md). See [concrete P1–P5 task cards and source mapping](docs/PHASE_TASKS.md), [implementation decisions](docs/DECISIONS.md), and [validation evidence](docs/P1_VALIDATION.md).

For P2, read the [fixed-version source audit](docs/SOURCE_AUDIT_P1_P2.md) and [adversarial validation record](docs/P2_VALIDATION.md).

Follow the [parser-failure evidence chain](docs/P2_CHAIN_WALKTHROUGH.md), then [P3 reliability rules](docs/P3_RELIABILITY.md) and [validation evidence](docs/P3_VALIDATION.md). The fault-matrix demo emits 21 scenarios with normal/failing Close, 42 diagnostic summaries in total.

Optional `model_timeout_s`, `tool_timeout_s`, `verification_timeout_s` and `close_timeout_s` default to `None`. They apply to cooperative async calls (generate, execute, verify, close), not a hard episode/process deadline. A timeout does not roll back side effects or cause a retry. External cancellation propagates after a Close attempt; critical Journal write failure is exposed rather than returned as fabricated complete evidence.

P4 runs `WeatherEnvironment`/`WeatherVerifier` through that same Runtime. Paris=rainy and Tokyo=sunny are fixed local data. A correct target lookup creates an authoritative receipt; requesting a tool, querying the wrong city, or guessing the right weather does not satisfy the task. Existing tool-result fields carry receipt IDs into the Journal/trajectory. Read [action scoring and learning guide](docs/P4_ACTION_SCORING.md) and [validation evidence](docs/P4_VALIDATION.md).

P0-D enforces exactly one of VerificationResult or EpisodeFailure, preserves cleanup failures as secondary information, and does not fabricate trajectory/evidence health.

## Key P0-C decision

A failed **agent** can receive a valid `reward=0.0`; an unavailable **measurement** must be represented by `reward=None`, `measurement_valid=False`, `mask_sample=True` with a `failure_kind`. A diagnostic `failure_kind` does not automatically mean a result should be masked. Task-specific component aggregation is not part of P0-C.

For original sources and rationale, read [`docs/P0C_DESIGN_NOTE.md`](docs/P0C_DESIGN_NOTE.md).

## Repository

GitHub repository: `https://github.com/GXL911/Nano-Gym.git`. P1–P4 cover two environments, evidence integrity and scoped reliability. G01/G12 have cross-environment checks; full v0.1 acceptance remains pending. The public `gym.run(...)` facade and CLI remain P5 work; the current entry point is `EpisodeRunner.run(task, model)`. The in-memory Journal is not crash-safe storage.

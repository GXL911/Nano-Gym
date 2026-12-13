# Nano-Gym — Educational Agent Evaluation Runtime

Teaching implementation, modeled after the **core contracts** (not full API compatibility) of NVIDIA NeMo Gym v0.7.0. The design baseline is [`docs/ARCHITECTURE_CONTRACT_v0.1.md`](docs/ARCHITECTURE_CONTRACT_v0.1.md).

The [v0.1 delivery record](docs/V0_1_DELIVERY.md) is the current integration entry point. The Chinese [P0–P5 learning path and completion review](docs/LEARNING_PATH.md) separates engineering completion from individual understanding. Historical stage reports retain their original commit/test results. The [upstream experiment protocol](docs/NEMO_E83_INTEGRATION_PROTOCOL.md) fixes the separate NeMo verification scope.

Development stays on Windows. [CI validation](docs/CI_VALIDATION.md) separates the portable teaching tests from the fixed NeMo experiment on an Ubuntu Actions runner. Both workflows upload evidence, including partial logs on failure; the downloaded R1 bundle can be validated on Windows without installing NeMo.

[R1 Actions results](docs/R1_ACTIONS_RESULTS.md): all six fixed cases executed with real components and downloadable sources/raw evidence. The observed tool-record preservation differs by route; original Health findings and the limited experiment scope are retained.

## Teaching v0.1: P0–P5 integrated

P4 and P5 merged into main through PRs #4/#5; the combined implementation commit is `0123620`. Tag `v0.1.0` freezes the 425-test teaching checkpoint, including the two final offline-audit fixes. The integrated main at `c9ab11f` passes 427 tests: those 425 plus two R1 HTTP-recorder tests. Both environments support ordinary wheel installation, run, JSONL round-trip and offline audit. See [CHANGELOG](CHANGELOG.md) and [delivery evidence](docs/V0_1_DELIVERY.md).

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
| P5 | Implemented | Strict JSONL, nested type round-trip, verification-time snapshots, CLI and offline audit |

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
.\.venv\Scripts\python.exe -m examples.p5_persistence_demo
```

On Linux/macOS:

```bash
source .venv/bin/activate
python -m pip install -e '.[dev]'

# Complete P0–P5 regression and R1 recorder tests
python -m pytest -q

# Show scored failure vs unscoreable sample
python -m examples.p0c_demo

python -m examples.p1_order_demo
python -m examples.p2_evidence_demo
python -m examples.p3_fault_matrix
python -m examples.p4_environment_demo
python -m examples.p5_persistence_demo
```

The P1 demo prints diagnostic JSON for real shipment (valid 1.0), a false claim (valid 0.0), a partial tool batch (incomplete, valid 0.0), and a completed shipment before model-budget termination (incomplete, valid 1.0). Earlier demos remain diagnostic. Formal persistence writes `nano-gym.episode/2` and reads both versions 1 and 2.

## Save and audit from any directory

After installation, use `nano-gym` (or `python -m nano_gym`):

```powershell
nano-gym run --environment order --scenario success --run-id example-001 --output episodes.jsonl
nano-gym run --environment weather --scenario repair-json --run-id example-001 --output episodes.jsonl
nano-gym inspect episodes.jsonl
nano-gym audit episodes.jsonl
```

The four finite scripts are `success`, `claim-only`, `invalid-json`, `repair-json`. Each run appends one `nano-gym.episode/2` envelope with Task, script, source identity, original Record/Journal and verification-time authority. Offline score checks use a recorded built-in verifier identity. Earlier files and scores from custom verifiers remain readable. Duplicate full Episode identities are rejected; use a new run/rollout identity for a new sample. Malformed rows and unknown versions are errors, never skipped.

`inspect` displays saved outcomes. `audit` independently checks saved sources/views and regrades supported valid measurements without executing tools. It preserves masked rewards and returns 0 for all passed, 1 for failed/unobserved checks, 2 for input errors. A passed audit describes internal consistency, not external authenticity. This single-writer end-of-Episode file is not crash-safe storage. See [protocol and learning guide](docs/P5_PERSISTENCE_AND_AUDIT.md), [validation](docs/P5_VALIDATION.md) and [fixed-source comparison](docs/SOURCE_COMPARISON.md).

`python tools/installed_smoke.py` builds a normal wheel, installs it into a fresh temporary venv and runs both CLIs outside the checkout. No runtime dependencies or online model are required.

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

Start with the [P0–P5 learning path](docs/LEARNING_PATH.md), [P0 foundations in Chinese](docs/P0_FOUNDATIONS.md), then [order state and tool order](docs/P1_WALKTHROUGH.md). The [annotated saved Episode](docs/EPISODE_WALKTHROUGH.md) connects the phases through an actual invalid-JSON-then-repair run. See [concrete P1–P5 task cards and source mapping](docs/PHASE_TASKS.md), [implementation decisions](docs/DECISIONS.md), and [validation evidence](docs/P1_VALIDATION.md).

For P2, read the [fixed-version source audit](docs/SOURCE_AUDIT_P1_P2.md) and [adversarial validation record](docs/P2_VALIDATION.md).

Follow the [parser-failure evidence chain](docs/P2_CHAIN_WALKTHROUGH.md), then [P3 reliability rules](docs/P3_RELIABILITY.md) and [validation evidence](docs/P3_VALIDATION.md). The fault-matrix demo emits 21 scenarios with normal/failing Close, 42 diagnostic summaries in total.

Optional `model_timeout_s`, `tool_timeout_s`, `verification_timeout_s` and `close_timeout_s` default to `None`. They apply to cooperative async calls (generate, execute, verify, close), not a hard episode/process deadline. A timeout does not roll back side effects or cause a retry. External cancellation propagates after a Close attempt; critical Journal write failure is exposed rather than returned as fabricated complete evidence.

P4 runs `WeatherEnvironment`/`WeatherVerifier` through that same Runtime. Paris=rainy and Tokyo=sunny are fixed local data. A correct target lookup creates an authoritative receipt; requesting a tool, querying the wrong city, or guessing the right weather does not satisfy the task. Existing tool-result fields carry receipt IDs into the Journal/trajectory. Read [action scoring and learning guide](docs/P4_ACTION_SCORING.md) and [validation evidence](docs/P4_VALIDATION.md).

P0-D enforces exactly one of VerificationResult or EpisodeFailure, preserves cleanup failures as secondary information, and does not fabricate trajectory/evidence health.

## Key P0-C decision

A failed **agent** can receive a valid `reward=0.0`; an unavailable **measurement** must be represented by `reward=None`, `measurement_valid=False`, `mask_sample=True` with a `failure_kind`. A diagnostic `failure_kind` does not automatically mean a result should be masked. Task-specific component aggregation is not part of P0-C.

For original sources and rationale, read [`docs/P0C_DESIGN_NOTE.md`](docs/P0C_DESIGN_NOTE.md).

## Repository

GitHub repository: `https://github.com/GXL911/Nano-Gym.git`. The public async API is `nano_gym.run(task, agent, environment, verifier)`; `nano_gym.capture(task, script_spec, environment, verifier)` returns the saveable envelope. Verifier injection remains explicit. `EpisodeRunner.run(task, model)` is still supported. Local G01–G14 checks are mapped in P5_VALIDATION; PR merge/release and full upstream framework reproduction are separate from this teaching implementation.

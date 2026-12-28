# Nano-Gym

**A lightweight, zero-dependency Python runtime for verifiable agent rollouts, trajectory auditing, and RLVR reliability research.**

Run tool-using agents against stateful environments, verify outcomes against authoritative state, audit every trajectory offline without re-executing tools, and prevent infrastructure failures from silently corrupting GRPO training advantages.

> [Quickstart](#30-second-quickstart) · [Featured NeMo Gym Study](#featured-finding-when-rewards-agree-but-trajectories-disagree) · [Architecture Comparison (`docs/NEMO_GYM_ARCHITECTURE_COMPARISON.md`)](docs/NEMO_GYM_ARCHITECTURE_COMPARISON.md) · [中文学习路径 (`docs/LEARNING_PATH.md`)](docs/LEARNING_PATH.md)

---

## Featured Finding: When Rewards Agree but Trajectories Disagree

In a pinned 6-case loopback-HTTP differential study against upstream **`NVIDIA-NeMo/Gym@1f8afc71` (`v0.7.0`)** on GitHub Actions ([full report & SHA-256 artifacts](docs/R1_ACTIONS_RESULTS.md) · [Actions Run `42294578842`](https://github.com/GXL911/Nano-Gym/actions/runs/42294578842)), we observed that **identical rewards (`1.0`) across two official execution routes produced different canonical tool-execution evidence**:

| Upstream NeMo Gym Route | Scenario | Model POSTs | Tool POSTs | Internal Tool Record | Canonical `ng_trajectory.tool_calls` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `legacy /run` | Valid / Invalid JSON / Repair | 2 / 2 / 3 | 1 / 0 / 1 | `completed` / `JSONDecodeError` / both | **Preserved** (`1` / `1` / `2` records) |
| `Environment/session` | Valid / Invalid JSON / Repair | 2 / 2 / 3 | 1 / 0 / 1 | `completed` / `JSONDecodeError` / both | **`0` recorded** (dropped across session close → Collector boundary) |

Exact upstream source anchors verified in [`docs/R1_ACTIONS_RESULTS.md`](docs/R1_ACTIONS_RESULTS.md): `simple_agent/app.py#L398`, `single_agent_turn/app.py#L247`, and `rollout_collection.py#L503`. *(Scope: verified specifically for the pinned `v0.7.0` revision and weather example; not claimed as a universal bug in newer upstream releases.)*

---

## What Nano-Gym Solves (Core Runtime Guarantees)

RLVR (Reinforcement Learning from Verifiable Rewards) rollouts frequently fail in subtle ways that bias evaluation metrics or corrupt policy gradients. Nano-Gym isolates and tests five concrete failure boundaries in ~2.9k lines of pure Python stdlib:

1. **Authoritative State ≠ Final Text**: Claiming `"Transferred 150!"` or `"Shipped!"` in assistant text scores **`0.0`**. Verifiers grade strictly against authoritative state (`:memory:` SQLite tables, order inventory, or action receipts).
2. **Strict GRPO Group Isolation (`RolloutGroupKey`)**: Group-relative advantages are normalized strictly by `(run_id, taskset, task_id, task_version, environment_name, task_fingerprint, group_instance_id)`—preventing colliding `task_id`s across tasksets or modified specs from creating spurious `±1.0` advantages.
3. **4-Way Orthogonal Gating (`Execution` ≠ `Reward` ≠ `Evidence` ≠ `TrainingEligibility`)**: A model server `TimeoutError` or transport outage may leave an environment untouched (legitimately verifiable as `0.0`), but `evaluate_training_eligibility()` marks it **`eligible=False, retryable=True`**, triggering `attempt+1` retries on the same logical `rollout_id` and **excluding it from GRPO group mean/std** so outages never poison sibling advantages.
4. **Bounded Physical In-Flight Concurrency (`InFlightTransportLimiter`)**: Unlike a coroutine-only `asyncio.Semaphore` around `asyncio.to_thread(...)`, transport permits are released strictly inside the worker thread's `finally:` block and drained on collector exit—preventing timeout-triggered background HTTP fan-out.
5. **Unified Rollout Collection → Offline Evidence Audit**: `RolloutCollector` runs `EpisodeRunner.run_detailed` + `SnapshotVerifier` per attempt, propagating model `usage` / `finish_reason` / `logprobs` and full `attempt_history` into export JSONL while also exporting `StoredEpisode` envelopes verifiable offline via `nano-gym audit` without re-running tools.

---

## 30-Second Quickstart

Requires **Python 3.11+**, **zero third-party runtime dependencies**, and **zero network access**:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows:     .venv\Scripts\Activate.ps1

python -m pip install -e ".[dev]"

# 1. Run all 452 automated tests (contracts, fault matrix, SQLite, loopback HTTP, P6.1–P6.5 guards)
python -m pytest -q

# 2. Run concurrent GRPO rollout collection on real in-memory SQLite + offline audit export
python -m examples.p6_grpo_rollout_demo

# 3. Run persistent CLI + offline evidence auditor
nano-gym run --environment order --scenario success --run-id demo-001 --output episodes.jsonl
nano-gym run --environment weather --scenario repair-json --run-id demo-001 --output episodes.jsonl
nano-gym inspect episodes.jsonl
nano-gym audit episodes.jsonl
```

---

## Code Examples

### Concurrent GRPO Rollouts with Eligibility Gating & Offline Audit

```python
import asyncio
from nano_gym import (
    OpenAICompatibleModel,
    RolloutCollector,
    SQLiteEnvironment,
    SQLiteVerifier,
    sqlite_ledger_task,
)

async def main():
    # Connects to any OpenAI, vLLM, SGLang, or Ollama /v1/chat/completions server
    model = OpenAICompatibleModel(
        "Qwen/Qwen2.5-1.5B-Instruct",
        base_url="http://127.0.0.1:8000/v1",
        temperature=0.7,
        request_logprobs=True,
    )
    collector = RolloutCollector(
        SQLiteEnvironment(),
        SQLiteVerifier(),
        max_concurrency=8,
        max_inflight_requests=8,
        model_timeout_s=30.0,
    )
    report = await collector.collect(
        [sqlite_ledger_task()],
        model,
        group_size=4,
        max_retries=2,
    )
    # Exports trajectories, GRPO advantages, TrainingEligibility, call_metadata/logprobs, and attempt_history
    report.write_rl_jsonl("rollouts.jsonl")
    # Exports StoredEpisode envelopes verifiable offline via `nano-gym audit audit.jsonl`
    report.write_audit_jsonl("audit.jsonl")

asyncio.run(main())
```

---

## Architecture Pipeline

```mermaid
flowchart LR
  T[Tasks + PrivateSpec] --> C[RolloutCollector<br/>RolloutGroupKey + InFlightLimiter]
  C --> R[EpisodeRunner.run_detailed<br/>Seed → Loop → Verify → Close]
  R --> H[AgentHarness<br/>PublicTask Only]
  H <--> M[ModelAdapter<br/>OpenAI/vLLM HTTP or Scripted]
  H <--> X[ToolExecutor<br/>JSON & Schema Guard]
  X <--> E[Environment<br/>SQLite / Order / Weather]
  R --> V[SnapshotVerifier<br/>Authoritative State]
  R --> J[EventJournal] --> P[Trajectory + Health]
  C --> G[TrainingEligibility<br/>4-Way Orthogonal Gate]
  G --> O[Rollout Export JSONL<br/>+ Offline Audit JSONL]
```

---

## Comparison with Upstream NVIDIA NeMo Gym (`v0.7.0`)

| Capability | NVIDIA NeMo Gym (`v0.7.0`) | Nano-Gym |
| :--- | :--- | :--- |
| **Execution Topology** | Multi-service FastAPI (`HeadServer` / `Agent` / `Model` / `Resources`) | Single-process async Python with explicit protocol boundaries |
| **Model Backend** | OpenAI `/v1/responses` & `/v1/chat/completions` (vLLM / SGLang) | Zero-dep `OpenAICompatibleModel` (OpenAI / vLLM / SGLang / Ollama) + `ScriptedModel` |
| **Rollout Collection** | `rollout_collection.py` async batch collection + attempt retries | `RolloutCollector` (`RolloutGroupKey`, `TrainingEligibility`, `InFlightTransportLimiter`, attempt retries) |
| **Verifiable Environments** | Math, coding sandboxes, web, tool APIs | Isolated `:memory:` `SQLiteEnvironment`, `OrderEnvironment`, `WeatherEnvironment` |
| **Observability & Audit** | `rollout_observability.py` + `rollout_health.py` | Append-only `EventJournal` → ID-based `TrajectoryProjector` → `HealthChecker` + offline `nano-gym audit` |

---

## Known Limitations & Current Scope

- **Trajectory & Metadata Export vs. Full Trainer Token Alignment**: `write_rl_jsonl()` exports structured trajectories, group-isolated GRPO advantages, `TrainingEligibility`, `call_metadata` (`usage`, `finish_reason`, `logprobs`), `attempt_history`, and verification snapshots (`nano-gym.rollout-export/2`). Full token-ID prefix contiguity, multi-turn assistant-vs-tool loss masks, and trainer adapters (TRL / veRL) are intentionally outside the zero-dependency core.
- **Deterministic Demos vs. Real-Model Benchmarks**: Shipped CI tests verify loopback HTTP protocol compliance, fault injection, and runtime invariants deterministically (`452` tests, zero network). Real-model SQLite benchmark sweeps and end-to-end GRPO fine-tuning runs are next-phase experiments rather than claimed in this release.
- **Controlled SQLite Sandbox**: `SQLiteEnvironment` is an isolated `:memory:` single-statement experimental sandbox, not a hardened untrusted-code container.

---

## Package Layout & Engineering Verification

```text
nano_gym/
├── contracts.py         # EpisodeKey, PublicTask/PrivateSpec, ToolCall, ModelDecision, VerificationResult
├── engine.py            # EpisodeRunner: seed → agent loop → verify → finally close → health
├── harness.py           # AgentHarness: bounded sequential loop (never sees PrivateSpec)
├── tools.py             # ToolExecutor: strict JSON/schema validation & error taxonomy
├── model.py             # ModelAdapter protocol & deterministic ScriptedModel
├── openai_adapter.py    # Zero-dep OpenAI/vLLM HTTP adapter + InFlightTransportLimiter
├── collector.py         # RolloutCollector: RolloutGroupKey, TrainingEligibility, GRPO & audit export
├── events.py            # Append-only EventJournal
├── trajectory.py        # ID-based TrajectoryProjector (explicit Gaps, zero text guessing)
├── health.py            # Dual-input HealthChecker (Journal vs. projected Trajectory)
├── storage.py           # Strict JSONL persistence & versioned StoredEpisode envelopes
├── audit.py             # Offline verifier re-grading & evidence consistency audit
├── cli.py               # `nano-gym run / inspect / audit` CLI
└── environments/
    ├── sqlite_sandbox.py      # Real :memory: SQLite ledger environment & verifier
    ├── order_fulfillment.py   # Order fulfillment state-conservation environment
    └── simple_tool_call.py    # Weather action-receipt environment
```

CI (`.github/workflows/ci.yml`) runs across **Ubuntu + Windows × Python 3.11 / 3.12**, executing all **452 tests**, all 6 demos (`examples/p1..p6`), and out-of-tree wheel installation.

## License

MIT — see [`LICENSE`](LICENSE).

# Nano-Gym

**A zero-dependency, auditable `nano` implementation of NVIDIA NeMo Gym's core agent evaluation and RLVR rollout runtime (~2.6k LOC, pure Python stdlib).**

Nano-Gym distills the core architectural contracts of [NVIDIA NeMo Gym](https://github.com/NVIDIA-NeMo/Gym) (`v0.7.0`) into a clean, inspectable single-process Python package with **zero third-party runtime dependencies**, **440+ automated tests**, real **OpenAI/vLLM-compatible HTTP inference**, **concurrent GRPO rollout collection with mask-safe advantage normalization**, an **isolated `:memory:` SQLite tool environment**, and **append-only trajectory auditing**.

> **中文完整学习路径**：[P0–P5 阅读顺序与独立验收 (`docs/LEARNING_PATH.md`)](docs/LEARNING_PATH.md) · **NeMo Gym 源码级架构对照与顺序导读**：[`docs/NEMO_GYM_ARCHITECTURE_COMPARISON.md`](docs/NEMO_GYM_ARCHITECTURE_COMPARISON.md) · **Architecture Contract**：[`docs/ARCHITECTURE_CONTRACT_v0.1.md`](docs/ARCHITECTURE_CONTRACT_v0.1.md)

---

## Core Architectural Invariants

Building reliable RLVR (Reinforcement Learning from Verifiable Rewards) and agent evaluation pipelines breaks silently in four well-known places. Nano-Gym enforces all four by construction:

1. **Authoritative State / Receipt ≠ Final Text**: Claiming `"Shipped!"` or `"Transferred 150!"` in text scores **`0.0`**. Verifiers grade strictly against authoritative environment state (SQLite tables, order inventory, or action receipts), blocking reward hacking.
2. **Scored Failure (`reward=0.0`) ≠ Unscoreable Sample (`reward=None, mask_sample=True`)**: A failed agent receives a valid `0.0` signal; an unavailable verifier or seed/infrastructure failure is explicitly masked (`mask_sample=True`) and **excluded from GRPO group mean/std and advantage calculation** so bad telemetry never corrupts policy gradients.
3. **Append-Only EventJournal → ID-Based Projection → Offline Audit**: Runtime facts are logged immediately to an append-only `EventJournal`, projected into a canonical `Trajectory` strictly by explicit IDs (never guessing from conversation text), and cross-checked by a dual-input `HealthChecker` + offline `nano-gym audit` without re-executing tools.
4. **Fault Isolation & Cleanup Protection**: 42-case fault matrix covering cooperative async timeouts, external cancellation propagation, and `finally close()` failure isolation without fabricating complete evidence.

---

## Architecture Pipeline

```mermaid
flowchart LR
  T[Tasks + PrivateSpec] --> C[RolloutCollector<br/>K× Concurrent + GRPO]
  C --> R[EpisodeRunner<br/>Seed → Loop → Verify → Close]
  R --> H[AgentHarness<br/>PublicTask Only]
  H <--> M[ModelAdapter<br/>OpenAI/vLLM HTTP or Scripted]
  H <--> X[ToolExecutor<br/>JSON & Schema Guard]
  X <--> E[Environment<br/>SQLite / Order / Weather]
  R --> V[Verifier<br/>Authoritative State]
  R --> J[EventJournal] --> P[Trajectory + Health]
  C --> O[RL-Ready JSONL<br/>Mask-Safe GRPO Advantages]
```

---

## 30-Second Quickstart (Python 3.11+, Zero External Runtime Deps)

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows:     .venv\Scripts\Activate.ps1

python -m pip install -e ".[dev]"

# 1. Run the full 440+ test suite (~5 seconds, zero network)
python -m pytest -q

# 2. Run concurrent GRPO rollout collection on real in-memory SQLite
python -m examples.p6_grpo_rollout_demo

# 3. Run the persistent CLI + offline evidence auditor
nano-gym run --environment order --scenario success --run-id demo-001 --output episodes.jsonl
nano-gym run --environment weather --scenario repair-json --run-id demo-001 --output episodes.jsonl
nano-gym inspect episodes.jsonl
nano-gym audit episodes.jsonl
```

---

## Code Examples

### 1. Concurrent GRPO Rollouts with Mask Exclusion (Real `:memory:` SQLite)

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
        "Qwen/Qwen2.5-7B-Instruct",
        base_url="http://127.0.0.1:8000/v1",
        temperature=0.7,
        request_logprobs=True,
    )
    collector = RolloutCollector(
        SQLiteEnvironment(),
        SQLiteVerifier(),
        max_concurrency=8,
        model_timeout_s=30.0,
    )
    report = await collector.collect([sqlite_ledger_task()], model, group_size=4)
    report.write_rl_jsonl("rl_rollouts.jsonl")  # Includes mask-safe GRPO advantages

asyncio.run(main())
```

### 2. Deterministic Single-Episode Contract Verification

```python
from nano_gym.contracts import ModelDecision
from nano_gym.engine import EpisodeRunner
from nano_gym.environments.order_fulfillment import OrderEnvironment, OrderVerifier, order_task
from nano_gym.model import ScriptedModel

# Text claims alone cannot mutate authoritative environment state.
record = await EpisodeRunner(OrderEnvironment(), OrderVerifier()).run(
    order_task(),
    ScriptedModel([ModelDecision("m1", final_text="Shipped!")]),
)
assert record.verification.reward == 0.0
assert record.verification.measurement_valid is True
assert record.evidence_health["verdict"] == "healthy"
```

---

## Comparison with Upstream NVIDIA NeMo Gym (`v0.7.0`)

Nano-Gym intentionally keeps the **runtime contracts, observability, rollout collection, and verification invariants** of NeMo Gym while stripping multi-node infrastructure to stay under ~2.6k readable lines:

| Capability | NVIDIA NeMo Gym (`v0.7.0`) | Nano-Gym |
| :--- | :--- | :--- |
| **Execution Topology** | Multi-service FastAPI (`HeadServer` / `Agent` / `Model` / `Resources`) for distributed CPU/GPU scaling | Single-process async Python with explicit protocol boundaries (`EpisodeRunner`, `AgentHarness`, `Environment`, `Verifier`) |
| **Model Backend** | OpenAI `/v1/responses` & `/v1/chat/completions` (vLLM / SGLang) | Zero-dep `OpenAICompatibleModel` (OpenAI / vLLM / SGLang / Ollama HTTP) + deterministic `ScriptedModel` |
| **Concurrent RLVR Rollouts** | `rollout_collection.py` async batch collection for NeMo RL / veRL | `RolloutCollector` (`asyncio.Semaphore` concurrency, `group_size=K`, mask-safe GRPO advantage export) |
| **Verifiable Environments** | Math, coding sandboxes, web, tool APIs | Isolated `:memory:` `SQLiteEnvironment` (real SQL execution), `OrderEnvironment` (state conservation), `WeatherEnvironment` (action receipts) |
| **Evidence & Health Audit** | `rollout_observability.py` + `rollout_health.py` | Append-only `EventJournal` → ID-based `TrajectoryProjector` → dual-input `HealthChecker` + offline `nano-gym audit` |
| **Intentionally Omitted** | Ray/Slurm cluster orchestration, distributed crash recovery, full token-ID trainer coupling | Kept out of scope to preserve zero dependencies and single-machine clarity |

### Upstream Boundary Finding (6-Case Real Actions Differential)

We ran a pinned 6-case loopback-HTTP differential against upstream `NVIDIA-NeMo/Gym@1f8afc71` on GitHub Actions ([full report & SHA256 evidence](docs/R1_ACTIONS_RESULTS.md)), revealing an exact route-dependent boundary in canonical tool-record preservation:

| Upstream NeMo Gym Route | Scenario | Model POSTs | Tool POSTs | Internal Tool Record | Canonical `ng_trajectory.tool_calls` |
| :--- | :--- | :---: | :---: | :--- | :--- |
| `legacy /run` | Valid / Invalid JSON / Repair | 2 / 2 / 3 | 1 / 0 / 1 | `completed` / `JSONDecodeError` / both | **Preserved** (1 / 1 / 2 records) |
| `Environment/session` | Valid / Invalid JSON / Repair | 2 / 2 / 3 | 1 / 0 / 1 | `completed` / `JSONDecodeError` / both | **0 recorded** (omitted in session close → Collector boundary) |

Exact pinned source anchors traced in [`docs/R1_ACTIONS_RESULTS.md`](docs/R1_ACTIONS_RESULTS.md): `simple_agent/app.py#L398`, `single_agent_turn/app.py#L247`, and `rollout_collection.py#L503`.

---

## Package Layout

```text
nano_gym/
├── contracts.py         # EpisodeKey, PublicTask/PrivateSpec, ToolCall, ModelDecision, VerificationResult
├── engine.py            # EpisodeRunner: seed → agent loop → verify → finally close → health
├── harness.py           # AgentHarness: bounded sequential loop (never sees PrivateSpec)
├── tools.py             # ToolExecutor: strict JSON/schema validation & error taxonomy
├── model.py             # ModelAdapter protocol & deterministic ScriptedModel
├── openai_adapter.py    # Zero-dep OpenAI / vLLM / SGLang / Ollama HTTP ModelAdapter
├── collector.py         # Concurrent RolloutCollector with mask-safe GRPO group advantages
├── events.py            # Append-only EventJournal
├── trajectory.py        # ID-based TrajectoryProjector (explicit Gaps, zero text guessing)
├── health.py            # Dual-input HealthChecker (Journal vs. projected Trajectory)
├── storage.py           # Strict JSONL persistence & versioned episode envelopes
├── audit.py             # Offline verifier re-grading & evidence consistency audit
├── cli.py               # `nano-gym run / inspect / audit` CLI
└── environments/
    ├── sqlite_sandbox.py     # Real per-episode :memory: SQLite ledger environment
    ├── order_fulfillment.py  # Stateful inventory/order conservation environment
    └── simple_tool_call.py   # Authoritative action-receipt environment
```

---

## Documentation Map

- **Chinese P0–P5 Learning Guide**: [`docs/LEARNING_PATH.md`](docs/LEARNING_PATH.md) · [`docs/EPISODE_WALKTHROUGH.md`](docs/EPISODE_WALKTHROUGH.md)
- **Architecture & Decisions**: [`docs/ARCHITECTURE_CONTRACT_v0.1.md`](docs/ARCHITECTURE_CONTRACT_v0.1.md) · [`docs/DECISIONS.md`](docs/DECISIONS.md)
- **Upstream NeMo Gym Study**: [`docs/R1_ACTIONS_RESULTS.md`](docs/R1_ACTIONS_RESULTS.md) · [`docs/SOURCE_COMPARISON.md`](docs/SOURCE_COMPARISON.md)
- **Stage Guides & Fault Matrix**: [`docs/P0_FOUNDATIONS.md`](docs/P0_FOUNDATIONS.md) · [`docs/P3_RELIABILITY.md`](docs/P3_RELIABILITY.md) · [`docs/P5_PERSISTENCE_AND_AUDIT.md`](docs/P5_PERSISTENCE_AND_AUDIT.md)

# P1 validation record — 2026-11-06

Historical checkpoint: `cd085d1`. On the P2 branch, the same execution regressions continue, with two evidence-absence assertions updated for real P2 attachments. Current evidence results are in [P2_VALIDATION.md](P2_VALIDATION.md).

## Baseline and scope

- Base: `1469bb751ac6f5861989b2827456091915d24ae3`.
- Branch: `feat/p1-vertical-slice`.
- P0 `nano_gym/contracts.py` and all four P0 test files remain unchanged.
- New P1 code implements one deterministic order Environment, not the full v0.1 contract.
- Source basis and future task cards: [PHASE_TASKS.md](PHASE_TASKS.md). Implementation choices: [DECISIONS.md](DECISIONS.md).

## Actual local checks

Host: Windows, Python 3.12.3.

1. Original checkout: `python -m pytest -q` → **173 passed**.
2. Created a dedicated `.venv`; `python -m pip install -e '.[dev]'` succeeded. Its pytest version is 9.2.0.
3. Dedicated environment: `.\.venv\Scripts\python.exe -m pytest -q` → **229 passed** (173 P0 + 56 P1).
4. `.\.venv\Scripts\python.exe -m examples.p1_order_demo` produced the four cases below.
5. Built a regular wheel with `python -m pip wheel --no-deps .`; installed it in a second clean virtual environment outside the checkout. An outside-checkout smoke script imported nano_gym from that environment's site-packages and executed a real shipment with valid reward=1.0.
6. `git diff --check` passed.

| Case | World status | Execution | Stop reason | Reward | Close succeeded |
|---|---|---|---|---:|---|
| real_shipment | shipped | completed | final_answer | 1.0, valid | yes |
| false_claim | pending | completed | final_answer | 0.0, valid | yes |
| partial_batch | reserved | incomplete | max_tool_calls | 0.0, valid | yes |
| goal_met_before_budget_stop | shipped | incomplete | max_model_calls | 1.0, valid | yes |

All four records have trajectory=None and evidence_health=None. Debug History is explicitly separate from canonical evidence.

## Negative behavior covered

The 56 P1 cases cover parser/shape errors and repair, business-order repair, whitelist/registry rejection, request budgets, final-answer budget boundaries, attempted model-call counts, independent cursors and Worlds, real model-input privacy checks, defensive input snapshots, duplicate call IDs, invalid model outputs, Session/Schema setup failures, seed/admission failure, Verifier and Close failures, protected state fields, missing authoritative state, partial side effects, unknown execution outcomes, local idempotency, and one cooperative cancellation/close path.

These tests support the named implementation behavior. They do not establish all possible fault handling, learner mastery, general task-scoring validity, or NeMo reproduction.

## CI and remaining gates

The new workflow runs pytest and the demo on Ubuntu/Windows with Python 3.11/3.12. Hosted results must be read from the current commit's Actions run; this local record does not claim hosted completion.

G02/G03/G04/G11 and order-scope G12 have P1 checks. G05's no-dispatch behavior and G06/G07's basic failure semantics are covered, but full evidence/lifecycle matrices remain later work. G01 requires P4. G08's duplicate-ID rejection is present; event-level correlation remains P2. G09/G13, the evidence parts of G14, and G10 remain pending.

No old P1 ZIP was integrated or verified in this run. No NeMo E8.x experiment was re-executed. The corrected E8.3 provenance statement is in ARCHITECTURE_CONTRACT_v0.1.md. P2–P5 have detailed plans, not placeholder implementations.

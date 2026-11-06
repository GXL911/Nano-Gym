# P2 evidence-integrity validation — 2026-11-06

Base: P1 checkpoint `cd085d1e4234d1bf73478f767422a92c3756602a`. Branch: `feat/p2-evidence-integrity`, stacked on the unmerged P1 branch. Original P0 contracts and tests remain unchanged.

## Actual checks

Dedicated Windows Python 3.12.3 environment, pytest 9.2.0:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m examples.p2_evidence_demo
```

Full regression: **267 passed = 173 P0 + 56 P1 + 38 P2**. Two P1 assertions about absent evidence were updated for P2's observed attachments; their World, scoring, counting, privacy and cleanup assertions remain. No P0 test was changed.

A regular wheel was built, installed without editable mode into a separate virtual environment, and exercised from outside the checkout. It imported from site-packages, preserved a valid parser-failure score and healthy complete evidence, then detected a damaged projection as unhealthy. compileall and git diff --check also passed.

The first adversarial run found three failures: fabricated model/lifecycle/conversation records were not all classified as unhealthy (3 failed, 259 passed). Added reverse provenance/type checks and kept those cases. Subsequent full regression passed. Additional source-correlation, lifecycle-receipt and JSON boolean-vs-number checks brought the suite to 267.

## Gate mapping

| Gate | Evidence |
|---|---|
| G05 | Invalid JSON preserved; independent Environment boundary count=0; one failed executor outcome; canonical error_type=JSONDecodeError; valid reward=0.0 |
| G08 | Runtime rejects repeated IDs; raw duplicate, missing, conflicting and cross-Episode evidence yields Gap/Finding without repairing source |
| G09 | Keep Journal intact, delete projected execution or remove only execution fields; checker emits projection_missing_tool_execution even when Projector gaps are empty |
| G13 | Empty source, unfinished request or missing completion receipt cannot produce healthy; known contradictions take precedence; fabricated view records rejected |

Also checked: swapped IDs at unchanged record count; error rewritten as success with event ID retained; duplicate view references; Journal payload isolation; middle-event loss and tail truncation; verifier receives pre-Verify trace; scoring survives a silent or crashing projector; masked scoring can coexist with healthy evidence; unknown schema/malformed views cannot become healthy.

## Expected runnable demonstration

| Case | Requests | Actual Environment dispatches | Executor outcomes | Reward | Complete view | Deliberately damaged view |
|---|---:|---:|---:|---:|---|---|
| Invalid JSON | 1 | 0 | 1 | valid 0.0 | healthy | unhealthy |
| reserve→ship | 2 | 2 | 2 | valid 1.0 | healthy | unhealthy |

The demo damages only a copied trajectory and audits it against the original Journal; it does not repeat a tool action or alter the score. Its JSON is diagnostic output, not P5's persistence contract.

## Scope and CI

The four enabled checks cover recorded facts and their projection, not uninstrumented external activity, cryptographic integrity, token accounting, retry lineage, cancellation recovery, or general task validity. Journal is in-memory. run_detailed exposes a detached journal snapshot; P5 will persist it. P3's systematic reliability matrix and P4's second environment remain pending.

CI runs pytest and both demos on Ubuntu/Windows with Python 3.11/3.12. Hosted status is reported separately for the current commit; this local record does not pre-claim CI completion. Fixed-version official-source and test-reading evidence is in SOURCE_AUDIT_P1_P2.md; no official NeMo test or E8.x was executed here.

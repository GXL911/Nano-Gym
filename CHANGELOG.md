# Changelog

## 0.1.0 — 2026-11-07

Teaching release integrating P0–P5. No NeMo API/JSON compatibility claim.

- P0 contracts: full Episode identity, raw tool arguments, valid zero vs masked null, outcome XOR and independent Cleanup.
- P1 deterministic sessions, sequential tools, bounded Agent Loop and authoritative order-state scoring.
- P2 source EventJournal, ID-based projection and four independent evidence-integrity checks.
- P3 optional cooperative timeouts, preserved side effects, cancellation propagation and cleanup despite audit-write failure.
- P4 fixed weather fixture with Episode-scoped successful-action receipts, using the same Runtime.
- P5 versioned JSONL, nested type reconstruction, verification-entry snapshots, public API and installed CLI/offline audit.
- Final audit controls detect foreign authority even under Mask/source mismatch and validate declared feedback against actual model input.
- 425 local tests; four CI OS/Python combinations, including fresh regular-wheel installation. Combined implementation merged through PR #5 at 0123620.

Scope: trusted single-process deterministic fixtures; no online LLM, concurrent/durable journal, security sandbox or production crash recovery. The separate frozen NeMo R1 experiment has its own report and evidence; it does not retroactively certify historical E8.3.

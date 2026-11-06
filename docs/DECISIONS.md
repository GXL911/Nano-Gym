# Implementation decisions

The P0 dataclasses remain unchanged. These decisions turn the existing Architecture Contract into P1 behavior; they do not claim full v0.1 completion.

| Decision | Behavior and reason | Evidence / source |
|---|---|---|
| ADR-009: per-Episode ownership | ScriptedModel is a template; each new_episode creates a new cursor. seed creates a new OrderWorld. | Architecture §3; test_template_reuse_has_independent_state_and_model_cursor |
| ADR-010: business idempotency | Repeated reserve after reservation/shipment and repeated ship after shipment are no-ops. ship before reserve is a recoverable business error. | Architecture §8 required an explicit choice; test_repeated_reserve_and_ship_are_business_idempotent |
| ADR-011: attempt counting | model_calls counts entered generate attempts; tool_calls counts requests entering ToolExecutor, including parse/validation failures. Neither means successful execution. | P0-B intent/execution distinction; test_invalid_json_consumes_a_tool_request_budget_slot |
| ADR-012: complete batch history | Store the whole model batch before dispatch. Append explicit not_executed observations for budget-blocked tail requests; do not count them as processed calls. Reaching tool budget still permits a final model answer. | Architecture §3; test_partial_batch_budget_preserves_both_request_and_skipped_tail |
| ADR-013: result XOR | A seeded Episode can end with execution=failed and a reliable VerificationResult. failure stays None; diagnostic details are available in EpisodeRun.harness. Verifier exceptions produce masked VerificationResult. | P0-D XOR; test_model_error_after_side_effect_preserves_count_state_and_score |
| ADR-014: state scoring | order_state_v1 checks all six business fields with matching types and stock conservation. Unknown/incomplete scoring specifications fail measurement. closed/key are lifecycle metadata. | Architecture §8; protected-state and missing-state tests |
| ADR-015: limited schema support | P1 accepts flat object schemas with string fields, required keys and no additional properties. Unsupported schema constraints fail setup. | First concrete environment needs only order_id; no claim of full JSON Schema support |
| ADR-016: inspection vs evidence | run returns EpisodeRecord; run_detailed additionally exposes closed mutable state and debug History. trajectory/evidence_health remain None. This is not EventJournal, canonical trajectory or persistence. | P0-D evidence limits; P2 owns evidence integrity |
| ADR-017: fault boundary | Expected business errors become observations; unexpected dispatch exceptions stop the loop with outcome_unknown and execution_started=None. Verifier independently checks state. Cancellation propagates after a close attempt. | Architecture §3/§5; side-effect and cancellation tests |
| ADR-018: package location | Built-in environments live under nano_gym/environments so current nano_gym* package discovery includes them. | pyproject.toml and planned installed-package smoke check |

## P2 implementation decisions

| Decision | Behavior and reason | Evidence / source |
|---|---|---|
| ADR-019: full identity and runtime attempts | episode_id encodes the whole EpisodeKey. Runtime invocation_id exists before generate; returned model_call_id remains a separate identity, including missing IDs on model failure. | events.py; identity and early-model-error tests |
| ADR-020: source-owned facts | Harness records model output and all requests; Executor records processing, dispatch and outcome; Harness records returned observations. Runner records lifecycle. source names the instrumented writer boundary. | G05 zero-dispatch witness; SOURCE_AUDIT_P1_P2.md |
| ADR-021: independent dual-view audit | Projector derives views by IDs; HealthChecker separately verifies source→view and view→source with JSON type-sensitive payload checks. It does not call projector association/filter helpers. | G09 delete, swap, rewrite and fabricate tests |
| ADR-022: prefix and final projection | Verifier receives the current Journal prefix. Final trajectory also contains verification/close/end receipts. Projector failure yields an explicitly failed view, retains scoring and raw events, and cannot be healthy. | prefix, silent-loss and projector-crash tests |
| ADR-023: scoped integrity verdict | Four enabled checks cover recorded facts, projection, correlation and lifecycle receipts. They do not implement NeMo's policy-model/token-health catalog; complete evidence for a recorded model failure can be healthy in this scope. | fixed-source audit and model-failure test |

## P3 implementation decisions

| Decision | Behavior and reason | Evidence / source |
|---|---|---|
| ADR-024: cooperative per-call deadlines | Optional generate/execute/verify/close timeouts default to None. asyncio.timeout.expired distinguishes our deadline from a callee TimeoutError. No retry/rollback or hard process deadline. | timeout classification, late-return and partial-side-effect tests; official Python asyncio docs |
| ADR-025: Close independent of audit availability | Move post-seed journal writes into cleanup protection. Attempt Close even when close_started cannot be recorded. Propagate critical audit failure after cleanup; add a note instead of replacing an active error/cancellation. | two initially failing Journal injections and primary/secondary-error tests |
| ADR-026: external cancellation stays cancellation | Attempt Close, propagate CancelledError, do not write a fabricated completion receipt. Tests capture the partial Journal and classify completeness as unobserved. | seven cancellation phase/failure combinations plus cleanup-audit-error cases |
| ADR-027: record configured limits | episode_start records call budgets and optional timeout values. They are not added to model History. | independent matrix counters and logged-limit assertions |

## P4 implementation decisions

| Decision | Behavior and reason | Evidence / source |
|---|---|---|
| ADR-028: action-based weather task | weather_execution_v1 grades a real target lookup with the fixed result; observed tool/target intent is diagnostic. Correct final text alone does not satisfy the action task. | fixed NeMo example/fixture contrast and P4 controls |
| ADR-029: receipt bridge without core changes | Environment owns frozen success receipts; returned receipt_id explicitly connects authority to existing execution/observation result fields. No ToolCall ID parameter or Runtime business branch was added. | receipt-join test; zero core diff from 5d0c631 |
| ADR-030: isolated data and action state | Each seed gets a new weather table and ledger; successful receipts must be unique, belong to the Episode and match fixed data. Invalid readable invariants score zero; unreadable authority/spec errors are masked. | foreign, duplicate, corrupt and missing-ledger controls |
| ADR-031: completed action vs result delivery | A completed lookup can retain a score after return timeout; this does not grade delivery or final answer quality. P5 must explicitly choose authority snapshots if it promises independent re-verification. | late-return timeout and projection-loss controls |

## P5 implementation decisions

| Decision | Behavior and reason | Evidence |
|---|---|---|
| ADR-032: strict standalone envelope | nano-gym.episode/1 stores task/script/source identity, Record, Journal and authority; nested constructors revalidate contracts. Unknown fields/versions, duplicate keys and non-finite JSON are errors. | typed round-trip and corrupt-row controls |
| ADR-033: verification-entry authority | SnapshotVerifier observes state and actual trace before invoking the scorer. Close mutations and late-return timeouts cannot silently replace scoring-time facts. No Runtime business branch. | Close mutation/timeout receipt tests |
| ADR-034: offline audit preserves originals | Rebuild views, recheck Health and compare outcomes; regrade supported valid measurements only with matching implementation identity. Never dispatch tools or replace Mask with a recovered score. | mismatch, Mask, missing authority and no-dispatch tests |
| ADR-035: explicit facade dependencies | public run(task, agent, environment, verifier); capture additionally needs declared finite ScriptSpec. Avoid hidden environment-name scoring dispatch in the Runner. | facade and installed CLI checks |
| ADR-036: small single-writer JSONL | Validate before append; reject duplicate full identities and damaged files. No concurrency locks, transaction or crash-safe append claim. | duplicate/bad-row/no-final-newline controls |
| ADR-037: source identity without guessing Git | Package/implementation versions and normalized shipped Python SHA256 are always stored; code_revision is optional caller-declared metadata. Different code means scoring audit unobserved. | ordinary wheel and source-mismatch checks |
| ADR-038: bounded upstream evidence | New pinned source-function probes use explicit DTO/HTTP doubles. They are distinct from the official suite, full framework integration and historical E8.3 evidence. | SOURCE_COMPARISON.md and actual probe JSON |

## Integration review decisions

- ADR-039: check available authority identity before score eligibility. Mask and source-version mismatch prevent regrading but cannot hide an observable foreign-Episode snapshot. Two controls cover both branches.
- ADR-040: bind declared script feedback to model input. Match model_output to model_call by invocation identity and verify requires_tool_results against that input History; do not execute the script again. A separate combined timeout/cleanup/persistence control checks the full chain.

## Limits retained after P5

History remains diagnostic data; verdicts come from recorded events and the derived view. Journal append/snapshot cut mutable aliases but provide no security sandbox or durable integrity guarantee. Seed owns cleanup before a failed seed return; Runner attempts to close successfully returned states. Cancellation and audit-write fault boundaries are documented in P3_RELIABILITY.md; repeated cancellation, hard deadlines, remote recovery and crash-safe storage are not promised.

The public/private separation is an API/data-flow boundary in a trusted process, not a security sandbox. State remains inspectable after close; modifying the object returned by run_detailed does not re-run verification.

The upload reports an old P1 patch but does not supply its source here. This implementation was built directly against the actual P0 commit, not claimed as a verified integration of that ZIP. E8.3 historical execution output remains unverified in the supplied material; new P1 tests establish only the named Nano-Gym behavior.

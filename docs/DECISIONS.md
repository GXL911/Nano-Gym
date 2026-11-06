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

## Limits retained for P2–P5

P1 History is mutable diagnostic data and has no integrity verdict. Duplicate IDs are rejected within an Episode, but stable event/invocation IDs and full Episode identity encoding belong to P2. Seed owns cleanup of resources allocated before a failed seed return; Runner closes successfully returned states. A single cancellation close attempt is tested; repeated cancellation, hard deadlines, remote recovery and crash-safe storage are not promised.

The public/private separation is an API/data-flow boundary in a trusted process, not a security sandbox. State remains inspectable after close; modifying the object returned by run_detailed does not re-run verification.

The upload reports an old P1 patch but does not supply its source here. This implementation was built directly against the actual P0 commit, not claimed as a verified integration of that ZIP. E8.3 historical execution output remains unverified in the supplied material; new P1 tests establish only the named Nano-Gym behavior.

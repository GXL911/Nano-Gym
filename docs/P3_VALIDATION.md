# P3 validation record — 2026-11-06

Base: P2 checkpoint `4168f914c778852a59a0e3b6db71986dbbdcc6ca`. Branch: feat/p3-reliability. P0 dataclasses and the four P0 test files remain unchanged.

## Actual progression

The first two new Journal-failure injections failed on the P2 implementation: Close attempts were 0 when seed_completed or close_started recording raised. The fix moves fallible post-seed work inside cleanup protection and separates Close attempts from cleanup-event recording. Both regressions are retained; close_result write failure and primary/secondary-error preservation are also covered.

Dedicated Windows Python 3.12.3, pytest 9.2.0:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m examples.p3_fault_matrix
```

Full regression: **336 passed = 173 P0 + 56 P1 + 38 P2 + 69 P3**. The runnable matrix emits 42 cases: 21 scenarios × normal/failing Close.

A regular wheel was installed in a separate non-editable environment and run from outside the checkout. The new timeouts module loaded from site-packages; shipment committed before a tool deadline, then execution stopped with tool_timeout while verification retained valid 1.0 and Close succeeded. compileall and git diff --check also passed.

## Gate evidence

| Gate | Validation |
|---|---|
| G06 | Valid zero, reliable positive score after an Agent fault, masked unavailable/expired verification, and pre-seed EpisodeFailure remain distinct |
| G07 | Successful seed closes across handled failures and external cancellation; logging errors cannot skip Close; Close exceptions/timeouts do not overwrite normal scoring; active exceptions/cancellation survive cleanup logging errors |
| G11 | Independent model/Environment counters match recorded attempts/dispatches; counts stay within logged limits; timed-out calls are not retried |
| G14 | completed/zero/healthy; incomplete/one/healthy; failed/one/healthy; completed/None/healthy; completed/one/unhealthy, with additional cleanup-failure combinations |

Additional tests exercise finite positive timeout configuration, callee TimeoutError vs Runtime deadline, cancellation swallowed by a deliberately bad fixture, actual external cancellation during four phases, partial Journal without a fabricated completion seal, and a model timeout after successful shipment.

## Result interpretation

Tool timeout after ship commits gives failed execution with valid reward=1.0 when the local authoritative state remains readable. Verifier timeout gives reward=None and Mask, even when shipment happened. Close timeout adds cleanup_failure independently. Complete records of known failures can be healthy under the four enabled evidence checks; this is not NeMo's full policy-model/token-health verdict.

External cancellation propagates. Partial Journal checks in tests use a capture fixture; the normal cancelled API does not return a full record. Critical Journal writer failure is propagated after attempting Close rather than fabricating trustworthy evidence. The deadline is cooperative per call, not a hard process/episode timeout; no retry, transaction rollback, network recovery or crash persistence was added.

## Source and remaining work

P2_CHAIN_WALKTHROUGH.md explains the actual parser-failure e6–e9 chain. P3_RELIABILITY.md documents rules and cites official Python timeout/cancellation APIs and fixed NeMo RolloutFailure semantics. No NeMo E8.x or official suite was executed in this stage.

Hosted CI results are attached to the current commit separately; this local record does not pre-claim their completion. P4/P5 and the full v0.1 delivery remain pending.

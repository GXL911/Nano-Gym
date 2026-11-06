# P4 validation record — 2026-11-06

Base: merged P1–P3 main commit `5d0c63134400d88f90f80c4bf390a67296050786`. Branch: feat/p4-weather-environment. Merge details and successful baseline CI are in MERGE_RECORD_P1_P3.md.

## Implementation and scope

Adds one deterministic action-based environment in nano_gym/environments/simple_tool_call.py: WeatherWorld, immutable successful-query receipts, WeatherEnvironment, WeatherVerifier and task fixture. Reuses the existing Runtime and string-object schema support without changing any core module.

The weather task grades actual completed target lookup with the fixed result, not the presence of a request or the final answer text. Intent components are explicitly observed-view diagnostics. The scoring contract and fixed NeMo example/fixture comparison are in P4_ACTION_SCORING.md.

## Actual local checks

Windows Python 3.12.3, pytest 9.2.0:

- Merged main baseline: 336 passed.
- P4 full regression: **372 passed = 173 P0 + 56 P1 + 38 P2 + 69 P3 + 36 P4**.
- `python -m examples.p4_environment_demo` produced eight cases, shown below.
- `python -m compileall -q nano_gym` and `git diff --check` passed.
- `git diff 5d0c631 --exit-code` against contracts.py, engine.py, harness.py, tools.py, environment.py, verifier.py, model.py, events.py, trajectory.py, health.py, timeouts.py, __init__.py and the existing order environment was empty/successful.

Built a regular wheel with `python -m pip wheel --no-deps .`, then force-installed it into the separate non-editable `work/p1-wheel-env` environment. Ran `work/smoke_p4_wheel.py` from outside the checkout: the imported weather module resolved to that environment's `Lib/site-packages/nano_gym/environments/simple_tool_call.py`. One unchanged EpisodeRunner implementation ran order_fulfillment and simple_tool_call; both returned reward 1.0 and healthy evidence. This verifies installed module delivery for both fixtures, not merely editable-import behavior. The installed environment was reused and replaced with the P4 wheel, rather than claimed as a newly clean environment.

Wheel: `nano_gym_edu-0.1.0-py3-none-any.whl`, 26,022 bytes, SHA256 `f14c59b229c38e35920653dd3a8610f49cd43d327931521b3cbbf9e4c9aaaed5`.

The first cross-environment reuse test incorrectly used Task ID fixture while the order script requested O-101. The existing order implementation correctly returned valid 0.0. Correcting the test fixture restored the intended success case; no Runtime rule was changed to accommodate it.

| Case | Environment dispatches | Successful weather receipts | Reward | Execution | Evidence |
|---|---:|---:|---:|---|---|
| order_success | 2 | n/a | 1.0 | completed | healthy |
| weather_success | 1 | 1 | 1.0 | completed | healthy |
| weather_invalid_json | 0 | 0 | 0.0 | completed | healthy |
| weather_wrong_city | 1 | 1 | 0.0 | completed | healthy |
| weather_guess | 0 | 0 | 0.0 | completed | healthy |
| weather_unknown_city | 1 | 0 | 0.0 | completed | healthy |
| weather_projection_loss | 1 | 1 | 1.0 | completed | unhealthy |
| weather_lookup_then_timeout | 1 | 1 | 1.0 | failed | healthy |

The last case completes the lookup before an injected timeout prevents return delivery. The task scores the completed action; this does not establish that the model received the result. Absence of a success receipt also does not mean zero attempts: unknown-city lookup attempted the tool and failed a business rule.

## Gate mapping and controls

G01: one unchanged EpisodeRunner/AgentHarness/Executor/Journal/Projector/HealthChecker executes both state-based order tasks and action-based weather tasks. Generic tests cover reuse, measurement failure and secondary Close failure in both environments.

G12: reuse the same ScriptedModel template with separate EpisodeKey/State. Execution summaries, valid rewards and health verdicts reproduce; receipts/data/cursors do not leak. Different Episode identities intentionally give different receipt IDs.

Other controls cover both target cities, wrong/unknown city, malformed/extra arguments, correct guess without tools, observed intent vs actual execution, explicit receipt-to-result joins, mutable payload isolation, private truth exposure only through legitimate tool output, partial batch budgets, model/timeout failures after lookup, damaged/crashing projectors, forged trajectory without receipts, foreign/duplicate/corrupt receipts, weather-fixture changes, unreadable ledger, invalid scoring specs and idempotent Close.

## Limits and remaining delivery

The 36 P4 tests support these fixtures and rules. They do not establish arbitrary-environment compatibility, real weather/API behavior, real LLM skill or security against a malicious in-process Environment. No NeMo official test was run.

Current diagnostics contain authoritative World snapshots. P5 still owns formal JSONL/CLI, schema round-trip and what must be saved for independent scoring audits. Hosted CI is reported separately for the current commit; local success does not pre-claim its completion. Full v0.1 delivery remains P5 work.

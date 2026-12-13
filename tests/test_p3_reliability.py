"""P3 checks interactions among failure, authority, evidence and cleanup."""
import asyncio

import pytest

import nano_gym.engine as engine_module
from nano_gym.contracts import ModelDecision, ToolCall
from nano_gym.engine import EpisodeRunner
from nano_gym.environments.order_fulfillment import OrderEnvironment, OrderVerifier, order_task
from nano_gym.events import EventJournal
from nano_gym.model import ScriptedModel
from nano_gym.health import HealthChecker
from nano_gym.timeouts import CallTimeoutError, await_call
from nano_gym.trajectory import TrajectoryProjector
from examples.p3_fault_matrix import run_scenario


class AuditWriteError(RuntimeError):
    pass


@pytest.mark.parametrize("fault_kind", ["seed_completed", "close_started", "close_result"])
def test_audit_write_failure_cannot_skip_the_close_attempt(monkeypatch, fault_kind):
    class FailingJournal(EventJournal):
        def append(self, kind, source, payload, **context):
            if kind == fault_kind:
                raise AuditWriteError(kind)
            super().append(kind, source, payload, **context)

    class CloseWitness(OrderEnvironment):
        close_attempts = 0

        async def close(self, key, state):
            self.close_attempts += 1
            await super().close(key, state)

    monkeypatch.setattr(engine_module, "EventJournal", FailingJournal)
    env = CloseWitness()
    runner = EpisodeRunner(env, OrderVerifier())
    with pytest.raises(AuditWriteError):
        asyncio.run(runner.run(order_task(), ScriptedModel([ModelDecision("m1", final_text="done")])))
    assert env.close_attempts == 1


@pytest.mark.parametrize(("fault_kind", "dispatches"), [
    ("model_call", 0), ("tool_requested", 0), ("tool_processing", 0), ("tool_dispatch", 0),
    ("tool_execution", 1), ("tool_result", 1),
])
def test_agent_journal_failure_propagates_without_sealing(monkeypatch, fault_kind, dispatches):
    class FailingJournal(EventJournal):
        def append(self, kind, source, payload, **context):
            if kind == fault_kind:
                raise AuditWriteError(kind)
            super().append(kind, source, payload, **context)

    class Witness(OrderEnvironment):
        executes = 0
        closes = 0

        async def execute(self, state, name, args):
            self.executes += 1
            return await super().execute(state, name, args)

        async def close(self, key, state):
            self.closes += 1
            await super().close(key, state)

    journal = FailingJournal(order_task().key)
    monkeypatch.setattr(engine_module, "EventJournal", lambda key: journal)
    env = Witness()
    script = ScriptedModel([ModelDecision("m1", (ToolCall("t1", "reserve_order", '{"order_id":"O-101"}'),))])
    with pytest.raises(AuditWriteError, match=fault_kind):
        asyncio.run(EpisodeRunner(env, OrderVerifier()).run(order_task(), script))
    assert (env.executes, env.closes) == (dispatches, 1)
    kinds = [event.kind for event in journal.snapshot()]
    assert kinds[-2:] == ["close_started", "close_result"]
    assert "episode_end" not in kinds
    assert ("tool_dispatch" in kinds) == (dispatches == 1)


# Explicit expectations are separate from the example's fault fixture logic.
# case, status, reason, model attempts, processed requests, final state, reward
EXPECTED = [
    ("success", "completed", "final_answer", 2, 2, "shipped", 1.0),
    ("false_claim", "completed", "final_answer", 1, 0, "pending", 0.0),
    ("admission_error", "failed", "environment_mismatch", 0, 0, None, None),
    ("seed_error", "failed", "seed_error", 0, 0, None, None),
    ("session_error", "failed", "model_session_error", 0, 0, "pending", 0.0),
    ("schema_error", "failed", "tool_schema_error", 0, 0, "pending", 0.0),
    ("model_error_before", "failed", "model_error", 1, 0, "pending", 0.0),
    ("invalid_json", "completed", "final_answer", 2, 1, "pending", 0.0),
    ("business_order", "completed", "final_answer", 2, 2, "reserved", 0.0),
    ("tool_error_after_reserve", "failed", "tool_execution_error", 1, 1, "reserved", 0.0),
    ("model_error_after_ship", "failed", "model_error", 2, 2, "shipped", 1.0),
    ("state_unavailable", "completed", "final_answer", 2, 2, "shipped", None),
    ("verifier_error", "completed", "final_answer", 2, 2, "shipped", None),
    ("model_budget", "incomplete", "max_model_calls", 1, 2, "shipped", 1.0),
    ("tool_budget", "incomplete", "max_tool_calls", 1, 1, "reserved", 0.0),
    ("model_timeout", "failed", "model_timeout", 1, 0, "pending", 0.0),
    ("tool_timeout_before", "failed", "tool_timeout", 1, 1, "pending", 0.0),
    ("tool_timeout_after_ship", "failed", "tool_timeout", 1, 2, "shipped", 1.0),
    ("verifier_timeout", "completed", "final_answer", 2, 2, "shipped", None),
    ("close_timeout", "completed", "final_answer", 2, 2, "shipped", 1.0),
    ("projection_loss", "completed", "final_answer", 2, 2, "shipped", 1.0),
]


@pytest.mark.parametrize("case,status,reason,models,tools,world,reward", EXPECTED)
@pytest.mark.parametrize("close_fails", [False, True])
def test_failure_matrix_preserves_authority_counts_and_secondary_cleanup(
    case, status, reason, models, tools, world, reward, close_fails,
):
    result = asyncio.run(asyncio.wait_for(run_scenario(case, close_fails=close_fails), 3))
    summary, record = result["summary"], result["record"]
    assert summary["execution"] == {"status": status, "stop_reason": reason, "model_calls": models, "tool_calls": tools}
    assert summary["model_attempts"] == models
    limits = result["journal"][0]["payload"]["limits"]
    assert models <= limits["max_model_calls"] and tools <= limits["max_tool_calls"]
    assert summary["world_status"] == world and summary["reward"] == reward
    seeded = world is not None
    assert summary["verify_attempts"] == int(seeded)
    assert summary["close_attempts"] == int(seeded)
    assert summary["evidence_health"] == ("unhealthy" if case == "projection_loss" else "healthy")
    assert sum(event["kind"] == "tool_processing" for event in result["journal"]) == tools
    assert sum(event["kind"] == "tool_dispatch" for event in result["journal"]) == summary["environment_dispatches"]
    if not seeded:
        assert record["verification"] is None and record["failure"]["stage"] in ("admission", "seed")
        assert not summary["cleanup_kinds"]
    else:
        assert record["failure"] is None
        assert summary["mask_sample"] is (reward is None)
        assert len(summary["cleanup_kinds"]) == int(close_fails or case == "close_timeout")
        if close_fails:
            assert summary["cleanup_kinds"] == ["RuntimeError"]
        elif case == "close_timeout":
            assert summary["cleanup_kinds"] == ["close_timeout"]
        if case.startswith("tool_timeout"):
            outcomes = [event for event in result["journal"] if event["kind"] == "tool_execution"]
            assert outcomes[-1]["payload"]["status"] == "timeout"
            assert outcomes[-1]["payload"]["execution_started"] is None


@pytest.mark.parametrize("case", ["success", "verifier_error", "model_error_before"])
def test_close_timeout_does_not_replace_score_mask_or_agent_stop(case):
    result = asyncio.run(asyncio.wait_for(run_scenario(case, close_hangs=True), 3))
    summary = result["summary"]
    assert summary["reward"] == {"success": 1.0, "verifier_error": None, "model_error_before": 0.0}[case]
    assert summary["cleanup_kinds"] == ["close_timeout"]
    assert summary["close_attempts"] == 1 and summary["world_closed"] is False
    assert summary["evidence_health"] == "healthy"


@pytest.mark.parametrize("parameter,bad", [
    ("model_timeout_s", 0), ("model_timeout_s", True),
    ("tool_timeout_s", -1), ("tool_timeout_s", float("nan")),
    ("verification_timeout_s", float("inf")), ("verification_timeout_s", "1"),
    ("close_timeout_s", False), ("close_timeout_s", 10**1000),
])
def test_invalid_timeout_configuration_is_rejected_before_seed(parameter, bad):
    with pytest.raises(ValueError):
        EpisodeRunner(OrderEnvironment(), OrderVerifier(), **{parameter: bad})


def test_callee_timeout_error_is_not_misclassified_as_our_deadline():
    original = TimeoutError("callee-specific failure")

    async def action():
        raise original

    with pytest.raises(TimeoutError) as caught:
        asyncio.run(await_call(action, 1.0, "tool"))
    assert caught.value is original and not isinstance(caught.value, CallTimeoutError)


def test_swallowed_timeout_cancellation_cannot_turn_a_late_call_into_success():
    class LateEnvironment(OrderEnvironment):
        attempts = 0

        async def execute(self, state, name, args):
            self.attempts += 1
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                # Deliberately bad fixture: commit after suppressing cancellation.
                return await super().execute(state, name, args)

    env = LateEnvironment()
    model = ScriptedModel([ModelDecision("m1", (ToolCall("t1", "reserve_order", '{"order_id":"O-101"}'),))])
    runner = EpisodeRunner(env, OrderVerifier(), tool_timeout_s=0.01)
    result = asyncio.run(asyncio.wait_for(runner.run_detailed(order_task(), model), 3))
    assert env.attempts == 1 and result.state.status == "reserved"
    assert result.record.execution.stop_reason == "tool_timeout"
    assert result.record.verification.reward == 0.0 and result.state.closed


def test_primary_audit_exception_survives_secondary_cleanup_audit_exception(monkeypatch):
    primary, secondary = AuditWriteError("primary seed receipt"), AuditWriteError("secondary close receipt")

    class FailingJournal(EventJournal):
        def append(self, kind, source, payload, **context):
            if kind == "seed_completed":
                raise primary
            if kind == "close_started":
                raise secondary
            super().append(kind, source, payload, **context)

    class Witness(OrderEnvironment):
        attempts = 0

        async def close(self, key, state):
            self.attempts += 1
            await super().close(key, state)

    monkeypatch.setattr(engine_module, "EventJournal", FailingJournal)
    env = Witness()
    with pytest.raises(AuditWriteError) as caught:
        asyncio.run(EpisodeRunner(env, OrderVerifier()).run(order_task(), ScriptedModel([])))
    assert caught.value is primary and env.attempts == 1
    assert any("secondary close receipt" in note for note in primary.__notes__)


@pytest.mark.parametrize("phase,close_fails", [
    ("model", False), ("model", True), ("tool", False), ("tool", True),
    ("verification", False), ("verification", True), ("close", False),
])
def test_external_cancellation_propagates_and_partial_journal_is_not_finished(monkeypatch, phase, close_fails):
    journals = []

    class CaptureJournal(EventJournal):
        def __init__(self, key):
            super().__init__(key)
            journals.append(self)

    monkeypatch.setattr(engine_module, "EventJournal", CaptureJournal)

    async def scenario():
        reached = asyncio.Event()

        class Env(OrderEnvironment):
            closes = dispatches = 0
            world = None

            async def seed(self, key, public):
                self.world = await super().seed(key, public)
                return self.world

            async def execute(self, state, name, args):
                self.dispatches += 1
                value = await super().execute(state, name, args)
                if phase == "tool":
                    reached.set()
                    await asyncio.Event().wait()
                return value

            async def close(self, key, state):
                self.closes += 1
                if phase == "close":
                    reached.set()
                    await asyncio.Event().wait()
                if close_fails:
                    raise RuntimeError("close failed while cancellation is pending")
                await super().close(key, state)

        class Verifier(OrderVerifier):
            attempts = 0

            async def verify(self, public, private, state, trace):
                self.attempts += 1
                if phase == "verification":
                    reached.set()
                    await asyncio.Event().wait()
                return await super().verify(public, private, state, trace)

        template = ScriptedModel([
            ModelDecision("m1", (ToolCall("t1", "reserve_order", '{"order_id":"O-101"}'),
                                 ToolCall("t2", "ship_order", '{"order_id":"O-101"}'))),
            ModelDecision("m2", final_text="done"),
        ])
        base_session = template.new_episode()

        class Model:
            def new_episode(self):
                return self

            async def generate(self, history, tools):
                if phase == "model":
                    reached.set()
                    await asyncio.Event().wait()
                return await base_session.generate(history, tools)

        env, verifier = Env(), Verifier()
        task = asyncio.create_task(EpisodeRunner(env, verifier).run_detailed(order_task(), Model()))
        await asyncio.wait_for(reached.wait(), 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert env.closes == 1
        assert env.world.status == {"model": "pending", "tool": "reserved", "verification": "shipped", "close": "shipped"}[phase]
        assert verifier.attempts == int(phase in ("verification", "close"))
        assert env.world.closed is (not close_fails and phase != "close")
        events = journals[0].snapshot()
        assert not any(event.kind == "episode_end" for event in events)
        if phase == "close":
            assert any(event.kind == "verify" for event in events)
        health = HealthChecker().check(events, TrajectoryProjector().project(events))
        assert health["verdict"] == "unobserved"

    asyncio.run(asyncio.wait_for(scenario(), 3))


@pytest.mark.parametrize("fault_kind", ["close_started", "close_result"])
def test_cleanup_audit_error_cannot_replace_external_cancellation(monkeypatch, fault_kind):
    class FailingJournal(EventJournal):
        def append(self, kind, source, payload, **context):
            if kind == fault_kind:
                raise AuditWriteError("cleanup journal unavailable")
            super().append(kind, source, payload, **context)

    monkeypatch.setattr(engine_module, "EventJournal", FailingJournal)

    async def scenario():
        reached = asyncio.Event()

        class Model:
            def new_episode(self):
                return self

            async def generate(self, history, tools):
                reached.set()
                await asyncio.Event().wait()

        class Env(OrderEnvironment):
            attempts = 0

            async def close(self, key, state):
                self.attempts += 1
                await super().close(key, state)

        env = Env()
        task = asyncio.create_task(EpisodeRunner(env, OrderVerifier()).run(order_task(), Model()))
        await asyncio.wait_for(reached.wait(), 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError) as caught:
            await task
        assert env.attempts == 1
        assert any("Cleanup evidence error" in note for note in caught.value.__notes__)

    asyncio.run(asyncio.wait_for(scenario(), 3))


def test_model_timeout_after_successful_tools_retains_valid_one_and_attempt_count():
    base = ScriptedModel([
        ModelDecision("m1", (ToolCall("t1", "reserve_order", '{"order_id":"O-101"}'),
                             ToolCall("t2", "ship_order", '{"order_id":"O-101"}'))),
    ]).new_episode()

    class Model:
        attempts = 0

        def new_episode(self):
            return self

        async def generate(self, history, tools):
            self.attempts += 1
            if self.attempts == 2:
                await asyncio.Event().wait()
            return await base.generate(history, tools)

    model = Model()
    runner = EpisodeRunner(OrderEnvironment(), OrderVerifier(), model_timeout_s=0.01)
    result = asyncio.run(asyncio.wait_for(runner.run_detailed(order_task(), model), 3))
    assert model.attempts == result.record.execution.model_calls == 2
    assert result.record.execution.stop_reason == "model_timeout"
    assert result.record.verification.reward == 1.0 and result.state.closed
    assert result.record.evidence_health["verdict"] == "healthy"

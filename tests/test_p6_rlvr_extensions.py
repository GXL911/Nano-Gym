"""Tests for OpenAICompatibleModel, SQLiteEnvironment, and RolloutCollector."""
from __future__ import annotations

import asyncio
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import threading

import pytest

from nano_gym.collector import RolloutCollector
from nano_gym.contracts import EpisodeKey, ModelDecision, ToolCall
from nano_gym.engine import EpisodeRunner
from nano_gym.environments.sqlite_sandbox import (
    SQLiteEnvironment,
    SQLiteVerifier,
    sqlite_ledger_task,
)
from nano_gym.model import ScriptedModel
from nano_gym.openai_adapter import OpenAICompatibleModel


def test_sqlite_environment_valid_transfer_and_false_claim():
    env = SQLiteEnvironment()
    verifier = SQLiteVerifier()

    # 1. False claim without executing SQL scores 0.0 (State Authority != Final Text)
    false_claim = ScriptedModel([ModelDecision("m1", final_text="Done, transferred 150!")])
    rec_false = asyncio.run(EpisodeRunner(env, verifier).run(sqlite_ledger_task(), false_claim))
    assert rec_false.verification is not None
    assert rec_false.verification.reward == 0.0
    assert rec_false.verification.measurement_valid is True
    assert rec_false.verification.mask_sample is False
    assert rec_false.evidence_health["verdict"] == "healthy"

    # 2. Genuine SQL transfer scores 1.0
    valid_script = ScriptedModel([
        ModelDecision("m1", (
            ToolCall("t1", "execute_sql", json.dumps({"sql": "UPDATE accounts SET balance = balance - 150 WHERE name = 'alice'"})),
            ToolCall("t2", "execute_sql", json.dumps({"sql": "UPDATE accounts SET balance = balance + 150 WHERE name = 'bob'"})),
            ToolCall("t3", "execute_sql", json.dumps({"sql": "INSERT INTO transfers (from_acct, to_acct, amount) VALUES ('alice', 'bob', 150)"})),
        )),
        ModelDecision("m2", final_text="Transferred 150 from alice to bob."),
    ])
    rec_ok = asyncio.run(EpisodeRunner(env, verifier).run(sqlite_ledger_task(), valid_script))
    assert rec_ok.verification is not None
    assert rec_ok.verification.reward == 1.0
    assert rec_ok.verification.components == {
        "accounts_match": 1.0,
        "transfers_logged": 1.0,
        "balance_conservation": 1.0,
    }
    assert rec_ok.evidence_health["verdict"] == "healthy"


def test_sqlite_environment_rejects_forbidden_and_multi_statement_sql():
    env = SQLiteEnvironment()
    verifier = SQLiteVerifier()
    bad_script = ScriptedModel([
        ModelDecision("m1", (
            ToolCall("t1", "execute_sql", json.dumps({"sql": "DROP TABLE accounts"})),
            ToolCall("t2", "execute_sql", json.dumps({"sql": "SELECT 1; SELECT 2"})),
            ToolCall("t3", "execute_sql", json.dumps({"sql": "SELECT name, balance FROM accounts ORDER BY name"})),
        )),
        ModelDecision("m2", final_text="Checked."),
    ])
    run = asyncio.run(EpisodeRunner(env, verifier).run_detailed(sqlite_ledger_task(), bad_script))
    assert run.record.verification is not None
    assert run.record.verification.reward == 0.0
    assert run.state.closed is True
    tool_events = run.record.trajectory["tool_calls"]
    statuses = {tc["tool_call_id"]: tc["status"] for tc in tool_events}
    assert statuses["t1"] == "failed_tool_error"
    assert statuses["t2"] == "failed_tool_error"
    assert statuses["t3"] == "completed"


def test_openai_adapter_over_real_loopback_http_with_sqlite():
    """End-to-end loopback HTTP server speaking OpenAI /v1/chat/completions."""
    received_payloads: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def do_POST(self):  # noqa: N802
            assert self.path == "/v1/chat/completions"
            length = int(self.headers["Content-Length"])
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            received_payloads.append(body)
            turn = len(received_payloads)

            if turn == 1:
                resp = {
                    "id": "chatcmpl-1",
                    "model": "mock-qwen",
                    "usage": {"prompt_tokens": 42, "completion_tokens": 18, "total_tokens": 60},
                    "choices": [{
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "logprobs": {"content": [{"token": "UPDATE", "logprob": -0.05}]},
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_bad_json",
                                    "type": "function",
                                    "function": {"name": "execute_sql", "arguments": "{not valid json"},
                                },
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "execute_sql",
                                        "arguments": json.dumps({"sql": "UPDATE accounts SET balance = balance - 150 WHERE name = 'alice'"}),
                                    },
                                },
                                {
                                    "id": "call_2",
                                    "type": "function",
                                    "function": {
                                        "name": "execute_sql",
                                        "arguments": json.dumps({"sql": "UPDATE accounts SET balance = balance + 150 WHERE name = 'bob'"}),
                                    },
                                },
                                {
                                    "id": "call_3",
                                    "type": "function",
                                    "function": {
                                        "name": "execute_sql",
                                        "arguments": json.dumps({"sql": "INSERT INTO transfers (from_acct, to_acct, amount) VALUES ('alice', 'bob', 150)"}),
                                    },
                                },
                            ],
                        },
                    }],
                }
            else:
                resp = {
                    "id": "chatcmpl-2",
                    "model": "mock-qwen",
                    "usage": {"prompt_tokens": 120, "completion_tokens": 8, "total_tokens": 128},
                    "choices": [{
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "Transfer complete."},
                    }],
                }
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        model = OpenAICompatibleModel(
            "mock-qwen",
            base_url=f"http://127.0.0.1:{port}/v1",
            api_key="test-key",
            request_logprobs=True,
        )
        record = asyncio.run(
            EpisodeRunner(SQLiteEnvironment(), SQLiteVerifier()).run(sqlite_ledger_task(), model)
        )
    finally:
        server.shutdown()
        server.server_close()

    assert len(received_payloads) == 2
    assert received_payloads[0]["logprobs"] is True
    assert received_payloads[0]["tools"][0]["function"]["name"] == "execute_sql"
    # Second request must carry the tool observations back in OpenAI role=tool format.
    tool_msgs = [m for m in received_payloads[1]["messages"] if m["role"] == "tool"]
    assert len(tool_msgs) == 4
    # Malformed JSON was preserved for ToolExecutor (invalid arguments), while the 3 valid SQL calls succeeded.
    statuses = {tc["tool_call_id"]: tc["status"] for tc in record.trajectory["tool_calls"]}
    assert statuses["call_bad_json"] == "failed_invalid_arguments"
    assert record.verification is not None
    assert record.verification.reward == 1.0
    assert record.evidence_health["verdict"] == "healthy"


def test_rollout_collector_grpo_mask_exclusion_and_concurrency(tmp_path):
    active = 0
    peak_active = 0

    class _TrackedModel:
        def __init__(self) -> None:
            self.counter = 0

        def new_episode(self):
            idx = self.counter
            self.counter += 1
            return _TrackedSession(idx)

    class _TrackedSession:
        def __init__(self, idx: int) -> None:
            self.idx = idx
            self.step = 0

        async def generate(self, history, tools):
            nonlocal active, peak_active
            active += 1
            peak_active = max(peak_active, active)
            try:
                await asyncio.sleep(0.01)
                self.step += 1
                if self.idx in (0, 1):
                    if self.step == 1:
                        return ModelDecision("m1", (
                            ToolCall("t1", "execute_sql", json.dumps({"sql": "UPDATE accounts SET balance = balance - 150 WHERE name = 'alice'"})),
                            ToolCall("t2", "execute_sql", json.dumps({"sql": "UPDATE accounts SET balance = balance + 150 WHERE name = 'bob'"})),
                            ToolCall("t3", "execute_sql", json.dumps({"sql": "INSERT INTO transfers (from_acct, to_acct, amount) VALUES ('alice', 'bob', 150)"})),
                        ))
                    return ModelDecision("m2", final_text="Done")
                return ModelDecision("m1", final_text="False claim")
            finally:
                active -= 1

    class _MaskLastVerifier(SQLiteVerifier):
        async def verify(self, public, private, state, trace=None):
            if state.key.rollout_id.endswith(".g3"):
                raise RuntimeError("verifier unavailable")
            return await super().verify(public, private, state, trace)

    collector = RolloutCollector(SQLiteEnvironment(), _MaskLastVerifier(), max_concurrency=2)
    task = sqlite_ledger_task(EpisodeKey("grpo-run", "ledger", "T-1", "r0"))
    report = asyncio.run(collector.collect([task], _TrackedModel(), group_size=4))

    assert peak_active <= 2
    assert report.total_rollouts == 4
    assert report.valid_unmasked == 3
    assert report.masked_count == 1
    assert report.healthy_count == 4

    # Group stats must be computed strictly on [1.0, 1.0, 0.0] (excluding the masked sample).
    g = report.groups[0]
    assert math.isclose(g.mean_reward, 2.0 / 3.0, rel_tol=1e-6)
    expected_std = math.sqrt(((1 / 3) ** 2 * 2 + (2 / 3) ** 2) / 3)
    assert math.isclose(g.std_reward, expected_std, rel_tol=1e-6)

    by_idx = {s.group_index: s for s in report.samples}
    assert by_idx[3].mask_sample is True
    assert by_idx[3].reward is None
    assert by_idx[3].advantage is None
    # Valid unmasked advantages must sum to 0.
    valid_advs = [by_idx[i].advantage for i in (0, 1, 2)]
    assert all(a is not None for a in valid_advs)
    assert math.isclose(sum(valid_advs), 0.0, abs_tol=1e-6)
    assert by_idx[0].advantage > 0 and by_idx[2].advantage < 0

    out = report.write_rl_jsonl(tmp_path / "grpo.jsonl")
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 4
    assert rows[3]["mask_sample"] is True
    assert rows[3]["advantage"] is None


def test_rollout_collector_zero_variance_group_has_zero_advantage():
    always_false = ScriptedModel([ModelDecision("m1", final_text="No tools")])
    collector = RolloutCollector(SQLiteEnvironment(), SQLiteVerifier(), max_concurrency=3)
    report = asyncio.run(collector.collect([sqlite_ledger_task()], always_false, group_size=3))
    assert report.valid_unmasked == 3
    assert all(s.advantage == 0.0 for s in report.samples)
    assert report.groups[0].std_reward == 0.0


def test_rollout_collector_rejects_invalid_args():
    with pytest.raises(ValueError):
        RolloutCollector(SQLiteEnvironment(), SQLiteVerifier(), max_concurrency=0)
    collector = RolloutCollector(SQLiteEnvironment(), SQLiteVerifier())
    with pytest.raises(ValueError):
        asyncio.run(collector.collect([sqlite_ledger_task()], ScriptedModel([]), group_size=0))
    with pytest.raises(ValueError):
        asyncio.run(collector.collect([sqlite_ledger_task()], ScriptedModel([]), max_retries=-1))


def test_rollout_collector_retries_transient_masked_failure_with_incremented_attempt():
    """Retryable/masked failures increment attempt on the SAME rollout_id without inflating group_size."""

    class _FlakyOnceVerifier(SQLiteVerifier):
        async def verify(self, public, private, state, trace=None):
            if state.key.attempt == 0:
                raise RuntimeError("transient verifier outage on attempt 0")
            return await super().verify(public, private, state, trace)

    valid_script = ScriptedModel([
        ModelDecision("m1", (
            ToolCall("t1", "execute_sql", json.dumps({"sql": "UPDATE accounts SET balance = balance - 150 WHERE name = 'alice'"})),
            ToolCall("t2", "execute_sql", json.dumps({"sql": "UPDATE accounts SET balance = balance + 150 WHERE name = 'bob'"})),
            ToolCall("t3", "execute_sql", json.dumps({"sql": "INSERT INTO transfers (from_acct, to_acct, amount) VALUES ('alice', 'bob', 150)"})),
        )),
        ModelDecision("m2", final_text="Done"),
    ])
    collector = RolloutCollector(SQLiteEnvironment(), _FlakyOnceVerifier(), max_concurrency=2)
    task = sqlite_ledger_task(EpisodeKey("retry-run", "ledger", "T-retry", "r0"))
    report = asyncio.run(collector.collect([task], valid_script, group_size=2, max_retries=2))

    assert report.total_rollouts == 2
    assert report.total_attempts == 4  # 2 rollouts x (attempt 0 masked + attempt 1 succeeded)
    assert report.valid_unmasked == 2
    assert report.masked_count == 0
    for sample in report.samples:
        assert sample.attempts_used == 2
        assert len(sample.attempt_history) == 1
        assert sample.attempt_history[0].identity.attempt == 0
        assert sample.attempt_history[0].verification.mask_sample is True
        assert sample.record.identity.attempt == 1
        assert sample.record.identity.rollout_id == sample.attempt_history[0].identity.rollout_id
        assert sample.record.identity.capture_id.endswith("-a1")
        assert sample.reward == 1.0


def test_rollout_collector_never_retries_terminal_failure():
    """Terminal EpisodeFailure (e.g., environment mismatch) must stop at attempt=0."""
    wrong_env_task = sqlite_ledger_task(EpisodeKey("term-run", "ledger", "T-bad", "r0"))
    wrong_env_task = wrong_env_task.__class__(
        key=wrong_env_task.key,
        public=wrong_env_task.public,
        private=wrong_env_task.private,
        environment_name="wrong_environment_name",
        task_version="1",
    )
    collector = RolloutCollector(SQLiteEnvironment(), SQLiteVerifier(), max_concurrency=2)
    report = asyncio.run(collector.collect([wrong_env_task], ScriptedModel([]), group_size=1, max_retries=3))
    assert report.total_rollouts == 1
    assert report.total_attempts == 1
    assert report.samples[0].attempts_used == 1
    assert report.samples[0].record.failure is not None
    assert report.samples[0].record.failure.terminal is True


def test_sqlite_capture_and_offline_audit():
    """SQLiteWorld supports verification-time snapshot capture and offline audit re-grading."""
    from nano_gym.api import capture
    from nano_gym.audit import audit_episode
    from nano_gym.model import ScriptedStep
    from nano_gym.storage import ScriptSpec

    steps = (
        ScriptedStep(ModelDecision("m1", (
            ToolCall("t1", "execute_sql", json.dumps({"sql": "UPDATE accounts SET balance = balance - 150 WHERE name = 'alice'"})),
            ToolCall("t2", "execute_sql", json.dumps({"sql": "UPDATE accounts SET balance = balance + 150 WHERE name = 'bob'"})),
            ToolCall("t3", "execute_sql", json.dumps({"sql": "INSERT INTO transfers (from_acct, to_acct, amount) VALUES ('alice', 'bob', 150)"})),
        ))),
        ScriptedStep(ModelDecision("m2", final_text="Done"), requires_tool_results=("t1", "t2", "t3")),
    )
    stored = asyncio.run(capture(
        sqlite_ledger_task(),
        ScriptSpec("sqlite-transfer", "1", steps),
        SQLiteEnvironment(),
        SQLiteVerifier(),
    ))
    assert stored.authority.status == "available"
    assert stored.authority.state_type == "sqlite_world/1"
    audit = asyncio.run(audit_episode(stored))
    assert audit["status"] == "passed"
    assert audit["score"]["status"] == "matched"
    assert audit["score"]["recomputed"]["reward"] == 1.0


def test_p61_grpo_group_identity_prevents_task_id_collision():
    """Tasks sharing task_id across different tasksets/specs must never merge into one GRPO group."""
    from nano_gym.contracts import PrivateSpec, PublicTask, Task

    task_a = sqlite_ledger_task(EpisodeKey("run-1", "ledger-A", "T001", "rA"))
    task_b = Task(
        key=EpisodeKey("run-1", "ledger-B", "T001", "rB"),
        public=PublicTask(
            prompt="Keep balances unchanged (alice=500, bob=200).",
            tools_allowed=("execute_sql",),
        ),
        private=PrivateSpec(
            expected_final_state={
                "accounts": {"alice": 500, "bob": 200},
                "transfers": [],
                "total_balance": 700,
            },
            scoring_rule="sqlite_ledger_v1",
        ),
        environment_name="sqlite_ledger",
        task_version="1",
    )

    no_op = ScriptedModel([ModelDecision("m1", final_text="No changes needed.")])
    collector = RolloutCollector(SQLiteEnvironment(), SQLiteVerifier(), max_concurrency=2)
    report = asyncio.run(collector.collect([task_a, task_b], no_op, group_size=2))

    assert len(report.groups) == 2
    assert report.groups[0].group_key.taskset == "ledger-A"
    assert report.groups[1].group_key.taskset == "ledger-B"
    assert report.groups[0].group_key.task_fingerprint != report.groups[1].group_key.task_fingerprint
    assert report.groups[0].mean_reward == 0.0
    assert report.groups[1].mean_reward == 1.0
    assert [s.advantage for s in report.samples] == [0.0, 0.0, 0.0, 0.0]


def test_p62_model_outage_is_ineligible_retried_and_never_contaminates_grpo():
    """Model server TimeoutError must trigger retries and never poison sibling GRPO advantages."""

    def offline_transport(*args):
        raise TimeoutError("offline")

    offline_model = OpenAICompatibleModel("mock-qwen", transport=offline_transport)
    collector = RolloutCollector(SQLiteEnvironment(), SQLiteVerifier(), max_concurrency=2)
    report = asyncio.run(collector.collect([sqlite_ledger_task()], offline_model, group_size=1, max_retries=2))

    sample = report.samples[0]
    assert sample.record.execution.status == "failed"
    assert sample.record.execution.stop_reason == "model_error"
    assert sample.reward == 0.0  # Diagnostic DB verification score preserved honestly
    assert sample.evidence_healthy is True
    assert sample.training_eligibility.eligible is False
    assert sample.training_eligibility.retryable is True
    assert sample.attempts_used == 3
    assert len(sample.attempt_history) == 2
    assert sample.advantage is None
    assert report.eligible_count == 0
    assert report.contaminated_if_unfiltered_count == 1

    # Mixed group: rollout 0 suffers permanent server outage, rollout 1 succeeds cleanly.
    class _MixedOutageModel:
        def __init__(self) -> None:
            self._sessions = 0

        def new_episode(self):
            idx = self._sessions
            self._sessions += 1
            # Rollout 0 runs attempts 0 & 1 (first two sessions when max_concurrency=1), rollout 1 succeeds.
            return _OutageOrSuccessSession(fail=idx < 2)

    class _OutageOrSuccessSession:
        def __init__(self, *, fail: bool) -> None:
            self.fail = fail
            self.step = 0

        async def generate(self, history, tools):
            if self.fail:
                raise TimeoutError("offline")
            self.step += 1
            if self.step == 1:
                return ModelDecision("m1", (
                    ToolCall("t1", "execute_sql", json.dumps({"sql": "UPDATE accounts SET balance = balance - 150 WHERE name = 'alice'"})),
                    ToolCall("t2", "execute_sql", json.dumps({"sql": "UPDATE accounts SET balance = balance + 150 WHERE name = 'bob'"})),
                    ToolCall("t3", "execute_sql", json.dumps({"sql": "INSERT INTO transfers (from_acct, to_acct, amount) VALUES ('alice', 'bob', 150)"})),
                ))
            return ModelDecision("m2", final_text="Transfer complete.")

    mixed_collector = RolloutCollector(SQLiteEnvironment(), SQLiteVerifier(), max_concurrency=1)
    mixed = asyncio.run(mixed_collector.collect([sqlite_ledger_task()], _MixedOutageModel(), group_size=2, max_retries=1))
    by_idx = {s.group_index: s for s in mixed.samples}
    assert by_idx[0].training_eligibility.eligible is False
    assert by_idx[0].advantage is None
    assert by_idx[0].attempts_used == 2
    assert by_idx[1].training_eligibility.eligible is True
    assert by_idx[1].reward == 1.0
    # Rollout 1 is the sole eligible sample in the group -> advantage is 0.0, NOT polluted to +1.0!
    assert by_idx[1].advantage == 0.0
    assert mixed.groups[0].mean_reward == 1.0
    assert mixed.groups[0].std_reward == 0.0
    assert mixed.groups[0].contaminated_if_unfiltered_count == 1


def test_p63_physical_inflight_concurrency_bounded_and_drained_under_timeouts():
    """Timeouts must never fan out physical HTTP threads beyond max_inflight_requests or leak on exit."""
    import time

    lock = threading.Lock()
    active_threads = 0
    peak_threads = 0
    observed_timeouts: list[float] = []

    def slow_transport(url, headers, payload, timeout_s):
        nonlocal active_threads, peak_threads
        with lock:
            active_threads += 1
            peak_threads = max(peak_threads, active_threads)
            observed_timeouts.append(timeout_s)
        try:
            time.sleep(0.25)
            return {
                "id": "slow-1",
                "model": "mock-qwen",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "late"}}],
            }
        finally:
            with lock:
                active_threads -= 1

    model = OpenAICompatibleModel("mock-qwen", timeout_s=30.0, transport=slow_transport)
    collector = RolloutCollector(
        SQLiteEnvironment(),
        SQLiteVerifier(),
        max_concurrency=1,
        max_inflight_requests=1,
        model_timeout_s=0.04,
    )
    report = asyncio.run(collector.collect([sqlite_ledger_task()], model, group_size=4, max_retries=2))

    # Collector drains physical threads on exit and never exceeded 1 physical in-flight request.
    assert peak_threads <= 1
    assert active_threads == 0
    assert report.inflight_metrics is not None
    assert report.inflight_metrics.peak_inflight <= 1
    assert report.inflight_metrics.active_inflight == 0
    assert observed_timeouts and all(math.isclose(t, 0.04, abs_tol=1e-6) for t in observed_timeouts)
    assert report.eligible_count == 0
    assert all(s.training_eligibility.eligible is False for s in report.samples)
    assert all(s.advantage is None for s in report.samples)
    assert all(s.attempts_used == 3 for s in report.samples)


def test_p64_p65_unified_audit_and_full_metadata_logprobs_export(tmp_path):
    """Real OpenAI-compatible rollouts preserve logprobs, usage, attempt_history, and pass offline audit."""
    from nano_gym.api import capture_model
    from nano_gym.audit import audit_episode
    from nano_gym.storage import read_jsonl

    call_counter = 0

    def flaky_then_valid_transport(url, headers, payload, timeout_s):
        nonlocal call_counter
        call_counter += 1
        if call_counter == 1:
            raise TimeoutError("transient outage on attempt 0")
        has_tool_reply = any(m.get("role") == "tool" for m in payload["messages"])
        if not has_tool_reply:
            return {
                "id": f"chatcmpl-{call_counter}",
                "model": "mock-qwen-1.5b",
                "usage": {"prompt_tokens": 50, "completion_tokens": 22, "total_tokens": 72},
                "choices": [{
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "logprobs": {"content": [{"token": "UPDATE", "logprob": -0.02}]},
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {"id": "tc1", "type": "function", "function": {"name": "execute_sql", "arguments": json.dumps({"sql": "UPDATE accounts SET balance = balance - 150 WHERE name = 'alice'"})}},
                            {"id": "tc2", "type": "function", "function": {"name": "execute_sql", "arguments": json.dumps({"sql": "UPDATE accounts SET balance = balance + 150 WHERE name = 'bob'"})}},
                            {"id": "tc3", "type": "function", "function": {"name": "execute_sql", "arguments": json.dumps({"sql": "INSERT INTO transfers (from_acct, to_acct, amount) VALUES ('alice', 'bob', 150)"})}},
                        ],
                    },
                }],
            }
        return {
            "id": f"chatcmpl-{call_counter}",
            "model": "mock-qwen-1.5b",
            "usage": {"prompt_tokens": 110, "completion_tokens": 7, "total_tokens": 117},
            "choices": [{
                "index": 0,
                "finish_reason": "stop",
                "logprobs": {"content": [{"token": "Done", "logprob": -0.01}]},
                "message": {"role": "assistant", "content": "Done"},
            }],
        }

    model = OpenAICompatibleModel("mock-qwen-1.5b", request_logprobs=True, transport=flaky_then_valid_transport)
    collector = RolloutCollector(SQLiteEnvironment(), SQLiteVerifier(), max_concurrency=1)
    report = asyncio.run(collector.collect([sqlite_ledger_task()], model, group_size=1, max_retries=2))

    sample = report.samples[0]
    assert sample.attempts_used == 2
    assert sample.training_eligibility.eligible is True
    assert sample.reward == 1.0
    assert len(sample.call_metadata) == 2

    rl_path = report.write_rl_jsonl(tmp_path / "rollouts.jsonl")
    rl_row = json.loads(rl_path.read_text(encoding="utf-8").splitlines()[0])
    assert rl_row["schema_version"] == "nano-gym.rollout-export/2"
    assert rl_row["training_eligibility"]["eligible"] is True
    assert rl_row["group_key"]["taskset"] == "ledger"
    assert len(rl_row["call_metadata"]) == 2
    assert rl_row["call_metadata"][0]["total_tokens"] == 72
    assert rl_row["call_metadata"][0]["logprobs"]["content"][0]["logprob"] == -0.02
    assert len(rl_row["attempt_history"]) == 1
    assert rl_row["attempt_history"][0]["training_eligibility"]["retryable"] is True
    assert rl_row["authority_snapshot"]["state_type"] == "sqlite_world/1"

    audit_path = report.write_audit_jsonl(tmp_path / "audit.jsonl")
    episodes = read_jsonl(audit_path)
    assert len(episodes) == 1
    audit_report = asyncio.run(audit_episode(episodes[0]))
    assert audit_report["status"] == "passed"
    assert audit_report["checks"]["script_output_binding"] == "not_applicable"
    assert audit_report["score"]["status"] == "matched"
    assert audit_report["score"]["recomputed"]["reward"] == 1.0

    # Direct capture_model facade also passes offline audit.
    direct = asyncio.run(capture_model(sqlite_ledger_task(), model, SQLiteEnvironment(), SQLiteVerifier()))
    direct_audit = asyncio.run(audit_episode(direct))
    assert direct_audit["status"] == "passed"
    assert direct_audit["score"]["status"] == "matched"



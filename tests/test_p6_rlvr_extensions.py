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

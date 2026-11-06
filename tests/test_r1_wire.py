"""Windows-compatible tests of the experiment's evidence boundary, no NeMo install."""
import asyncio
import json

import pytest

from experiments.r1_wire import WireLedger, WireObserver


def test_terminal_response_is_recorded_before_caller_and_middleware_teardown(tmp_path):
    async def run():
        ledger = WireLedger(tmp_path, lambda: "case-1")
        terminal, release_tail = asyncio.Event(), asyncio.Event()
        incoming = {"type": "http.request", "body": b'{"arguments":"{invalid"}', "more_body": False}
        forwarded = []

        async def receive():
            return incoming

        async def send(message):
            forwarded.append(message)
            if message["type"] == "http.response.body":
                assert len(ledger.records) == 1
                assert ledger.records[0]["response"] == {"ok": True}
                assert ledger.records[0]["asgi_finished"] is False
                terminal.set()

        async def app(scope, read, write):
            assert await read() is incoming
            await write({"type": "http.response.start", "status": 200, "headers": []})
            await write({"type": "http.response.body", "body": b'{"ok":true}', "more_body": False})
            await release_tail.wait()

        task = asyncio.create_task(WireObserver(app, "model", ledger)(
            {"type": "http", "path": "/original/path", "method": "POST"}, receive, send))
        await asyncio.wait_for(terminal.wait(), 1)
        assert not task.done()
        assert ledger.records[0]["request"]["arguments"] == "{invalid"
        release_tail.set()
        await task
        assert len(ledger.records) == 1 and ledger.records[0]["asgi_finished"] is True
        assert forwarded[-1]["body"] == b'{"ok":true}'
        saved = json.loads(next(tmp_path.glob("*.json")).read_text())
        assert saved == ledger.records[0]
    asyncio.run(run())


def test_late_app_error_is_preserved_without_duplicate_request_or_swallowing(tmp_path):
    async def app(scope, read, write):
        await write({"type": "http.response.start", "status": 200, "headers": []})
        await write({"type": "http.response.body", "body": b'{}'})
        raise RuntimeError("tail failed")

    async def no_op(*args):
        return {"type": "http.request", "body": b""}

    ledger = WireLedger(tmp_path, lambda: "case-2")
    with pytest.raises(RuntimeError, match="tail failed"):
        asyncio.run(WireObserver(app, "agent", ledger)(
            {"type": "http", "path": "/run", "method": "POST"}, no_op, no_op))
    assert len(ledger.records) == 1
    assert ledger.records[0]["error"] == "RuntimeError: tail failed"
    assert ledger.records[0]["asgi_finished"] is True

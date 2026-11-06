"""Passive ASGI wire evidence; publish terminal frames before the caller advances."""
import json
from pathlib import Path
from typing import Callable


class WireLedger:
    def __init__(self, root: Path, current_case: Callable[[], str | None]):
        self.root = root
        self.current_case = current_case
        self.records: list[dict] = []

    def persist(self, event: dict) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / f"{event['wire_id']:04d}-{event['server']}.json"
        path.write_text(json.dumps(event, ensure_ascii=True, allow_nan=False, indent=2) + "\n", encoding="utf-8")


class WireObserver:
    def __init__(self, app, name: str, ledger: WireLedger):
        self.app, self.name, self.ledger = app, name, ledger

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        case, path = self.ledger.current_case(), scope["path"]
        requests, responses = [], []
        status, headers, error, event = None, [], None, None

        def decode(parts):
            raw = b"".join(parts)
            try:
                return json.loads(raw) if raw else None
            except (ValueError, UnicodeError):
                return {"raw_utf8": raw.decode(errors="replace")}

        def emit(finished):
            nonlocal event
            if event is None:
                event = {"wire_id": len(self.ledger.records) + 1}
                self.ledger.records.append(event)
            event.update(case=case, server=self.name, path=path, method=scope["method"],
                         request=decode(requests), response=decode(responses), status=status,
                         response_headers=headers, error=error, asgi_finished=finished)
            self.ledger.persist(event)

        async def read():
            message = await receive()
            if message["type"] == "http.request":
                requests.append(message.get("body", b""))
            return message

        async def write(message):
            nonlocal status, headers
            if message["type"] == "http.response.start":
                status = message["status"]
                headers = [(k.decode(), v.decode()) for k, v in message.get("headers", [])
                           if k.lower() in (b"content-type", b"set-cookie")]
            elif message["type"] == "http.response.body":
                responses.append(message.get("body", b""))
                if not message.get("more_body", False):
                    emit(False)
            await send(message)

        try:
            await self.app(scope, read, write)
        except BaseException as exc:
            error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            emit(True)

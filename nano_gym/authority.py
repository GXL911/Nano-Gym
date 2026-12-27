"""Built-in state codecs and their offline scorers."""
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass, fields
import json
import sqlite3
from typing import Any

from nano_gym.contracts import EpisodeKey, VerificationResult
from nano_gym.environments.order_fulfillment import OrderVerifier, OrderWorld
from nano_gym.environments.simple_tool_call import WeatherReceipt, WeatherVerifier, WeatherWorld
from nano_gym.environments.sqlite_sandbox import SQLiteVerifier, SQLiteWorld


def _dump_sqlite_world(state: SQLiteWorld) -> dict[str, Any]:
    snap = state.snapshot()
    return {
        "key": asdict(state.key),
        "accounts": snap["accounts"],
        "transfers": snap["transfers"],
        "query_log": list(state.query_log),
        "closed": state.closed,
    }


def _restore_sqlite_world(data: dict[str, Any]) -> SQLiteWorld:
    expected_keys = {"key", "accounts", "transfers", "query_log", "closed"}
    if set(data) != expected_keys:
        raise ValueError("sqlite snapshot fields do not match the codec")
    conn = sqlite3.connect(":memory:")
    conn.executescript(
        """
        CREATE TABLE accounts (
            name TEXT PRIMARY KEY,
            balance INTEGER NOT NULL CHECK(balance >= 0)
        );
        CREATE TABLE transfers (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            from_acct TEXT NOT NULL,
            to_acct TEXT NOT NULL,
            amount INTEGER NOT NULL CHECK(amount > 0)
        );
        """
    )
    for name, balance in data["accounts"].items():
        conn.execute("INSERT INTO accounts (name, balance) VALUES (?, ?)", (name, balance))
    for row in data["transfers"]:
        conn.execute(
            "INSERT INTO transfers (from_acct, to_acct, amount) VALUES (?, ?, ?)",
            (row["from_acct"], row["to_acct"], row["amount"]),
        )
    conn.commit()
    return SQLiteWorld(
        key=EpisodeKey(**data["key"]),
        conn=conn,
        query_log=list(data["query_log"]),
        closed=bool(data["closed"]),
    )


@dataclass(frozen=True)
class AuthorityCodec:
    environment_name: str
    world_type: type
    verifier_type: type
    verifier_id: str
    verifier_method: Callable[..., Awaitable[VerificationResult]]
    dumper: Callable[[Any], dict[str, Any]] | None = None
    restorer: Callable[[dict[str, Any]], Any] | None = None

    def dump(self, state: Any) -> dict[str, Any]:
        raw = self.dumper(state) if self.dumper is not None else asdict(state)
        return json.loads(json.dumps(raw, allow_nan=False))

    def restore(self, data: dict):
        if self.restorer is not None:
            return self.restorer(data)
        if set(data) != {field.name for field in fields(self.world_type)}:
            raise ValueError("snapshot state fields do not match the codec")
        data = dict(data, key=EpisodeKey(**data["key"]))
        if self.world_type is WeatherWorld:
            if not isinstance(data["_receipts"], list):
                raise ValueError("weather receipts must be an array")
            data["_receipts"] = [WeatherReceipt(**item) for item in data["_receipts"]]
        return self.world_type(**data)

    def identify_verifier(self, verifier) -> str | None:
        if type(verifier) is self.verifier_type:
            method = verifier.verify
            if (getattr(method, "__self__", None) is verifier
                    and getattr(method, "__func__", None) is self.verifier_method):
                return self.verifier_id
        return None


AUTHORITY_CODECS = {
    "order_world/1": AuthorityCodec(
        "order_fulfillment", OrderWorld, OrderVerifier, "nano-gym/order-state/1", OrderVerifier.verify,
    ),
    "weather_world/1": AuthorityCodec(
        "simple_tool_call", WeatherWorld, WeatherVerifier, "nano-gym/weather-execution/1", WeatherVerifier.verify,
    ),
    "sqlite_world/1": AuthorityCodec(
        "sqlite_ledger",
        SQLiteWorld,
        SQLiteVerifier,
        "nano-gym/sqlite-ledger/1",
        SQLiteVerifier.verify,
        dumper=_dump_sqlite_world,
        restorer=_restore_sqlite_world,
    ),
}

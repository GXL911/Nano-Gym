"""Per-episode in-memory SQLite environment with authoritative DB verification.

Uses Python's built-in sqlite3 (:memory:) so every episode runs against a real
isolated SQL engine with zero external dependencies. The Verifier queries the
authoritative database state directly rather than trusting the model's final text.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
import sqlite3
from typing import Any

from nano_gym.contracts import EpisodeKey, PrivateSpec, PublicTask, Task, VerificationResult
from nano_gym.environment import ToolBusinessError


_FORBIDDEN_SQL = re.compile(r"\b(ATTACH|DETACH|PRAGMA|VACUUM|DROP)\b", re.IGNORECASE)


@dataclass
class SQLiteWorld:
    key: EpisodeKey
    conn: sqlite3.Connection
    query_log: list[str] = field(default_factory=list)
    closed: bool = False

    def snapshot(self) -> dict[str, Any]:
        accounts = {
            row[0]: row[1]
            for row in self.conn.execute("SELECT name, balance FROM accounts ORDER BY name")
        }
        transfers = [
            {"from_acct": r[0], "to_acct": r[1], "amount": r[2]}
            for r in self.conn.execute("SELECT from_acct, to_acct, amount FROM transfers ORDER BY id")
        ]
        return {
            "accounts": accounts,
            "transfers": transfers,
            "total_balance": sum(accounts.values()),
            "query_count": len(self.query_log),
        }


class SQLiteEnvironment:
    """Real in-memory SQLite ledger environment (isolated per episode)."""

    name = "sqlite_ledger"

    async def seed(self, key: EpisodeKey, public: PublicTask) -> SQLiteWorld:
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
            INSERT INTO accounts (name, balance) VALUES ('alice', 500), ('bob', 200);
            """
        )
        conn.commit()
        return SQLiteWorld(key=key, conn=conn)

    def tool_schemas(self, state: SQLiteWorld) -> list[dict[str, Any]]:
        self._require_open(state)
        return [{
            "name": "execute_sql",
            "description": (
                "Execute a single SQL statement against the episode's SQLite ledger "
                "(tables: accounts(name, balance), transfers(id, from_acct, to_acct, amount))."
            ),
            "parameters": {
                "type": "object",
                "properties": {"sql": {"type": "string"}},
                "required": ["sql"],
                "additionalProperties": False,
            },
        }]

    async def execute(self, state: SQLiteWorld, name: str, args: dict[str, Any]) -> object:
        self._require_open(state)
        if name != "execute_sql":
            raise ToolBusinessError("unknown_tool")
        sql = args["sql"].strip()
        if not sql:
            raise ToolBusinessError("empty_sql")
        if _FORBIDDEN_SQL.search(sql):
            raise ToolBusinessError("forbidden_sql_keyword")
        # Enforce single-statement execution for clear per-call auditing.
        trimmed = sql[:-1].strip() if sql.endswith(";") else sql
        if ";" in trimmed:
            raise ToolBusinessError("multi_statement_not_allowed")

        try:
            cur = state.conn.execute(trimmed)
            state.conn.commit()
        except sqlite3.Error as exc:
            state.conn.rollback()
            raise ToolBusinessError(f"sql_error: {exc}") from exc

        state.query_log.append(trimmed)
        if cur.description is not None:
            columns = [col[0] for col in cur.description]
            rows = [list(row) for row in cur.fetchall()]
            return {"columns": columns, "rows": rows, "rowcount": len(rows)}
        return {"rowcount": cur.rowcount}

    async def close(self, key: EpisodeKey, state: SQLiteWorld) -> None:
        if state.key != key:
            raise ValueError("cannot close a different Episode's state")
        if not state.closed:
            state.conn.close()
            state.closed = True

    @staticmethod
    def _require_open(state: SQLiteWorld) -> None:
        if state.closed:
            raise RuntimeError("environment_closed")


class SQLiteVerifier:
    """Scores the episode strictly from authoritative SQLite table state."""

    async def verify(
        self,
        public: PublicTask,
        private: PrivateSpec,
        state: object,
        trace: dict[str, Any] | None = None,
    ) -> VerificationResult:
        if not isinstance(state, SQLiteWorld) or state.closed:
            raise ValueError("authoritative SQLite state unavailable")
        if private.scoring_rule != "sqlite_ledger_v1":
            raise ValueError("unsupported sqlite scoring rule")

        actual = state.snapshot()
        expected = private.expected_final_state
        expected_accounts = expected["accounts"]
        expected_transfers = expected["transfers"]
        expected_total = expected["total_balance"]

        components = {
            "accounts_match": float(actual["accounts"] == expected_accounts),
            "transfers_logged": float(actual["transfers"] == expected_transfers),
            "balance_conservation": float(actual["total_balance"] == expected_total),
        }
        return VerificationResult(float(all(components.values())), True, False, components)


def sqlite_ledger_task(key: EpisodeKey | None = None) -> Task:
    key = key or EpisodeKey("sqlite-demo", "ledger", "T-transfer-150", "r0")
    return Task(
        key=key,
        public=PublicTask(
            prompt=(
                "Transfer 150 from alice to bob in the SQLite ledger: "
                "update both rows in accounts and insert a matching audit row into transfers."
            ),
            tools_allowed=("execute_sql",),
        ),
        private=PrivateSpec(
            expected_final_state={
                "accounts": {"alice": 350, "bob": 350},
                "transfers": [{"from_acct": "alice", "to_acct": "bob", "amount": 150}],
                "total_balance": 700,
            },
            scoring_rule="sqlite_ledger_v1",
        ),
        environment_name="sqlite_ledger",
        task_version="1",
    )

"""In-memory facts. Append snapshots; readers never receive journal-owned data."""
from copy import deepcopy
from dataclasses import asdict, dataclass
import json
from typing import Any

from nano_gym.contracts import EpisodeKey


def episode_identity(key: EpisodeKey) -> str:
    return "episode:" + json.dumps(
        [key.run_id, key.taskset, key.task_id, key.rollout_id, key.attempt],
        ensure_ascii=True, separators=(",", ":"),
    )


@dataclass(frozen=True)
class Event:
    event_id: str
    episode_id: str
    seq: int
    kind: str
    source: str
    invocation_id: str | None
    model_call_id: str | None
    tool_call_id: str | None
    payload: dict[str, Any]


class EventJournal:
    def __init__(self, key: EpisodeKey):
        self.episode_id = episode_identity(key)
        self._events: list[Event] = []

    def append(
        self, kind: str, source: str, payload: dict[str, Any], *,
        invocation_id: str | None = None, model_call_id: str | None = None,
        tool_call_id: str | None = None,
    ) -> None:
        if not all(isinstance(value, str) and value.strip() for value in (kind, source)):
            raise ValueError("event kind/source must be nonblank strings")
        for value in (invocation_id, model_call_id, tool_call_id):
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError("correlation IDs must be nonblank strings or None")
        if not isinstance(payload, dict):
            raise ValueError("event payload must be an object")
        snapshot = json.loads(json.dumps(payload, allow_nan=False))
        seq = len(self._events) + 1
        self._events.append(Event(
            f"{self.episode_id}#e{seq}", self.episode_id, seq, kind, source,
            invocation_id, model_call_id, tool_call_id, snapshot,
        ))

    def snapshot(self) -> tuple[Event, ...]:
        return tuple(deepcopy(self._events))

    def __len__(self) -> int:
        return len(self._events)

    def to_dicts(self) -> list[dict[str, Any]]:
        return [asdict(event) for event in self.snapshot()]

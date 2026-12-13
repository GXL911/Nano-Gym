"""Strict, versioned end-of-Episode JSONL; no replay or crash-recovery claim."""
from dataclasses import asdict, dataclass, fields
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from nano_gym.authority import AUTHORITY_CODECS
from nano_gym.contracts import (
    EpisodeKey, EpisodeFailure, EpisodeRecord, ExecutionSummary, ModelDecision,
    PrivateSpec, PublicTask, Task, ToolCall, VerificationResult,
)
from nano_gym.events import Event, episode_identity
from nano_gym.model import ScriptedStep

LEGACY_SCHEMA_VERSION = "nano-gym.episode/1"
SCHEMA_VERSION = "nano-gym.episode/2"
IMPLEMENTATION_VERSION = "0.1-p5"


class StorageError(ValueError):
    pass


@dataclass(frozen=True)
class ScriptSpec:
    name: str
    version: str
    steps: tuple[ScriptedStep, ...]


@dataclass(frozen=True)
class Provenance:
    package_version: str
    implementation_version: str
    source_sha256: str
    code_revision: str | None


@dataclass(frozen=True)
class VerificationSnapshot:
    status: str  # available / unavailable / not_reached
    state_type: str | None = None
    data: dict[str, Any] | None = None
    trace: dict[str, Any] | None = None
    reason: str | None = None
    verifier_id: str | None = None


@dataclass(frozen=True)
class StoredEpisode:
    task: Task
    script: ScriptSpec
    provenance: Provenance
    record: EpisodeRecord
    journal: tuple[Event, ...]
    authority: VerificationSnapshot
    schema_version: str = SCHEMA_VERSION


def source_fingerprint() -> str:
    """Content identity of shipped Python sources; independent of checkout path/CRLF."""
    digest = hashlib.sha256()
    root = Path(__file__).parent
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode("utf-8") + b"\0")
        digest.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return digest.hexdigest()


def current_provenance(code_revision: str | None = None) -> Provenance:
    from importlib.metadata import version
    return Provenance(version("nano-gym-edu"), IMPLEMENTATION_VERSION, source_fingerprint(), code_revision)


def _object(value: Any, names: set[str], label: str) -> dict:
    if type(value) is not dict or set(value) != names:
        raise StorageError(f"{label}: expected exactly {sorted(names)}")
    return value


def _shape(value: Any, cls: type, label: str) -> dict:
    return _object(value, {field.name for field in fields(cls)}, label)


def _text(value: Any, label: str, *, optional: bool = False) -> Any:
    if optional and value is None:
        return None
    if type(value) is not str or not value.strip():
        raise StorageError(f"{label}: expected a nonblank string")
    return value


def _array(value: Any, label: str) -> list:
    if type(value) is not list:
        raise StorageError(f"{label}: expected an array")
    return value


def _json(value: Any) -> None:
    if value is None or type(value) in (str, bool, int):
        return
    if type(value) is float and math.isfinite(value):
        return
    if type(value) in (list, tuple):
        for item in value:
            _json(item)
        return
    if type(value) is dict and all(type(key) is str for key in value):
        for item in value.values():
            _json(item)
        return
    raise StorageError("only finite JSON values and string object keys are supported")


def _key(value: Any) -> EpisodeKey:
    return EpisodeKey(**_shape(value, EpisodeKey, "identity"))


def _failure(value: Any) -> EpisodeFailure | None:
    return None if value is None else EpisodeFailure(**_shape(value, EpisodeFailure, "failure"))


def _verification(value: Any) -> VerificationResult | None:
    return None if value is None else VerificationResult(**_shape(value, VerificationResult, "verification"))


def _decision(value: Any) -> ModelDecision:
    value = _shape(value, ModelDecision, "decision")
    calls = tuple(ToolCall(**_shape(call, ToolCall, "tool call")) for call in _array(value["tool_calls"], "tool_calls"))
    return ModelDecision(value["model_call_id"], calls, value["final_text"])


def _decode(value: Any) -> StoredEpisode:
    value = _shape(value, StoredEpisode, "envelope")
    schema_version = value["schema_version"]
    if schema_version not in (LEGACY_SCHEMA_VERSION, SCHEMA_VERSION):
        raise StorageError(f"unsupported schema_version: {schema_version!r}")
    task = _shape(value["task"], Task, "task")
    public = _shape(task["public"], PublicTask, "public")
    allowed = tuple(_text(item, "allowed tool") for item in _array(public["tools_allowed"], "tools_allowed"))
    public = PublicTask(_text(public["prompt"], "prompt"), allowed)
    private = _shape(task["private"], PrivateSpec, "private")
    if type(private["expected_final_state"]) is not dict:
        raise StorageError("expected_final_state must be an object")
    private = PrivateSpec(private["expected_final_state"], _text(private["scoring_rule"], "scoring_rule"))
    task = Task(_key(task["key"]), public, private,
                _text(task["environment_name"], "environment_name"), _text(task["task_version"], "task_version"))
    script = _shape(value["script"], ScriptSpec, "script")
    steps = []
    for item in _array(script["steps"], "steps"):
        item = _shape(item, ScriptedStep, "step")
        required = tuple(_text(x, "requires_tool_results") for x in _array(item["requires_tool_results"], "requires_tool_results"))
        steps.append(ScriptedStep(_decision(item["decision"]), required))
    script = ScriptSpec(_text(script["name"], "script name"), _text(script["version"], "script version"), tuple(steps))
    provenance = _shape(value["provenance"], Provenance, "provenance")
    for name in provenance:
        _text(provenance[name], name, optional=name == "code_revision")
    fingerprint = provenance["source_sha256"]
    if len(fingerprint) != 64 or any(char not in "0123456789abcdef" for char in fingerprint):
        raise StorageError("source_sha256 must be 64 lowercase hex digits")
    provenance = Provenance(**provenance)
    record = _shape(value["record"], EpisodeRecord, "record")
    record = EpisodeRecord(
        _key(record["identity"]), ExecutionSummary(**_shape(record["execution"], ExecutionSummary, "execution")),
        _verification(record["verification"]), _failure(record["failure"]),
        tuple(_failure(item) for item in _array(record["cleanup_failures"], "cleanup_failures")),
        record["trajectory"], record["evidence_health"],
    )
    journal = []
    for item in _array(value["journal"], "journal"):
        item = _shape(item, Event, "event")
        for name in ("event_id", "episode_id", "kind", "source"):
            _text(item[name], name)
        for name in ("invocation_id", "model_call_id", "tool_call_id"):
            _text(item[name], name, optional=True)
        if type(item["seq"]) is not int or item["seq"] < 1 or type(item["payload"]) is not dict:
            raise StorageError("event needs a positive integer seq and object payload")
        journal.append(Event(**item))
    authority_fields = {field.name for field in fields(VerificationSnapshot)}
    if schema_version == LEGACY_SCHEMA_VERSION:
        authority_fields.remove("verifier_id")
    authority = _object(value["authority"], authority_fields, "authority")
    status = authority["status"]
    if status not in ("available", "unavailable", "not_reached"):
        raise StorageError("invalid authority status")
    if authority["trace"] is not None and type(authority["trace"]) is not dict:
        raise StorageError("authority trace must be an object or null")
    if status == "available":
        state_type = authority["state_type"]
        if (not isinstance(state_type, str) or state_type not in AUTHORITY_CODECS
                or type(authority["data"]) is not dict or authority["reason"] is not None):
            raise StorageError("available authority needs a known state type, data object and no reason")
        _text(authority.get("verifier_id"), "authority verifier_id", optional=True)
    else:
        if authority["state_type"] is not None or authority["data"] is not None or authority.get("verifier_id") is not None:
            raise StorageError("unavailable authority must not carry state or a verifier identity")
        _text(authority["reason"], "authority reason", optional=status == "not_reached")
        if status == "not_reached" and authority["trace"] is not None:
            raise StorageError("not_reached authority must not carry a verification trace")
    return StoredEpisode(task, script, provenance, record, tuple(journal), VerificationSnapshot(**authority), schema_version)


def _unique_object(pairs: list[tuple[str, Any]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise StorageError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def loads_episode(text: str) -> StoredEpisode:
    try:
        value = json.loads(text, object_pairs_hook=_unique_object,
                           parse_constant=lambda name: (_ for _ in ()).throw(StorageError(f"non-finite JSON constant: {name}")))
        _json(value)
        return _decode(value)
    except (ValueError, TypeError, KeyError, OverflowError, RecursionError) as exc:
        raise StorageError(str(exc)) from exc


def dumps_episode(episode: StoredEpisode) -> str:
    try:
        value = asdict(episode)
        if episode.schema_version == LEGACY_SCHEMA_VERSION:
            if value["authority"].pop("verifier_id") is not None:
                raise StorageError("schema version 1 cannot carry a verifier identity")
        _json(value)
        text = json.dumps(value, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
        loads_episode(text)  # Re-run nested constructors even after caller-owned data changed.
        return text
    except (ValueError, TypeError, OverflowError, RecursionError) as exc:
        raise StorageError(str(exc)) from exc


def read_jsonl(path: str | Path) -> tuple[StoredEpisode, ...]:
    path = Path(path)
    result, seen = [], set()
    try:
        with path.open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                try:
                    if not line.strip():
                        raise StorageError("blank JSONL row")
                    episode = loads_episode(line)
                    eid = episode_identity(episode.record.identity)
                    if eid in seen:
                        raise StorageError("duplicate full Episode identity")
                    seen.add(eid)
                    result.append(episode)
                except StorageError as exc:
                    raise StorageError(f"{path}:{number}: {exc}") from exc
    except UnicodeError as exc:
        raise StorageError(f"{path}: invalid UTF-8: {exc}") from exc
    return tuple(result)


def append_jsonl(path: str | Path, episode: StoredEpisode) -> None:
    """Single-writer append. Validate existing rows; never silently repair a file."""
    text = dumps_episode(episode)
    path = Path(path)
    existing = read_jsonl(path) if path.exists() else ()
    if episode.record.identity in {item.record.identity for item in existing}:
        raise StorageError("duplicate full Episode identity")
    separator = ""
    if path.exists() and path.stat().st_size:
        with path.open("rb") as stream:
            stream.seek(-1, 2)
            separator = "" if stream.read(1) == b"\n" else "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(separator + text + "\n")

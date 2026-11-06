"""Offline checks of saved sources, views, outcomes and scoring-time authority.

Agreement is an internal consistency claim, not authenticity or proof that a
saved snapshot came from the physical world. No saved field is overwritten.
"""
from dataclasses import asdict, fields
import json

from nano_gym.contracts import EpisodeKey
from nano_gym.environments.order_fulfillment import OrderWorld, OrderVerifier
from nano_gym.environments.simple_tool_call import WeatherWorld, WeatherReceipt, WeatherVerifier
from nano_gym.events import episode_identity
from nano_gym.health import HealthChecker
from nano_gym.storage import IMPLEMENTATION_VERSION, StoredEpisode, source_fingerprint
from nano_gym.trajectory import TrajectoryProjector


def _same(left, right):
    return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(right, sort_keys=True, allow_nan=False)


def _restore(snapshot):
    cls = {"order_world/1": OrderWorld, "weather_world/1": WeatherWorld}[snapshot.state_type]
    data = dict(snapshot.data)
    if set(data) != {field.name for field in fields(cls)}:
        raise ValueError("snapshot state fields do not match the codec")
    data["key"] = EpisodeKey(**data["key"])
    if cls is WeatherWorld and isinstance(data["_receipts"], list):
        data["_receipts"] = [WeatherReceipt(**item) for item in data["_receipts"]]
    return cls(**data)


async def audit_episode(episode: StoredEpisode) -> dict:
    record, task, events, snapshot = episode.record, episode.task, episode.journal, episode.authority
    eid = episode_identity(record.identity)
    checks = {}

    def check(name, condition):
        checks[name] = "passed" if condition else "failed"

    check("identity", record.identity == task.key and all(event.episode_id == eid for event in events))
    starts = [event for event in events if event.kind == "episode_start"]
    check("task_public_binding", len(starts) == 1 and _same(starts[0].payload.get("identity"), asdict(task.key))
          and _same(starts[0].payload.get("public"), json.loads(json.dumps(asdict(task.public)))))
    seals = [event for event in events if event.kind == "episode_end"]
    outcome = {name: asdict(record)[name] for name in ("execution", "verification", "failure", "cleanup_failures")}
    check("record_outcome_binding", len(seals) == 1 and all(
        _same(seals[0].payload.get(name), value) for name, value in outcome.items()
    ))
    outputs = [event for event in events if event.kind == "model_output"]
    decisions = [event.payload.get("decision") for event in outputs]
    declared = [asdict(step.decision) for step in episode.script.steps]
    check("script_output_binding", len(decisions) <= len(declared) and _same(decisions, declared[:len(decisions)]))
    feedback_ok = len(outputs) <= len(episode.script.steps)
    for output, step in zip(outputs, episode.script.steps):
        parents = [event for event in events if event.kind == "model_call"
                   and event.invocation_id == output.invocation_id and event.episode_id == output.episode_id]
        history = parents[0].payload.get("history") if len(parents) == 1 else None
        if not isinstance(history, list):
            feedback_ok = False
            continue
        observed = {item.get("tool_call_id") for item in history
                    if isinstance(item, dict) and item.get("role") == "tool" and isinstance(item.get("tool_call_id"), str)}
        feedback_ok &= set(step.requires_tool_results) <= observed
    check("script_feedback_binding", feedback_ok)
    if snapshot.status == "available":
        expected_environment = {"order_world/1": "order_fulfillment", "weather_world/1": "simple_tool_call"}.get(snapshot.state_type)
        check("authority_identity", _same(snapshot.data.get("key"), asdict(record.identity))
              and task.environment_name == expected_environment)
    current_source = (episode.provenance.implementation_version == IMPLEMENTATION_VERSION
                      and episode.provenance.source_sha256 == source_fingerprint())
    checks["implementation_identity"] = "passed" if current_source else "unobserved"
    health = HealthChecker().check(events, record.trajectory)
    check("saved_health_binding", _same(health, record.evidence_health))
    checks["evidence"] = {"healthy": "passed", "unhealthy": "failed", "unobserved": "unobserved"}[health["verdict"]]
    try:
        rebuilt = TrajectoryProjector().project(events, eid)
        check("projection_rebuild", _same(rebuilt, record.trajectory))
    except Exception:
        checks["projection_rebuild"] = "failed"
    verification_starts = [index for index, event in enumerate(events) if event.kind == "verify_started"]
    if snapshot.status != "not_reached":
        try:
            prefix = events[:verification_starts[0] + 1] if len(verification_starts) == 1 else ()
            expected_trace = TrajectoryProjector().project(prefix, eid)
            check("verification_input_binding", len(verification_starts) == 1 and _same(snapshot.trace, expected_trace))
        except Exception:
            checks["verification_input_binding"] = "failed"
    elif verification_starts:
        checks["verification_input_binding"] = "failed"

    score = {"status": "unobserved", "reason": None, "recomputed": None}
    if record.verification is None:
        score.update(status="not_applicable", reason="Episode failure has no verification result")
    elif not record.verification.measurement_valid:
        score["reason"] = "original measurement was masked; offline audit does not replace it"
    elif not current_source:
        score["reason"] = "implementation identity differs; do not silently apply a different scorer"
    elif snapshot.status != "available":
        score["reason"] = snapshot.reason or "verification-time authority was not captured"
    elif checks.get("authority_identity") == "failed":
        score["reason"] = "saved authority identity contradicts the Episode; do not apply its state"
    else:
        try:
            state = _restore(snapshot)
            verifier = OrderVerifier() if isinstance(state, OrderWorld) else WeatherVerifier()
            regraded = await verifier.verify(task.public, task.private, state, snapshot.trace)
            score.update(status="matched" if _same(asdict(regraded), asdict(record.verification)) else "mismatch",
                         recomputed=asdict(regraded))
        except Exception as exc:
            score["reason"] = f"saved authority could not be regraded: {type(exc).__name__}: {exc}"
    checks["score"] = {"matched": "passed", "not_applicable": "passed", "mismatch": "failed", "unobserved": "unobserved"}[score["status"]]
    status = "failed" if "failed" in checks.values() else "unobserved" if "unobserved" in checks.values() else "passed"
    return {"episode_id": eid, "status": status, "checks": checks, "score": score, "evidence_health": health}

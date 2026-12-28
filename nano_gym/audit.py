"""Offline checks of saved sources, views, outcomes and scoring-time authority.

Agreement is an internal consistency claim, not authenticity or proof that a
saved snapshot came from the physical world. No saved field is overwritten.
"""
from dataclasses import asdict
import json

from nano_gym.authority import AUTHORITY_CODECS
from nano_gym.events import episode_identity
from nano_gym.health import HealthChecker
from nano_gym.storage import IMPLEMENTATION_VERSION, StoredEpisode, source_fingerprint
from nano_gym.trajectory import TrajectoryProjector


def _same(left, right):
    return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(right, sort_keys=True, allow_nan=False)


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
    is_live_capture = (
        episode.script.name == "__live_model__"
        and episode.script.version == "live"
        and len(episode.script.steps) == 0
    )
    if is_live_capture:
        checks["script_output_binding"] = "not_applicable"
        checks["script_feedback_binding"] = "not_applicable"
    else:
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
    codec = AUTHORITY_CODECS.get(snapshot.state_type)
    if snapshot.status == "available":
        check("authority_identity", codec is not None and _same(snapshot.data.get("key"), asdict(record.identity))
              and task.environment_name == codec.environment_name)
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
    elif codec is None or checks.get("authority_identity") == "failed":
        score["reason"] = "saved authority identity contradicts the Episode; do not apply its state"
    elif snapshot.verifier_id != codec.verifier_id:
        score["reason"] = "the original verifier is not identified as a supported offline scorer"
    else:
        state = None
        try:
            state = codec.restore(snapshot.data)
            verifier = codec.verifier_type()
            regraded = await codec.verifier_method(verifier, task.public, task.private, state, snapshot.trace)
            score.update(status="matched" if _same(asdict(regraded), asdict(record.verification)) else "mismatch",
                         recomputed=asdict(regraded))
        except Exception as exc:
            score["reason"] = f"saved authority could not be regraded: {type(exc).__name__}: {exc}"
        finally:
            conn = getattr(state, "conn", None)
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
    checks["score"] = {"matched": "passed", "not_applicable": "passed", "mismatch": "failed", "unobserved": "unobserved"}[score["status"]]
    status = "failed" if "failed" in checks.values() else "unobserved" if "unobserved" in checks.values() else "passed"
    return {"episode_id": eid, "status": status, "checks": checks, "score": score, "evidence_health": health}

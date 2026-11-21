"""Independent audit of recorded facts against a derived trajectory.

No projector helper is used here. Nano-Gym's checks cover projection integrity;
they are deliberately narrower than NeMo Gym's policy-model health catalog.
"""
from collections import Counter
import json
from typing import Any, Sequence

from nano_gym.events import Event


class HealthChecker:
    enabled_checks = ("journal_integrity", "projection_coverage", "correlation", "lifecycle")

    def check(self, events: Sequence[Event], trajectory: dict[str, Any] | None) -> dict[str, Any]:
        try:
            return self._check(events, trajectory)
        except Exception as exc:
            return {
                "verdict": "unhealthy",
                "findings": [{"code": "check_execution_error", "error_type": type(exc).__name__}],
                "unobserved_checks": list(self.enabled_checks),
                "enabled_checks": list(self.enabled_checks),
                "scope": "recorded_events_and_projection",
            }

    def _check(self, events: Sequence[Event], trajectory: dict[str, Any] | None) -> dict[str, Any]:
        findings: list[dict[str, Any]] = []
        unobserved: set[str] = set()

        def finding(code: str, event_id: str | None = None) -> None:
            item = {"code": code, "event_id": event_id}
            if item not in findings:
                findings.append(item)

        def same(left: Any, right: Any) -> bool:
            # Python equality aliases False with 0 and True with 1; wire facts
            # must preserve the JSON type as well as the apparent value.
            return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(right, sort_keys=True, allow_nan=False)

        def report() -> dict[str, Any]:
            return {
                "verdict": "unhealthy" if findings else "unobserved" if unobserved else "healthy",
                "findings": findings, "unobserved_checks": sorted(unobserved),
                "enabled_checks": list(self.enabled_checks), "scope": "recorded_events_and_projection",
            }

        if not events:
            unobserved.update(self.enabled_checks)
            return report()
        episode_id = events[0].episode_id
        counts = Counter(event.kind for event in events)
        ids = Counter(event.event_id for event in events)
        by_id = {event.event_id: event for event in events}
        if any(value != 1 for value in ids.values()):
            finding("duplicate_event_id")
        if [event.seq for event in events] != list(range(1, len(events) + 1)):
            finding("journal_sequence_gap_or_conflict")
        # Reconstruct the History from earlier facts even if the saved Trace
        # faithfully reproduces a contradictory model_call payload.
        history: list[dict[str, Any]] | None = None
        for event in events:
            if event.episode_id != episode_id or event.event_id != f"{event.episode_id}#e{event.seq}":
                finding("journal_identity_conflict", event.event_id)
            expected_source = (
                "executor" if event.kind in ("tool_processing", "tool_dispatch", "tool_execution")
                else "harness" if event.kind.startswith(("model_", "tool_")) or event.kind == "harness_error" else "runner"
            )
            if event.source != expected_source:
                finding("event_source_conflict", event.event_id)
            if event.kind in ("model_call", "model_output", "model_error") and not event.invocation_id:
                finding("missing_model_invocation_id", event.event_id)
            if event.kind == "episode_start":
                history = [{"role": "user", "content": event.payload["public"]["prompt"]}]
            elif history is not None:
                if event.kind == "model_call" and not same(event.payload.get("history"), history):
                    finding("model_input_history_conflict", event.event_id)
                elif event.kind == "model_output":
                    history.append({"role": "assistant", **event.payload["decision"]})
                elif event.kind in ("tool_result", "tool_not_executed"):
                    history.append({"role": "tool", **event.payload})

        seals = [event for event in events if event.kind == "episode_end"]
        if not seals or not counts["episode_start"]:
            unobserved.add("lifecycle")
        if len(seals) > 1 or counts["episode_start"] > 1:
            finding("duplicate_episode_boundary")
        if seals:
            seal = seals[0]
            if seal is not events[-1] or seal.payload["event_count_before_end"] != len(events) - 1:
                finding("journal_seal_mismatch", seal.event_id)
            execution = seal.payload["execution"]
            if counts["model_call"] != execution["model_calls"] or counts["tool_processing"] != execution["tool_calls"]:
                finding("execution_count_mismatch", seal.event_id)
            if seal.payload["seeded"]:
                phases = ("seed_completed", "agent_end", "verify_started", "verify", "close_started", "close_result")
                if not all(counts[kind] == 1 for kind in phases):
                    unobserved.add("lifecycle")
                else:
                    sequence = [next(event.seq for event in events if event.kind == kind) for kind in phases]
                    if sequence != sorted(sequence):
                        finding("lifecycle_order_conflict", seal.event_id)
            elif counts["model_call"] or counts["tool_processing"]:
                finding("execution_without_seed", seal.event_id)
            if bool(counts["seed_completed"]) != seal.payload["seeded"]:
                finding("seed_lifecycle_conflict", seal.event_id)
            ended = [event for event in events if event.kind == "agent_end"]
            if ended and not same(ended[0].payload["execution"], execution):
                finding("execution_summary_conflict", seal.event_id)
            verified = [event for event in events if event.kind == "verify"]
            if verified and not same(verified[0].payload["result"], seal.payload["verification"]):
                finding("verification_evidence_conflict", seal.event_id)
            closed = [event for event in events if event.kind == "close_result"]
            if closed and (closed[0].payload["status"] in ("failed", "timeout")) != bool(seal.payload["cleanup_failures"]):
                finding("cleanup_evidence_conflict", seal.event_id)

        if trajectory is None:
            unobserved.update(("projection_coverage", "correlation"))
            return report()
        if trajectory.get("schema_version") != "0.1" or trajectory.get("episode_id") != episode_id:
            finding("trajectory_identity_or_schema_conflict")
        models, tools = trajectory["model_calls"], trajectory["tool_calls"]
        # Intentionally specified here rather than imported from the Projector.
        model_fields = {"model_call": "call", "model_output": "output", "model_error": "error"}
        tool_fields = {
            "tool_requested": "request", "tool_processing": "processing", "tool_dispatch": "dispatch",
            "tool_execution": "execution", "tool_result": "observation", "tool_not_executed": "not_executed",
        }
        known_unobserved = {"model_call_unobserved", "tool_request_unobserved", "tool_execution_unobserved"}
        for gap in trajectory["gaps"]:
            if gap["code"] in known_unobserved:
                unobserved.add(gap["code"])
            else:
                finding(gap["code"])

        for event in events:
            field = model_fields.get(event.kind) or tool_fields.get(event.kind)
            if field:
                rows = models if event.kind in model_fields else tools
                matches = [row for row in rows if row.get(field + "_event_id") == event.event_id]
                if len(matches) != 1:
                    finding("projection_missing_tool_execution" if event.kind == "tool_execution" and not matches
                            else "projection_missing_or_duplicate_event", event.event_id)
                    continue
                row = matches[0]
                if not same(row.get(field), event.payload):
                    finding("projection_payload_conflict", event.event_id)
                if row.get("episode_id") != event.episode_id or row.get("invocation_id") != event.invocation_id:
                    finding("projection_correlation_conflict", event.event_id)
                if event.model_call_id is not None and row.get("model_call_id") != event.model_call_id:
                    finding("projection_correlation_conflict", event.event_id)
                if event.kind in tool_fields and row.get("tool_call_id") != event.tool_call_id:
                    finding("projection_correlation_conflict", event.event_id)
            else:
                rows = [row for row in trajectory["lifecycle"] if row["event_id"] == event.event_id]
                if len(rows) != 1 or not same(rows[0], {
                    "event_id": event.event_id, "kind": event.kind, "source": event.source, "payload": event.payload,
                }):
                    finding("projection_lifecycle_conflict", event.event_id)

        for rows, mapping in ((models, model_fields), (tools, tool_fields)):
            for row in rows:
                backed = False
                for kind, field in mapping.items():
                    reference = row.get(field + "_event_id")
                    if reference is None:
                        continue
                    source = by_id.get(reference)
                    if source is None:
                        finding("projection_unknown_source", reference)
                    elif source.kind != kind:
                        finding("projection_source_type_conflict", reference)
                    else:
                        backed = True
                if not backed:
                    finding("projection_unbacked_record")
        for row in trajectory["lifecycle"]:
            source = by_id.get(row.get("event_id"))
            if source is None or source.kind in model_fields or source.kind in tool_fields:
                finding("projection_unbacked_record", row.get("event_id"))
        for row in trajectory["conversation"]:
            source = by_id.get(row.get("source_event_id"))
            if source is None or source.kind not in ("episode_start", "model_output", "tool_result", "tool_not_executed"):
                finding("projection_unbacked_record", row.get("source_event_id"))
        for row in models:
            expected_status = "completed" if "output" in row else "failed" if "error" in row else "unobserved"
            if row.get("status") != expected_status:
                finding("projection_status_conflict", row.get("call_event_id"))
            if "call" not in row or not ({"output", "error"} & row.keys()):
                unobserved.add("model_outcome")
            if "output" in row and "error" in row:
                finding("model_outcome_conflict")

        raw_outputs = [event for event in events if event.kind == "model_output"]
        raw_requests = [event for event in events if event.kind == "tool_requested"]
        for output in raw_outputs:
            for call in output.payload["decision"]["tool_calls"]:
                requests = [request for request in raw_requests if (
                    request.episode_id, request.invocation_id, request.model_call_id, request.tool_call_id
                ) == (output.episode_id, output.invocation_id, output.model_call_id, call["tool_call_id"])]
                if len(requests) != 1:
                    finding("model_request_evidence_conflict", output.event_id)
                elif requests[0].payload != {"tool_name": call["tool_name"], "arguments_json": call["arguments_json"]}:
                    finding("model_request_payload_conflict", requests[0].event_id)
        mids = [event.model_call_id for event in raw_outputs]
        if any(not isinstance(mid, str) or not mid.strip() for mid in mids) or len(mids) != len(set(mids)):
            finding("duplicate_or_missing_model_call_id")
        tids = [event.tool_call_id for event in raw_requests]
        if any(not isinstance(tid, str) or not tid.strip() for tid in tids) or len(tids) != len(set(tids)):
            finding("duplicate_or_missing_tool_call_id")

        for row in tools:
            request_id = row.get("request_event_id")
            request = by_id.get(request_id)
            if request is None:
                unobserved.add("tool_request")
            else:
                if not request.invocation_id or not request.model_call_id or not request.tool_call_id:
                    finding("missing_tool_identity", request_id)
                output_matches = [output for output in raw_outputs if (
                    output.episode_id, output.invocation_id, output.model_call_id
                ) == (request.episode_id, request.invocation_id, request.model_call_id)]
                declared = [call for output in output_matches for call in output.payload["decision"]["tool_calls"]]
                if not any(call["tool_call_id"] == request.tool_call_id for call in declared):
                    finding("tool_model_reference_conflict", request_id)
                if row.get("tool_name") != request.payload["tool_name"] or row.get("arguments_json") != request.payload["arguments_json"]:
                    finding("projection_request_conflict", request_id)
            outcome = row.get("execution", row.get("not_executed"))
            if outcome is None:
                unobserved.add("tool_execution")
                continue
            if "execution" in row and "not_executed" in row:
                finding("tool_execution_conflict", request_id)
            for field in ("status", "dispatch_attempted", "execution_started", "error_type", "error_message", "result"):
                if not same(row.get(field), outcome.get(field)):
                    finding("projection_outcome_conflict", request_id)
            if "execution" in row:
                if "processing" not in row or "observation" not in row:
                    unobserved.add("tool_processing_and_return")
                if "observation" in row and not same(row["observation"], row["execution"]):
                    finding("executor_observation_conflict", request_id)
                if outcome["dispatch_attempted"] and "dispatch" not in row:
                    unobserved.add("tool_dispatch")
                if not outcome["dispatch_attempted"] and "dispatch" in row:
                    finding("tool_dispatch_conflict", request_id)
            ordered_refs = [row.get(field + "_event_id") for field in (
                "request", "processing", "dispatch", "execution", "observation", "not_executed",
            )]
            seqs = [by_id[ref].seq for ref in ordered_refs if ref in by_id]
            if seqs != sorted(seqs):
                finding("tool_phase_order_conflict", request_id)

        # Conversation is a separate projection, not an ownership inference source.
        for event in events:
            if event.kind not in ("episode_start", "model_output", "tool_result", "tool_not_executed"):
                continue
            rows = [row for row in trajectory["conversation"] if row.get("source_event_id") == event.event_id]
            expected = ({"content": event.payload["public"]["prompt"]} if event.kind == "episode_start" else event.payload)
            role = "user" if event.kind == "episode_start" else "assistant" if event.kind == "model_output" else "tool"
            if len(rows) != 1 or not same(rows[0], {"source_event_id": event.event_id, "role": role, **expected}):
                finding("projection_conversation_conflict", event.event_id)
        return report()

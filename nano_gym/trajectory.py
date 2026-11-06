"""Pure projection by explicit IDs. Never repair the source Journal."""
from copy import deepcopy
from typing import Any, Sequence

from nano_gym.events import Event


class TrajectoryProjector:
    def project(self, events: Sequence[Event], episode_id: str | None = None) -> dict[str, Any]:
        trace: dict[str, Any] = {
            "schema_version": "0.1",
            "episode_id": episode_id if episode_id is not None else (events[0].episode_id if events else None),
            "model_calls": [], "tool_calls": [], "conversation": [], "lifecycle": [], "gaps": [],
        }
        models: dict[tuple, dict] = {}
        tools: dict[tuple, dict] = {}

        def gap(code: str, sources: list[str], severity: str = "unhealthy") -> None:
            trace["gaps"].append({"code": code, "source_event_ids": sources, "severity": severity})

        def attach(row: dict, field: str, event: Event) -> None:
            reference = field + "_event_id"
            if reference in row:
                gap("duplicate_evidence", [row[reference], event.event_id])
            else:
                row[reference] = event.event_id
                row[field] = deepcopy(event.payload)
            if event.model_call_id is not None:
                if row.get("model_call_id") not in (None, event.model_call_id):
                    gap("model_identity_conflict", [event.event_id])
                else:
                    row["model_call_id"] = event.model_call_id

        model_fields = {"model_call": "call", "model_output": "output", "model_error": "error"}
        tool_fields = {
            "tool_requested": "request", "tool_processing": "processing",
            "tool_dispatch": "dispatch", "tool_execution": "execution",
            "tool_result": "observation", "tool_not_executed": "not_executed",
        }
        for event in events:
            if event.episode_id != trace["episode_id"]:
                gap("episode_identity_conflict", [event.event_id])
            if event.kind in model_fields:
                key = (event.episode_id, event.invocation_id)
                row = models.setdefault(key, {
                    "episode_id": event.episode_id, "invocation_id": event.invocation_id,
                    "model_call_id": None,
                })
                attach(row, model_fields[event.kind], event)
                if not event.invocation_id:
                    gap("missing_invocation_id", [event.event_id])
            elif event.kind in tool_fields:
                key = (event.episode_id, event.invocation_id, event.tool_call_id)
                row = tools.setdefault(key, {
                    "episode_id": event.episode_id, "invocation_id": event.invocation_id,
                    "model_call_id": None, "tool_call_id": event.tool_call_id,
                })
                attach(row, tool_fields[event.kind], event)
                if not event.invocation_id or not event.tool_call_id or not event.model_call_id:
                    gap("missing_tool_identity", [event.event_id])
            else:
                trace["lifecycle"].append({
                    "event_id": event.event_id, "kind": event.kind, "source": event.source,
                    "payload": deepcopy(event.payload),
                })
            if event.kind == "episode_start":
                trace["conversation"].append({
                    "source_event_id": event.event_id, "role": "user",
                    "content": event.payload["public"]["prompt"],
                })
            elif event.kind == "model_output":
                trace["conversation"].append({
                    "source_event_id": event.event_id, "role": "assistant", **deepcopy(event.payload),
                })
            elif event.kind in ("tool_result", "tool_not_executed"):
                trace["conversation"].append({
                    "source_event_id": event.event_id, "role": "tool", **deepcopy(event.payload),
                })

        seen_models: dict[str, str] = {}
        for row in models.values():
            row["status"] = "completed" if "output" in row else "failed" if "error" in row else "unobserved"
            if "call" not in row or not ({"output", "error"} & row.keys()):
                gap("model_call_unobserved", [row.get("call_event_id", "")], "unobserved")
            if "output" in row and "error" in row:
                gap("model_outcome_conflict", [row["output_event_id"], row["error_event_id"]])
            mid = row.get("model_call_id")
            if mid:
                if mid in seen_models:
                    gap("duplicate_model_call_id", [seen_models[mid], row.get("output_event_id", "")])
                seen_models[mid] = row.get("output_event_id", "")
            for call in row.get("output", {}).get("decision", {}).get("tool_calls", []):
                key = (row["episode_id"], row["invocation_id"], call["tool_call_id"])
                if key not in tools or "request" not in tools[key]:
                    gap("tool_request_missing", [row["output_event_id"]])
            trace["model_calls"].append(row)

        seen_tools: dict[str, str] = {}
        for row in tools.values():
            request = row.get("request")
            if request is None:
                gap("tool_request_unobserved", [row.get("execution_event_id", "")], "unobserved")
            else:
                row.update(tool_name=request.get("tool_name"), arguments_json=request.get("arguments_json"))
            outcome = row.get("execution", row.get("not_executed", {}))
            row.update({name: deepcopy(outcome.get(name)) for name in (
                "dispatch_attempted", "execution_started", "error_type", "error_message", "result",
            )})
            row["status"] = outcome.get("status", "unobserved")
            if not outcome:
                gap("tool_execution_unobserved", [row.get("request_event_id", "")], "unobserved")
            if "execution" in row and "not_executed" in row:
                gap("tool_execution_conflict", [row["execution_event_id"], row["not_executed_event_id"]])
            key = (row["episode_id"], row["invocation_id"])
            model = models.get(key)
            if model is None or model.get("model_call_id") != row.get("model_call_id"):
                gap("tool_model_reference_conflict", [row.get("request_event_id", "")])
            tid = row.get("tool_call_id")
            if tid:
                if tid in seen_tools:
                    gap("duplicate_tool_call_id", [seen_tools[tid], row.get("request_event_id", "")])
                seen_tools[tid] = row.get("request_event_id", "")
            trace["tool_calls"].append(row)
        return trace

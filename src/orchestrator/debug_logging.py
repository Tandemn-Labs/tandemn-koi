"""Durable debug logging for the Koi runner."""

from __future__ import annotations

import json
import logging
import os
import sys
from dataclasses import asdict, is_dataclass
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from typing import Any

from src.agent.planning.decision import FleetPlan

RAW_STATE_FIELDS = {
    "S0_ENTER_TICK": ("cluster_snapshot", "deployment_reconciliation"),
    "S1_OBSERVE": ("telemetry", "deployment_x", "telemetry_diagnostics"),
    "S2_VALIDATE": ("evidence_rows", "mechanism_diagnostics", "active_health"),
    "S3_SLOW_UPDATE": ("new_slow_state", "confidence_diagnostics", "slow_update_diagnostics"),
    "S4_AGENTIC_PLAN": ("candidate_plan",),
    "S5_VALIDATE_PLAN": ("validated_plan", "s5_repair_count"),
    "S6_DEPLOY": ("validated_plan", "plan_exports", "deploy_acks"),
}
CURATED_STATE_FIELDS = {
    "S0_ENTER_TICK": ("deployment_reconciliation",),
    "S1_OBSERVE": ("telemetry_diagnostics",),
    "S2_VALIDATE": ("mechanism_diagnostics", "active_health"),
    "S3_SLOW_UPDATE": ("confidence_diagnostics", "slow_update_diagnostics"),
    "S5_VALIDATE_PLAN": ("s5_repair_count",),
    "S6_DEPLOY": ("plan_exports", "deploy_acks"),
}
_COMPACT_LIMITS = {
    "no-llm": {"depth": 4, "items": 8, "string": 500},
    "errors": {"depth": 4, "items": 8, "string": 500},
    "all": {"depth": 1_000_000, "items": 1_000_000, "string": 1_000_000_000},
}


class DebugLogger:
    """Write JSONL events to a per-run file, or stdout when no directory is supplied."""

    def __init__(
        self,
        log_dir: str | Path | None,
        trace: str = "no-llm",
        run_id: str | None = None,
        *,
        log_llm: bool = False,
    ):
        if trace not in {"no-llm", "errors", "all"}:
            raise ValueError("trace must be 'no-llm', 'errors', or 'all'")
        self.trace = trace
        self.log_llm = log_llm
        self.run_id = run_id or self._default_run_id()
        self._stdout = logging.Logger("koi.events", level=logging.INFO)
        self._stdout.addHandler(logging.StreamHandler(sys.stdout))
        self.run_dir = Path(log_dir) / self.run_id if log_dir is not None else None
        self.runner_log_path = self.run_dir / "runner.log" if self.run_dir else None
        self.events_path = self.run_dir / "events.jsonl" if self.run_dir else None
        if self.run_dir:
            self.run_dir.mkdir(parents=True, exist_ok=True)

    def persist_runner_tick(self, ctx: Any, agent: Any, llm: Any) -> None:
        """Persist tick summaries and optional replay data, never model transcripts."""
        self.write_event("tick_summary", self._tick_summary(ctx), tick=getattr(ctx, "tick", None))
        if self.log_llm and llm is not None:
            self.write_event("llm_summary", self._llm_summary(llm), tick=ctx.tick, stdout=True)
        self.write_event(
            "agent_summary", self._agent_summary(agent), tick=getattr(ctx, "tick", None)
        )
        if self.trace == "all":
            decision = getattr(ctx, "validated_plan", None)
            if isinstance(decision, FleetPlan):
                # The compact state preview may truncate ranks. Preserve the complete handoff.
                self.write_event("fleet_target", decision.to_dict(), tick=decision.tick)
            trace = getattr(agent, "trace", None)
            # TODO (hetarth): improve the logging in the next version of koi
            # currently we won't support these cases:
            # Failed REPL execution as a complete event
            # Original Context after compaction
            # and below functions
            # Tool errors, analysis programs and proposed hypotheses can contain raw model text.
            model_events = {"tool_call", "repl_exec", "analysis_created", "contrast_queued"}
            events = [
                event for event in getattr(trace, "events", []) if event["kind"] not in model_events
            ]
            self.write_event("agent_trace", {"events": events}, tick=ctx.tick)

    def persist_state(self, state: Any, ctx: Any) -> None:
        """Persist one compact FSM state snapshot."""
        state_name = getattr(state, "value", str(state))
        duration_ms = (getattr(ctx, "state_durations_ms", {}) or {}).get(state_name)
        payload = {"state": state_name, "duration_ms": duration_ms}
        payload.update(_state_summary(state_name, ctx, self.trace))
        self.write_event("state", payload, tick=getattr(ctx, "tick", None))

    def persist_surrogate_prediction(
        self, trace: dict[str, Any], *, tick: int | None = None
    ) -> None:
        """Persist one actual surrogate execution under the active trace policy."""
        failed = bool(trace.get("failure"))
        payload = _compact(trace, self.trace) if self.trace == "all" else _surrogate_summary(trace)
        kind = "surrogate_prediction_failed" if failed else "surrogate_prediction"
        self.write_event(kind, payload, tick=tick)

    def write_llm_event(self, kind: str, *, tick: int, **payload: Any) -> None:
        """Keep transcripts on stdout even when planning diagnostics go to disk."""
        if self.log_llm:
            self.write_event(kind, payload, tick, stdout=True)

    def write_event(
        self, kind: str, payload: dict[str, Any], tick: int | None = None, *, stdout: bool = False
    ) -> None:
        """Write one complete JSON record per line."""
        record = {
            "ts": datetime.now(UTC).isoformat(),
            "run_id": self.run_id,
            "tick": tick,
            "kind": kind,
            "payload": payload,
        }
        line = json.dumps(record, default=_json_default)
        if stdout or self.events_path is None:
            self._stdout.info(line)
        else:
            with self.events_path.open("a", encoding="utf-8") as file:
                file.write(line + "\n")

    @staticmethod
    def _default_run_id() -> str:
        """Return a filesystem-safe run id."""
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        return f"{stamp}-pid{os.getpid()}"

    def _tick_summary(self, ctx: Any) -> dict[str, Any]:
        """Return the compact tick outcome payload."""
        plan = getattr(ctx, "candidate_plan", None) or getattr(ctx, "validated_plan", None)
        budget = plan.budget if isinstance(plan, FleetPlan) else {}
        summary: dict[str, Any] = {
            "states": [state.value for state in getattr(ctx, "state_history", [])],
            "evidence_rows": len(getattr(ctx, "evidence_rows", []) or []),
            "deploy_acks": getattr(ctx, "deploy_acks", []),
            "plan_exports": getattr(ctx, "plan_exports", {}),
            "planning_failure": getattr(ctx, "planning_failure", []),
            "deployment_reconciliation": _compact(
                getattr(ctx, "deployment_reconciliation", []), "no-llm"
            ),
            "error": repr(getattr(ctx, "error", None)) if getattr(ctx, "error", None) else None,
            "state_durations_ms": getattr(ctx, "state_durations_ms", {}) or {},
            "surrogate_budget": _compact(budget, "no-llm"),
            "active_health": _compact(getattr(ctx, "active_health", {}) or {}, "no-llm"),
        }
        if self.trace == "all":
            summary["candidate_plan"] = _compact(getattr(ctx, "candidate_plan", None), self.trace)
            summary["validated_plan"] = _compact(getattr(ctx, "validated_plan", None), self.trace)
        else:
            summary["validated_plan"] = _plan_summary(getattr(ctx, "validated_plan", None))
        return summary

    @staticmethod
    def _llm_summary(llm: Any) -> dict[str, Any]:
        """Return per-tick LLM timing and token counts."""
        calls = list(getattr(llm, "calls", []) or [])
        summary: dict[str, Any] = {
            "call_count": len(calls),
            "elapsed_sec": round(sum(float(call.get("elapsed_sec", 0.0)) for call in calls), 3),
            "failed_call_count": sum(1 for call in calls if call.get("error")),
        }
        usage = [call["usage"] for call in calls if call.get("usage")]
        if usage:
            summary["reported_tokens"] = {
                name: sum(record.get(name, 0) for record in usage)
                for name in ("prompt_tokens", "completion_tokens", "total_tokens")
            }
            summary["calls_with_usage"] = len(usage)
        return summary

    @staticmethod
    def _agent_summary(agent: Any) -> dict[str, Any]:
        """Return agent trace event counts by kind."""
        trace = getattr(agent, "trace", None)
        events = list(getattr(trace, "events", []) or [])
        counts: dict[str, int] = {}
        for event in events:
            kind = str(event.get("kind", "unknown")) if isinstance(event, dict) else "unknown"
            counts[kind] = counts.get(kind, 0) + 1
        return {"event_count": len(events), "by_kind": counts}


def _plan_summary(plan: Any) -> dict[str, Any] | None:
    """Return compact action details for a Koi plan-like object."""
    if plan is None:
        return None
    actions = []
    for action in getattr(plan, "actions", []) or []:
        ladder = getattr(action, "ladder", None) or []
        action_type = getattr(action, "type", None)
        actions.append(
            {
                "job_id": getattr(action, "job_id", None),
                "type": getattr(action_type, "value", action_type),
                "rank_count": len(ladder),
                "service_class": getattr(action, "service_class", None),
                "rationale": getattr(action, "rationale", None),
            }
        )
    summary = {
        "action_count": len(actions),
        "actions": actions,
        "tick_rationale": getattr(plan, "tick_rationale", None),
    }
    if isinstance(plan, FleetPlan):
        summary.update(
            score=plan.score.get("aggregate_sigma"),
            exposure=plan.exposure,
            cluster_rank_counts={
                cid: len(manifest["spec"]["ranks"]) for cid, manifest in plan.cluster_plans.items()
            },
            operator_blockers=plan.operator_blockers,
            operator_warnings=plan.operator_warnings,
        )
    return summary


def _surrogate_summary(trace: dict[str, Any]) -> dict[str, Any]:
    """Return prediction provenance without candidate inputs or full backend outputs."""
    components = trace.get("components") or {}
    backends = trace.get("backends") or {}
    fusion = trace.get("fusion") or {}
    calibration = trace.get("calibration") or {}
    compatibility = trace.get("compatibility") or {}
    failure = trace.get("failure") or None
    return {
        "schema_version": trace.get("schema_version"),
        "scenario": trace.get("scenario"),
        "method": trace.get("method"),
        "composite_version": trace.get("composite_version"),
        "components": {
            name: {
                "status": component.get("status"),
                "version": component.get("version"),
                "timing_ms": component.get("timing_ms"),
            }
            for name, component in components.items()
        },
        "backends": {
            name: {"status": backend.get("status"), "version": backend.get("version")}
            for name, backend in backends.items()
        },
        "fusion": {
            key: fusion.get(key)
            for key in (
                "status",
                "applied",
                "sample_count",
                "disagreement",
                "lower_throughput",
                "lower_quantile",
                "reason",
            )
        },
        "calibration": {
            "status": calibration.get("status"),
            "reason": calibration.get("reason"),
            "offset_y_nodes": sorted((calibration.get("offsets_y") or {}).keys()),
            "offset_v_nodes": sorted((calibration.get("offsets_v") or {}).keys()),
        },
        "compatibility": {
            backend: {
                dimension: {
                    key: resolution.get(key)
                    for key in ("requested", "resolved", "kind", "confidence")
                }
                for dimension, resolution in resolutions.items()
            }
            for backend, resolutions in compatibility.items()
        },
        "profile_match": {
            key: (trace.get("profile_match") or {}).get(key)
            for key in ("profile_id", "distance", "confidence")
        }
        if trace.get("profile_match")
        else None,
        "failure": (
            {
                "stage": failure.get("stage"),
                "error_type": failure.get("error_type"),
                "message": _preview(failure.get("message", "")),
            }
            if failure
            else None
        ),
        "timings_ms": trace.get("timings_ms") or {},
    }


def _state_summary(state_name: str, ctx: Any, trace: str) -> dict[str, Any]:
    """Return raw or curated state fields for one FSM state."""
    out = {}
    fields = RAW_STATE_FIELDS if trace == "all" else CURATED_STATE_FIELDS
    for field in fields.get(state_name, ()):
        value = getattr(ctx, field, None)
        if trace == "all" or not field.endswith("plan"):
            out[field] = _compact(value, trace)
        else:
            out[field] = _plan_summary(value)
    return out


def _compact(value: Any, trace: str, depth: int = 0) -> Any:
    """Convert runtime objects into bounded JSON-friendly debug values."""
    limits = _COMPACT_LIMITS[trace]
    if value is None or isinstance(value, bool | int | float):
        return value
    if isinstance(value, str):
        return _preview(value, limits["string"])
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Enum):
        return value.value
    if depth >= limits["depth"]:
        return _preview(value, limits["string"])

    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        value = to_dict()
    elif is_dataclass(value) and not isinstance(value, type):
        value = asdict(value)
    else:
        tolist = getattr(value, "tolist", None)
        if callable(tolist):
            value = tolist()
        elif hasattr(value, "__dict__") and not isinstance(value, type):
            value = vars(value)

    if isinstance(value, dict):
        items = list(value.items())
        out = {str(key): _compact(item, trace, depth + 1) for key, item in items[: limits["items"]]}
        if len(items) > limits["items"]:
            out["_truncated_items"] = len(items) - limits["items"]
        return out
    if isinstance(value, list | tuple | set):
        values = sorted(value, key=str) if isinstance(value, set) else list(value)
        compacted = [_compact(item, trace, depth + 1) for item in values[: limits["items"]]]
        if len(values) > limits["items"]:
            compacted.append(f"... {len(values) - limits['items']} more")
        return compacted
    return _preview(value, limits["string"])


def _preview(value: Any, limit: int = 500) -> str:
    """Return a bounded string preview for summary events."""
    text = str(value)
    return text if len(text) <= limit else text[:limit] + f"\n... [truncated at {limit} chars]"


def _json_default(value: Any) -> Any:
    """Best-effort JSON conversion for debug-only payloads."""
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        return to_dict()
    if hasattr(value, "value"):
        return value.value
    if isinstance(value, set):
        return sorted(value)
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        return tolist()
    return str(value)

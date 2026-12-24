"""Reproduce S4 selection from a data-only journal. No prediction or live reads."""

import math
from base64 import b64decode
from dataclasses import asdict
from datetime import datetime
from types import SimpleNamespace

from src.agent.core.candidate_graph import CandidateGraph
from src.agent.core.confidence_service import ConfidenceService
from src.agent.core.evidence_service import _decode
from src.agent.core.mechanism_registry import MechanismRegistry
from src.agent.cost.dro import DRO
from src.agent.learning.slow_loop import SlowState
from src.agent.planning.decision import complete_target, project_cluster_plans
from src.agent.planning.evaluation import (
    Draft,
    EvidenceView,
    Forecast,
    ScoringInputs,
    check_engine_support,
    features_for,
    score_option,
)
from src.agent.planning.finalists import rank_finalists, select_finalists
from src.agent.planning.knowledge import EvidenceIndex
from src.agent.planning.session import fingerprint
from src.agent.planning.solver import FleetSolver
from src.agent.planning.transitions import TransitionLimits, TransitionModel
from src.core.models import (
    Edge,
    EdgeMetadata,
    Mechanism,
    MechanismMetadata,
    Node,
    Placement,
    RankPlanningMetadata,
    RankPlanningView,
)
from src.system.infra.resource_map import GlobalPlanningSnapshot, JobPlanningView
from src.validation import Validator
from tandemn.resourcemap.v1alpha1 import global_resource_map_pb2, resource_map_pb2


def _snapshot(record):
    jobs = {}
    for jid, view in record["job_intents"].items():
        job = dict(view["job"])
        if "attempted_deployment_identities" in job:
            job["attempted_deployment_identities"] = [
                tuple(tuple(rank) for rank in attempt)
                for attempt in job["attempted_deployment_identities"]
            ]
        ranks = {}
        for rid, rank in view["ranks"].items():
            state = rank["resource_state"]
            ranks[rid] = RankPlanningView(
                Placement.from_dict(rank["placement"], job_kind=job["kind"]),
                resource_map_pb2.RankState.FromString(b64decode(state))
                if state is not None
                else None,
                RankPlanningMetadata(**rank["planning"]),
            )
        jobs[jid] = JobPlanningView(
            job,
            ranks,
            replacement_reason_by_rank=view.get("replacement_reason_by_rank", {}),
            held=view.get("held", False),
            migration_sources={
                rid: Placement.from_dict(p, job_kind=job["kind"])
                for rid, p in view.get("migration_sources", {}).items()
            },
        )
    return GlobalPlanningSnapshot(
        record["tick"],
        datetime.fromisoformat(record["captured_at"]),
        global_resource_map_pb2.GlobalResourceMap.FromString(b64decode(record["_resource_map"])),
        jobs,
        record["model_catalogs"],
        record["hardware_catalog"],
        record["recent_rank_failures"],
        record.get("uncertain_clusters", {}),
        set(record.get("dead_clusters", [])),
    )


def _metadata(rows, cls):
    return {
        key: cls(**{**value, "envs_seen": {tuple(env) for env in value["envs_seen"]}})
        for key, value in rows.items()
    }


def _tick_events(events):
    for index in range(len(events) - 1, -1, -1):
        if events[index]["kind"] == "search_opened":
            return events[index:]
    raise ValueError("no recorded search")


def replay_trace(events):
    """Read an agent_trace payload's events from a runner using --trace all."""
    events = _tick_events(events)
    policy = events[0]["policy"]
    data = next((e["data"] for e in events if e["kind"] == "frozen_inputs"), None)
    if data is None:
        raise ValueError("full replay requires frozen_inputs from --trace all")
    snapshot = _snapshot(data["snapshot"])
    tables = data["graph"]
    graph = CandidateGraph(
        {key: Node(**row) for key, row in tables["nodes"].items()},
        {key: Edge(**row) for key, row in tables["edges"].items()},
        _metadata(tables["edge_metadata"], EdgeMetadata),
    )
    registry = MechanismRegistry(
        {key: Mechanism(**row) for key, row in tables["mechanisms"].items()},
        _metadata(tables["mechanism_metadata"], MechanismMetadata),
    )
    rows = [
        _decode({**row, "created_at": datetime.fromisoformat(row["created_at"])})
        for row in data["evidence"]
    ]
    dro = DRO(epsilon_init=policy["epsilon_dro"])
    dro.restore_residual_history(data["residuals"])
    inputs = ScoringInputs(
        snapshot,
        SlowState(**data["settings"]),
        SimpleNamespace(w_by_mode=policy["mode_weights"], typical_ranges=policy["typical_ranges"]),
        EvidenceView.from_rows(rows, snapshot.tick, policy["evidence_cutoff"]),
        ConfidenceService(graph, registry),
        dro,
        policy["priorities"],
        data["pricing_map"],
        policy["horizon"],
    )
    model = TransitionModel(snapshot, TransitionLimits(**policy["exposure_limits"]))
    validator = Validator(
        graph, registry, partial_online_admission_mode=policy["partial_online_admission"]
    )
    return replay_selection(inputs, model, validator, events, events[0]["revision"])


def _reprice(session, record, event):
    ref = event["ref"]
    job = record["job"]
    snapshot = session.snapshot
    placements = tuple(
        Placement.from_dict(raw, job_kind=snapshot.job_intents[job].job["kind"])
        for raw in event["placements"]
    )
    draft = Draft(
        job,
        placements,
        tuple(features_for(snapshot, job, p) for p in placements),
        record["source"],
        engine_edits=tuple(record["engine_edits"]),
    )
    forecasts = [Forecast(**sample) for sample in event["forecasts"]]
    for x, forecast in zip(draft.features, forecasts, strict=True):
        exported = {
            k: v
            for k, v in x.items()
            if k not in {"model_class", "model_architecture", "_assigned_concurrency"}
        }
        lineage = forecast.lineage
        if (
            lineage["x_features"] != exported
            or lineage["scenario"] != draft.scenario
            or lineage.get("assigned_concurrency") != x.get("_assigned_concurrency")
            or lineage["as_of_timestamp_utc"] != session.inputs.evidence_store.cutoff
        ):
            raise ValueError(f"forecast context mismatch: {ref}")
    check_engine_support(snapshot, draft, forecasts, session.engine_support, session.direct)
    action, terms = score_option(session.inputs, draft, forecasts)
    if fingerprint(terms) != fingerprint(event["terms"]):
        raise ValueError(f"option score mismatch: {ref}")
    session.drafts[ref] = draft
    session.probes[ref] = forecasts
    session.solver.add(ref, action, terms)


def _check_selection(session, seal, challenge):
    solver = session.solver
    # JSON object keys can be sorted lexicographically by the log writer.
    for ref in sorted(seal["assignments"], key=lambda r: int(r.rsplit(":p", 1)[1])):
        if solver.verify(seal["assignments"][ref]).ref != ref:
            raise ValueError(f"assignment identity mismatch: {ref}")
    if challenge is not None:
        plans = select_finalists(solver)
        if [p.ref for p in plans] != challenge["plans"]:
            raise ValueError("shortlist diverged from the recording")
        session.challenges = challenge["checks"]
        shadow, rejected, winner = rank_finalists(session, plans)
        if rejected != challenge["rejected"] or fingerprint(shadow) != fingerprint(
            challenge["fleet_v1"]
        ):
            raise ValueError("paired challenge diverged from the recording")
        solver.excluded.update(rejected)
        solver.incumbent = winner
    selected = solver.incumbent
    if not selected or selected.violations or sorted(solver.excluded) != seal["excluded"]:
        raise ValueError("no matching eligible assignment")
    target = complete_target(solver.proposal(selected.choices), session.snapshot)
    manifests, issues = project_cluster_plans(target, session.snapshot)
    blockers, warnings = ([], issues) if manifests else (issues, [])
    if (
        selected.ref != seal["ref"]
        or not math.isclose(selected.score, seal["score"], abs_tol=1e-9)
        or fingerprint(target) != seal["target"]
        or fingerprint([manifests, issues]) != seal["projection"]
    ):
        raise ValueError("verified selection diverged from its recording")
    return {
        "ref": selected.ref,
        "score": selected.score,
        "target": target,
        "cluster_plans": manifests,
        "operator_blockers": blockers,
        "operator_warnings": warnings,
        "exposure": selected.exposure,
    }


def replay_selection(inputs, transitions, validator, events, revision):
    """Reprice a complete menu and rerun verification, challenge and any S5 repair."""
    events = _tick_events(events)
    policy = events[0]["policy"]
    if (
        events[0]["revision"] != revision
        or inputs.revision(policy) != revision
        or fingerprint(transitions.snapshot) != revision["snapshot"]
        or asdict(transitions.limits) != policy["exposure_limits"]
        or validator.partial_online_admission_mode != policy["partial_online_admission"]
    ):
        raise ValueError("recording is for a different input revision")
    solver = FleetSolver(inputs, transitions, validator)
    session = SimpleNamespace(
        solver=solver,
        inputs=inputs,
        transitions=transitions,
        snapshot=inputs.cluster_snapshot,
        drafts={},
        probes={},
        challenges={},
        exploration_loss=policy["exploration_loss"],
        engine_support=frozenset(policy["engine_support"]),
        direct=policy["direct"],
        observability=EvidenceIndex(inputs.evidence_store.rows).observable,
    )
    drafts = {}
    challenge = result = None
    for event in events:
        kind = event["kind"]
        if kind == "draft":
            drafts[event["ref"]] = event
        elif kind == "option_scored":
            _reprice(session, drafts[event["ref"]], event)
        elif kind == "repair":
            if not solver.incumbent or event["failed"] != solver.incumbent.ref:
                raise ValueError("repair does not match the rejected assignment")
            solver.reject(event["failed"])
            result = None
        elif kind == "finalist_challenge":
            challenge = event
        elif kind == "selection_sealed":
            if event["revision"] != revision:
                raise ValueError("input revision changed during search")
            result = _check_selection(session, event, challenge)
            challenge = None
    if result is None:
        raise ValueError("no sealed decision")
    return result

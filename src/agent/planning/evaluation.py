"""One point-in-time evidence view, forecast ledger and option scorer per S4 tick."""

import json
import math
import multiprocessing
import time
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor, wait
from copy import copy, deepcopy
from dataclasses import dataclass, replace
from functools import cached_property
from types import SimpleNamespace
from typing import Any

from src.agent.core.confidence_service import ConfidenceService
from src.agent.core.mechanism_registry import MechanismRegistry
from src.agent.planning.decision import current_ranks, engine_args, identify_ranks
from src.agent.planning.knowledge import eligible
from src.agent.planning.scoring import (
    LATENCY,
    TPS,
    account_service,
    aggregate,
    demand,
    priority,
    sigma_terms,
)
from src.agent.planning.session import fingerprint
from src.agent.planning.transitions import TransitionModel
from src.agent.prediction.analytic_v import target_memory_fit
from src.agent.prediction.backends.aic import AICBackend
from src.agent.prediction.calibration import EVIDENCE_SCAN_LIMIT
from src.agent.prediction.composer import SurrogateComposer, compact_prediction_lineage
from src.agent.prediction.queue_model import estimate_queue_shadow
from src.config.hyperparameters import FOOTPRINT_FLEET_FRACTION
from src.core.models import (
    ActionType,
    EvidenceMetric,
    EvidenceRow,
    Placement,
    PlanAction,
    RankPlanningMetadata,
    RankPlanningView,
)
from src.deployment_x import assemble_deployment_x, build_deployment_x, materialize_placement
from src.validation import rank_configuration_error, throughput_met

STRESS = "peak_all_multiturn_stress"


@dataclass(frozen=True)
class EvidenceView:
    cutoff: float
    rows: tuple[EvidenceRow, ...]
    comparable: tuple[EvidenceRow, ...]

    @classmethod
    def capture(cls, store, tick: int, cutoff: float):
        if hasattr(store, "get_planning_rows"):
            records = store.get_planning_rows(tick, cutoff, EVIDENCE_SCAN_LIMIT)
        elif hasattr(store, "get_rows_available_before"):
            records = store.get_rows_available_before(cutoff, limit=EVIDENCE_SCAN_LIMIT)
        else:
            records = []
        return cls.from_rows(records, tick, cutoff)

    @classmethod
    def from_rows(cls, records, tick: int, cutoff: float):
        def pin(series):
            result = {}
            for name, m in series.items():
                pairs = [
                    (ts, value)
                    for ts, value in zip(m.timestamps, m.values, strict=True)
                    if ts <= cutoff and math.isfinite(ts) and math.isfinite(value)
                ]
                if pairs:
                    result[name] = EvidenceMetric(
                        [v for _, v in pairs],
                        [ts for ts, _ in pairs],
                        partial=m.partial or len(pairs) != len(m.values),
                        compared=m.compared,
                    )
            return result

        rows = tuple(
            replace(deepcopy(row), y_observed=pin(row.y_observed), v_observed=pin(row.v_observed))
            for row in records
            if row.tick <= tick
            and row.created_at is not None
            and row.created_at.timestamp() < cutoff
        )

        def comparable_series(row, series):
            return {k: v for k, v in series.items() if not eligible(row, k, v, "residual")}

        comparable = tuple(
            replace(
                row,
                y_observed=comparable_series(row, row.y_observed),
                v_observed=comparable_series(row, row.v_observed),
            )
            for row in rows
            if row.rank_status in {"running", "degraded"}
        )
        return cls(cutoff, rows, comparable)

    def get_rows_available_before(self, timestamp_utc, limit):
        # The composer groups by deployment_id. Without saved lineage, keep
        # one window per rank rather than treating repeated ticks as deployments.
        if limit <= 0:
            return []
        selected = []
        seen = set()
        for row in reversed(self.comparable):
            if (
                row.created_at is None
                or row.created_at.timestamp() >= timestamp_utc
                or not (row.v_observed or row.y_observed)
            ):
                continue
            if not row.prediction_lineage.get("deployment_id"):
                key = (row.job_id, row.rank_id)
                if key in seen:
                    continue
                seen.add(key)
            selected.append(row)
            if len(selected) >= limit:
                break
        return list(reversed(selected))

    def envs_for_edge(self, edge_id):
        return {r.evidence_env_label for r in self.rows if edge_id in r.icp_result_per_edge}


@dataclass(frozen=True)
class ScoringInputs:
    cluster_snapshot: Any
    slow_state: Any
    slow_loop: SimpleNamespace
    evidence_store: EvidenceView
    confidence_service: ConfidenceService
    dro: Any
    priorities: dict[str, float]
    pricing_map: dict
    horizon: float = 300

    @property
    def candidate_graph(self):
        return self.confidence_service.candidate_graph

    @property
    def mechanism_registry(self):
        return self.confidence_service.mechanism_registry

    def graph_tables(self):
        return {
            "nodes": self.candidate_graph.node_table,
            "edges": self.candidate_graph.edge_table,
            "edge_metadata": self.candidate_graph.edge_metadata_table,
            "mechanisms": self.mechanism_registry.mechanism_table,
            "mechanism_metadata": self.mechanism_registry.mechanism_metadata_table,
        }

    def revision(self, policy):
        """Bind replay to both the declared policy and the data that priced the menu."""
        return {
            "snapshot": fingerprint(self.cluster_snapshot),
            "policy": fingerprint(policy),
            "evidence": fingerprint(self.evidence_store.rows),
            "graph": fingerprint(self.graph_tables()),
            "scoring": fingerprint(
                [
                    self.slow_state,
                    self.slow_loop.typical_ranges,
                    self.slow_loop.w_by_mode,
                    self.priorities,
                    self.pricing_map,
                    self.horizon,
                    self.evidence_store.cutoff,
                    self.dro.residual_snapshot(),
                ]
            ),
        }

    @classmethod
    def freeze(cls, snapshot, settings, store, registry, services, resources, cutoff, horizon=300):
        slow = services["slow_loop"]
        # The live registry may own a PostgreSQL connection pool. Pin only the
        # graph and records, never its persistence methods or open connections.
        local_registry = MechanismRegistry(
            deepcopy(registry.mechanism_table), deepcopy(registry.mechanism_metadata_table)
        )
        confidence = ConfidenceService(deepcopy(services["candidate_graph"]), local_registry)
        return cls(
            snapshot,
            deepcopy(settings),
            SimpleNamespace(
                typical_ranges=deepcopy(slow.typical_ranges), w_by_mode=deepcopy(slow.w_by_mode)
            ),
            EvidenceView.capture(store, snapshot.tick, cutoff),
            confidence,
            deepcopy(services["dro"]),
            {j: priority(snapshot.job_intents[j].job) for j in snapshot.get_canonical_job_states()},
            {
                key: {
                    "by_instance_type": {info["instance_type"]: float(info["price_per_node_hour"])}
                }
                for key, info in resources.items()
                if info["price_per_node_hour"]
            },
            horizon,
        )

    def mechanisms(self, x, *, concrete=True):
        matches = self.mechanism_registry.find_applicable(x, require_x_overlap=concrete)
        briefs = []
        for mech, match in matches:
            mid = mech.mechanism_id
            if mech.status != "active":
                continue
            meta = self.mechanism_registry.mechanism_metadata_table[mid]
            briefs.append(
                {
                    "mechanism_id": mid,
                    "match_quality": match["quality"],
                    "c": self.confidence_service.get_mechanism_confidence(mid),
                    "visit_count": meta.visit_count,
                    "beta": [meta.alpha, meta.beta],
                    "q_histogram": meta.q_histogram,
                    "edge_ids": mech.edge_ids,
                    "scope": mech.scope,
                    "narrative": mech.narrative,
                    "missing_x": match["missing_x"],
                    "matched_x": match["matched_x"],
                    "conditions": match["condition_results"],
                }
            )
        return sorted(
            briefs,
            key=lambda m: (
                m["match_quality"] != "exact",
                -m["c"],
                -m["visit_count"],
                m["mechanism_id"],
            ),
        )

    def penalty(self, jid):
        return self.priorities[jid]

    def weights(self, job):
        return self.slow_loop.w_by_mode.get(job["kind"]) or self.slow_state.w_t


SCHEDULING = {"max_num_seq", "max_num_batched_tokens", "chunked_prefill_enabled"}
MEMORY = {"gpu_mem_util", "block_size", "prefix_cache_enabled", "kv_cache_dtype"}
ENGINE_FIELDS = SCHEDULING | MEMORY
DIRECT_CONTROLS = frozenset({"max_num_seq", "max_num_batched_tokens"})


def _edit_engine(p, job, edits):
    if not isinstance(edits, dict) or edits.keys() - ENGINE_FIELDS:
        raise ValueError("unsupported engine edit")
    pins = {**(job.get("engine_config") or {}), **(job.get("engine_pins") or {})}
    edits = {**{k: v for k, v in pins.items() if v is not None and k in ENGINE_FIELDS}, **edits}
    for key, value in edits.items():
        if pins.get(key) is not None and pins[key] != value:
            raise ValueError(f"{key} is pinned by the job")
        if key.endswith("_enabled"):
            valid = type(value) is bool
        elif key == "gpu_mem_util":
            valid = type(value) in (float, int) and 0 < value <= 1
        elif key == "kv_cache_dtype":
            valid = value in {"auto", "bf16", "fp16", "fp8", "fp8_e4m3", "fp8_e5m2"}
        else:
            valid = type(value) is int and 0 < value < 2**31
        if not valid:
            raise ValueError(f"invalid {key}")
    if edits and p.engine_name != "vllm":
        raise ValueError("engine edits require a compatible vLLM profile")
    edited = replace(p, **edits)
    if (
        edits
        and edited.max_num_batched_tokens
        and (
            edited.max_num_batched_tokens < (edited.max_num_seq or 1)
            or (
                edited.chunked_prefill_enabled is False
                and edited.max_num_batched_tokens < (edited.max_model_len or 1)
            )
        )
    ):
        raise ValueError("token budget incompatible with vLLM sequence or prefill settings")
    return edited


def features_for(snapshot, jid, p):
    x = build_deployment_x(assemble_deployment_x(snapshot=snapshot, job_id=jid, placement=p))
    job = snapshot.job_intents[jid].job
    catalog = snapshot.model_catalogs.get(job["model_id"], {})
    for name in ("model_class", "model_architecture"):
        if catalog.get(name):
            x[name] = catalog[name]
    if (
        job.get("kind") == "online"
        and job.get("max_concurrent_streaming")
        and (not job.get("request_arrival_rate") or job.get("_traffic_mode") == "concurrency")
    ):
        x["_assigned_concurrency"] = job["max_concurrent_streaming"] * p.rank_traffic_share
    if target_memory_fit(x)["status"] == "physical_no_fit":
        raise ValueError("physical GPU memory no-fit")
    return x


@dataclass(frozen=True)
class Draft:
    job_id: str
    placements: tuple[Placement, ...]
    features: tuple[dict, ...]
    source: str
    automatic_shares: bool = False
    engine_edits: tuple[str, ...] = ()

    @cached_property
    def identity(self):
        return fingerprint(
            [
                self.job_id,
                sorted(fingerprint(replace(p, rank_id=None)) for p in self.placements),
                self.automatic_shares,
            ]
        )

    def with_shares(self, snapshot, shares):
        placements = tuple(
            replace(p, rank_traffic_share=w) for p, w in zip(self.placements, shares, strict=True)
        )
        return replace(
            self,
            placements=placements,
            features=tuple(features_for(snapshot, self.job_id, p) for p in placements),
            automatic_shares=False,
        )

    @property
    def scenario(self):
        return "peak" if self.features[0]["workload_type"] == "online" else "mean"

    @cached_property
    def request_keys(self):
        return frozenset(key for key, _, _ in self.requests())

    def at_minimum(self):
        """Dynamo starts a new deployment at min-chains, below the max commitment."""
        return replace(
            self,
            features=tuple(
                {**x, "dp": p.min_chains}
                for x, p in zip(self.features, self.placements, strict=True)
            ),
        )

    def requests(self, scenario=None):
        for placement, x in zip(self.placements, self.features, strict=True):
            yield (
                json.dumps(
                    [
                        placement.target,
                        placement.launch_config(),
                        placement.rank_traffic_share,
                        x,
                        scenario or self.scenario,
                    ],
                    sort_keys=True,
                    allow_nan=False,
                    separators=(",", ":"),
                ),
                x,
                scenario or self.scenario,
            )


def resolve_draft(model: TransitionModel, jid: str, specs: list[dict], source: str) -> Draft:
    """Only geometry, shares, retained ranks and catalog engine names are agent controls."""
    snapshot = model.snapshot
    view = snapshot.get_job_detail(jid)
    job = view.job
    if job.get("kind") not in {"online", "batch"}:
        raise ValueError("job kind required before resolving chain bounds")
    if not 1 <= len(specs) <= 32:
        raise ValueError("expected 1..32 simultaneous ranks")
    if not all(isinstance(spec, dict) for spec in specs):
        raise ValueError("expected a list of rank specifications")
    missing = sum("share" not in spec for spec in specs)
    retained = all("retain" in spec for spec in specs)
    if missing and missing != len(specs) and not retained:
        raise ValueError("specify the entire split or leave all shares for capacity sizing")
    automatic = len(specs) > 1 and missing == len(specs) and not retained
    placements = []
    edits: set[str] = set()
    for spec in specs:
        if not isinstance(spec, dict) or set(spec) - {
            "target",
            "tp",
            "pp",
            "max_chains",
            "min_chains",
            "share",
            "retain",
            "engine",
            "engine_args",
            *ENGINE_FIELDS,
        }:
            raise ValueError(
                "rank accepts target, tp, pp, min_chains, max_chains, share, retain, engine"
            )
        share = spec.get("share", 1 / len(specs))
        if type(share) not in (float, int) or not math.isfinite(share) or not 0 < share <= 1:
            raise ValueError("each share must be finite and in (0, 1]")
        if "retain" in spec:
            if set(spec) - {"retain", "share", "min_chains", "max_chains"}:
                raise ValueError("retained ranks can only change chain bounds and share")
            old = view.ranks[spec["retain"]]
            if old not in current_ranks(view):
                raise ValueError("cannot retain an inactive rank")
            p = replace(
                old.placement,
                max_chains=spec.get("max_chains", old.placement.max_chains),
                min_chains=spec.get("min_chains", old.placement.min_chains),
                rank_traffic_share=spec.get(
                    "share", old.placement.rank_traffic_share if retained else share
                ),
            )
        else:
            target = spec["target"]
            if not isinstance(target, list | tuple) or len(target) != 3:
                raise ValueError("target is [cluster_id, pool_id, node_type_id]")
            maximum = spec.get("max_chains", 1)
            if spec.get("engine") is not None and (
                not isinstance(spec["engine"], str) or not spec["engine"]
            ):
                raise ValueError("engine must be a nonempty catalog name")
            if (
                spec.get("engine")
                and spec["engine"]
                not in snapshot.model_catalogs[job["model_id"]]["engine_defaults"]
            ):
                raise ValueError("engine must come from the captured model catalog")
            engine_pins = {**(job.get("engine_config") or {}), **(job.get("engine_pins") or {})}
            engine = engine_pins.get("engine_name") or spec.get("engine")
            if spec.get("engine") and engine != spec["engine"]:
                raise ValueError("engine name is pinned by the job")
            p = Placement(
                target[0],
                target[1],
                target[2],
                spec.get("tp", 1),
                spec.get("pp", 1),
                maximum,
                min_chains=spec.get("min_chains", maximum if job["kind"] == "batch" else 1),
                engine_name=engine,
                rank_traffic_share=share,
            )
            p = materialize_placement(snapshot=snapshot, job_id=jid, placement=p)
            if not p.engine_name:
                raise ValueError("no engine selected by the captured catalog")
            if engine_pins.get("engine_version"):
                p = replace(p, engine_version=engine_pins["engine_version"])
            if p.engine_name == "vllm" and job["kind"] == "online" and not p.inference_framework:
                # The operator's bundled default-dynamo-vllm profile. Never alter committed ranks.
                p = replace(
                    p,
                    inference_framework="nvidia-dynamo",
                    engine_version=p.engine_version or "0.33.0",
                )
            overrides = dict(spec.get("engine_args", {}))
            for name in spec.keys() & ENGINE_FIELDS:
                if name in overrides:
                    raise ValueError(f"duplicate engine edit {name}")
                overrides[name] = spec[name]
            edits.update(
                k
                for k, v in overrides.items()
                if engine_pins.get(k) is None and getattr(p, k, None) != v
            )
            p = _edit_engine(p, job, overrides)
            if p.engine_name == "vllm":
                # Reject lost or operator-owned arguments before spending on prediction.
                engine_args(p)
        p.validate_job_kind(job["kind"])
        error = rank_configuration_error(p, job, snapshot)
        if error:
            raise ValueError(error)
        node = snapshot.get_node_type(*p.target)
        if p.max_chains * p.pipeline_parallelism > node.total_count * (
            node.accelerators_per_node // p.tensor_parallelism
        ):
            raise ValueError(f"{p.target}: impossible maximum commitment")
        shape = (node.accelerator_model, p.tensor_parallelism, p.pipeline_parallelism)
        failed = {
            (d.get("gpu_type"), d.get("tp"), d.get("pp"))
            for d in job.get("observed_dead_shapes") or []
        }
        if shape in failed and (
            "retain" not in spec or p.max_chains > view.ranks[spec["retain"]].placement.max_chains
        ):
            raise ValueError("observed failure for this model and shape")
        placements.append(p)
    if not math.isclose(sum(p.rank_traffic_share or 0.0 for p in placements), 1.0):
        raise ValueError("traffic shares must sum to one")
    total = sum(r["total"] for r in model.resources.values())
    previous = sum(r.placement.total_gpus() for r in current_ranks(view))
    if sum(p.total_gpus() for p in placements) > max(
        previous, math.ceil(FOOTPRINT_FLEET_FRACTION * total)
    ):
        raise ValueError("per-job footprint exceeds C5")
    placements = identify_ranks(snapshot, jid, placements)
    if {p.rank_id for p in placements} == {
        r.placement.rank_id for r in current_ranks(view)
    } and all(view.ranks[p.rank_id].placement == p for p in placements):
        raise ValueError("already represented by KEEP")
    features = tuple(features_for(snapshot, jid, p) for p in placements)
    return Draft(jid, tuple(placements), features, source, automatic, tuple(sorted(edits)))


def check_engine_support(snapshot, draft, forecasts, declared, direct):
    """An alternative must exercise a supported control on the successful predictor."""
    missing = set(draft.engine_edits) - declared
    if direct:
        missing -= DIRECT_CONTROLS
    if missing:
        raise ValueError(f"research_only: unmodeled engine fields {sorted(missing)}")
    if not draft.engine_edits:
        return
    for p, x, f in zip(draft.placements, draft.features, forecasts, strict=True):
        primary = f.lineage.get("backends", {}).get("primary", {})
        if f.lineage.get("failure") or (direct and primary.get("status") != "success"):
            raise ValueError("research_only: engine change lacks predictor support")
        if "max_num_seq" not in draft.engine_edits or "max_num_seq" in declared:
            continue
        default = materialize_placement(
            snapshot=snapshot, job_id=draft.job_id, placement=replace(p, max_num_seq=None)
        )
        if default.max_num_seq == p.max_num_seq:
            continue
        # Direct supplies replay concurrency directly for concurrency-driven traffic.
        # At a fixed rate the token cap can still render the changed sequence cap inert.
        length = int(x.get("isl_token_avg") or 0) + int(x.get("osl_token_avg") or 0)
        if (
            not length
            or not p.max_num_seq
            or not default.max_num_seq
            or "_assigned_concurrency" in x
        ):
            raise ValueError("research_only: cannot establish effect of sequence limit")
        cap = max(1, p.max_num_batched_tokens // length) if p.max_num_batched_tokens else math.inf
        if min(p.max_num_seq, cap) == min(default.max_num_seq, cap):
            raise ValueError("research_only: sequence limit not binding")


@dataclass(frozen=True)
class Forecast:
    y: dict
    v: dict
    raw_y: dict
    raw_v: dict
    lineage: dict


def _predict(surrogate, graph, cutoff, x, scenario, deadline):
    if time.monotonic() >= deadline:
        raise TimeoutError("forecast expired in queue")
    started = time.perf_counter()
    cpu = time.thread_time()
    features = {}
    required = [TPS]
    config = dict(x)
    concurrency = config.pop("_assigned_concurrency", None)
    if x["workload_type"] == "online":
        features["_traffic_mode"] = (
            "request_rate"
            if x.get("request_arrival_rate") and concurrency is None
            else "concurrency"
        )
        if concurrency is not None:
            config["max_concurrent_streaming"] = concurrency
        # The composer reads required fallback outputs from job_features.
        for name in LATENCY:
            target = "target_" + name
            if x.get(target) is not None:
                features[target] = x[target]
                required.append(name)
    kwargs = {
        "job_config": config,
        "job_features": features,
        "candidate_graph": graph,
        "method": ("AIC_Direct",),
        "scenario": scenario,
    }
    if hasattr(surrogate, "compose_prediction_with_trace"):
        y, v, trace = surrogate.compose_prediction_with_trace(**kwargs, as_of_timestamp_utc=cutoff)
    else:
        y, v = surrogate.compose_prediction(**kwargs)
        trace = {}
    if time.monotonic() >= deadline:
        raise TimeoutError("forecast arrived after its window")
    trace = trace or {}
    if (
        any(y.get(k) is None or isinstance(y[k], bool) or float(y[k]) < 0 for k in required)
        or any(not math.isfinite(float(value)) for value in y.values() if value is not None)
        or float(y[TPS]) <= 0
    ):
        raise ValueError("incomplete, non-finite or zero-capacity point forecast")
    lineage = compact_prediction_lineage(trace)
    # S0 compares x_features with the exact DeploymentX export to recover rank lineage.
    lineage.update(
        scenario=scenario,
        as_of_timestamp_utc=cutoff,
        raw_primary=deepcopy(trace.get("raw") or {}),
        prediction_semantics=deepcopy(
            trace.get("prediction_semantics")
            or {"basis": "aic_direct_point", "queue_slo_verified": False}
        ),
        x_features={
            k: v
            for k, v in x.items()
            if k not in {"model_class", "model_architecture", "_assigned_concurrency"}
        },
        assigned_concurrency=concurrency,
        timing_ms=trace.get("timings_ms", {}),
        worker_cpu_ms=1000 * (time.thread_time() - cpu),
        elapsed_ms=1000 * (time.perf_counter() - started),
    )
    if features:
        lineage["traffic_mode"] = features["_traffic_mode"]
    calibration = lineage.get("calibration", {})
    corrected = {**calibration.get("coverage_y", {}), **calibration.get("coverage_v", {})}
    primary = lineage.get("backends", {}).get("primary", {})
    if (
        primary.get("diagnostics", {}).get("target_memory_fit", {}).get("status")
        == "physical_no_fit"
    ):
        raise ValueError("primary backend established a physical GPU memory no-fit")
    learned_fusion = bool((lineage.get("fusion") or {}).get("applied"))

    def basis(name):
        if y.get(name, (v or {}).get(name)) is None:
            return "unsupported"
        if name in corrected or (name == TPS and learned_fusion):
            return "evidence_calibrated"
        if primary.get("coverage", {}).get(name, 1) < 1:
            return "extrapolated"
        return "prior_only"

    lineage["support"] = {
        name: {
            "basis": basis(name),
            "perfdb_calibration": corrected.get(name),
            "perfdb_fusion": name == TPS and learned_fusion,
        }
        for name in {*y, *(v or {})}
    }
    baseline = trace.get("pre_calibration") or trace.get("raw") or {}
    forecast = Forecast(
        dict(y),
        dict(v or {}),
        dict(baseline.get("y_hat", y) or {}),
        dict(baseline.get("v_hat", v) or {}),
        lineage,
    )
    # Reject unusable telemetry at the individual request boundary, before an
    # optional NaN in a backend trace can make the fleet decision unserializable.
    fingerprint(forecast)
    return forecast


_composer: SurrogateComposer
_worker: tuple


def _init_worker(options):
    global _composer
    _composer = SurrogateComposer(**options)


def _pin_worker(version, graph, evidence):
    global _worker
    _composer.bind_evidence_store(evidence)
    _worker = version, graph, evidence.cutoff


def _worker_predict(version, x, scenario, deadline):
    current, graph, cutoff = _worker
    if current != version:
        raise RuntimeError("prediction worker has not received this tick")
    return _predict(_composer, graph, cutoff, x, scenario, deadline)


class PredictionWorkers:
    """One FIFO per process so tick inputs precede all forecasts on that worker."""

    def __init__(self, surrogate, workers):
        if not isinstance(surrogate, SurrogateComposer):
            raise ValueError("process workers require a SurrogateComposer")
        options = {
            key: getattr(surrogate, key)
            for key in ("perfdb_backend", "perfdb_mode", "peer_mode", "lower_quantile")
        }
        if not isinstance(surrogate.primary, AICBackend):
            options["primary"] = surrogate.primary
        elif surrogate.primary.surrogate is not None:
            raise ValueError("use a fresh lazy AIC backend for isolated workers")
        self.lanes = [
            ProcessPoolExecutor(
                max_workers=1,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_init_worker,
                initargs=(options,),
            )
            for _ in range(workers)
        ]
        self.next_lane = 0
        self.surrogate = surrogate

    def pin(self, version, inputs):
        for lane in self.lanes:
            lane.submit(_pin_worker, version, inputs.candidate_graph, inputs.evidence_store)

    def submit(self, version, x, scenario, deadline):
        lane = self.lanes[self.next_lane]
        self.next_lane = (self.next_lane + 1) % len(self.lanes)
        return lane.submit(_worker_predict, version, x, scenario, deadline)

    def close(self):
        for lane in self.lanes:
            lane.shutdown(wait=False, cancel_futures=True)


class ForecastPool:
    """The coordinator alone owns reservations and futures, including failed requests."""

    def __init__(self, inputs: ScoringInputs, surrogate, limit: int, workers: int, shared=None):
        self.inputs = inputs
        self.limit = limit
        self.reserve = limit // 5
        self.pending: dict[str, Future] = {}
        self.hits = 0
        self.challenge_misses = 0
        self.closed = False
        self.executor = None
        self.workers = None
        self.owns_workers = shared is None
        self.version = (inputs.cluster_snapshot.tick, inputs.evidence_store.cutoff)
        self.surrogate = surrogate
        if workers > 1:
            self.workers = shared or PredictionWorkers(surrogate, workers)
            self.workers.pin(self.version, inputs)
        else:
            self.executor = ThreadPoolExecutor(max_workers=1)
            if isinstance(surrogate, SurrogateComposer):
                self.surrogate = copy(surrogate)
                self.surrogate.bind_evidence_store(inputs.evidence_store)

    def _local_predict(self, x, scenario, deadline):
        return _predict(
            self.surrogate,
            self.inputs.candidate_graph,
            self.inputs.evidence_store.cutoff,
            x,
            scenario,
            deadline,
        )

    def status(self):
        return {
            "limit": self.limit,
            "misses": len(self.pending),
            "search_misses": len(self.pending) - self.challenge_misses,
            "challenge_misses": self.challenge_misses,
            "hits": self.hits,
            "in_flight": sum(not f.done() for f in self.pending.values()),
            "remaining": self.limit - len(self.pending),
            "search_remaining": max(0, self.limit - self.reserve - len(self.pending)),
        }

    def work_summary(self):
        """Aggregate completed physical work once per unique request, not per waiter."""
        completed = []
        failed = 0
        for task in self.pending.values():
            if task.done() and not task.cancelled():
                if task.exception() is not None:
                    failed += 1
                else:
                    completed.append(task.result().lineage)
        return {
            "completed": len(completed),
            "failed": failed,
            "cancelled": sum(task.cancelled() for task in self.pending.values()),
            "completed_worker_cpu_ms": math.fsum(row["worker_cpu_ms"] for row in completed),
            "completed_worker_elapsed_ms": math.fsum(row["elapsed_ms"] for row in completed),
        }

    def submit(self, drafts, deadline, *, challenge=False, scenario=None):
        requests = {}
        results: dict[str, list[Forecast] | str] = {}
        ceiling = self.limit if challenge else self.limit - self.reserve
        for ref, draft in drafts.items():
            if self.closed or time.monotonic() >= deadline:
                results[ref] = "deadline"
                continue
            points = list(draft.requests(scenario))
            new = {key for key, _, _ in points} - self.pending.keys()
            if len(new) + len(self.pending) > ceiling and new:
                results[ref] = "prediction budget"
                continue
            for key, x, operating_point in points:
                if key not in self.pending:
                    if self.workers:
                        task = self.workers.submit(self.version, x, operating_point, deadline)
                    else:
                        assert self.executor is not None
                        task = self.executor.submit(
                            self._local_predict, x, operating_point, deadline
                        )
                    self.pending[key] = task
                    if challenge:
                        self.challenge_misses += 1
                else:
                    self.hits += 1
            requests[ref] = [self.pending[key] for key, _, _ in points]
        return requests, results

    @staticmethod
    def resolve(futures):
        try:
            return [f.result(timeout=0) for f in futures]
        except TimeoutError:
            return "deadline"
        except Exception as exc:
            return f"{type(exc).__name__}: {exc}"[:300]

    def batch(self, drafts: dict[str, Draft], deadline: float, *, challenge=False, scenario=None):
        requests, results = self.submit(drafts, deadline, challenge=challenge, scenario=scenario)
        if requests:
            wait(
                {f for batch in requests.values() for f in batch},
                timeout=max(0, deadline - time.monotonic()),
            )
        for ref, futures in requests.items():
            results[ref] = self.resolve(futures)
        return results

    def close(self):
        if self.closed:
            return
        self.closed = True
        for task in self.pending.values():
            task.cancel()
        if self.executor:
            self.executor.shutdown(wait=False, cancel_futures=True)
        if self.workers and self.owns_workers:
            self.workers.close()


def score_option(
    inputs: ScoringInputs, draft: Draft, forecasts: list[Forecast]
) -> tuple[PlanAction, dict]:
    """Price assigned-load service once, then reuse it in every whole-fleet assignment."""
    jid = draft.job_id
    snapshot = inputs.cluster_snapshot
    job = snapshot.get_job_detail(jid).job
    if draft.automatic_shares:
        raise ValueError("capacity probes do not certify assigned-load service")
    target = demand(job).sizing
    weights = inputs.weights(job)
    service = account_service(
        job, draft.placements, [f.y for f in forecasts], weights, horizon=inputs.horizon
    )
    ranks = []
    achieved = service["achieved_tps"]
    queues = []
    for p, x, forecast in zip(draft.placements, draft.features, forecasts, strict=True):
        if p.rank_traffic_share is None:
            raise ValueError("routed workload share is required")
        matches = [
            match
            for match in inputs.mechanisms(x)
            if all(check["result"] is True for check in match["conditions"])
        ]
        if not matches:
            raise ValueError("research_only: no registered applicable mechanism")
        mechanism = matches[0]["mechanism_id"]
        lineage = deepcopy(forecast.lineage)
        lineage.update(
            decision_dro_band=inputs.dro.compute_dro_band(
                forecast.y, epsilon_dro=inputs.slow_state.epsilon_dro
            ),
            decision_y=dict(forecast.y),
            decision_v=dict(forecast.v),
            binding=matches[0],
            alternative_mechanisms=[m["mechanism_id"] for m in matches[1:]],
            operating_chains=x["dp"],
            proposal_source=draft.source,
            engine_edits=list(draft.engine_edits),
            decision_required_objectives=[TPS],
            deployment_id=f"deploy:{snapshot.tick}:{jid}:{p.rank_id}",
            evidence_baseline="pre_calibration",
        )
        if job["kind"] == "online":
            queue = estimate_queue_shadow(
                arrival_rate_rps=x.get("request_arrival_rate"),
                input_tokens_per_request=x.get("isl_token_avg"),
                input_tokens_per_request_max=x.get("isl_token_max"),
                output_tokens_per_request=x.get("osl_token_avg"),
                output_tokens_per_request_max=x.get("osl_token_max"),
                aggregate_capacity_tps=forecast.y[TPS],
                replicas=p.max_chains,
                base_ttft_ms=forecast.y.get("p99_ttft_ms"),
                scenario="peak",
                peak_to_mean_ratio=x.get("peak_to_mean_ratio") or 1.0,
                affects_selection=True,
            )
            lineage["queue_shadow"] = queue
            queues.append(queue["status"])
        ranks.append(
            RankPlanningView(
                p,
                planning=RankPlanningMetadata(
                    mechanism_id=mechanism,
                    predicted_y=deepcopy(forecast.raw_y),
                    predicted_v=deepcopy(forecast.raw_v),
                    prediction_lineage=lineage,
                    proposal_source=draft.source,
                    rationale=f"{draft.source}: {p.tensor_parallelism}x{p.pipeline_parallelism} on {p.target}, "
                    f"{p.min_chains}..{p.max_chains} chains at {p.rank_traffic_share:.1%} share",
                ),
            )
        )
    y = aggregate([f.y for f in forecasts])
    covers = throughput_met(achieved, target)
    online = job["kind"] == "online"
    latency_ok = not online or all(
        y[k] <= job["target_" + k] for k in LATENCY if job.get("target_" + k)
    )
    queue_state = "not_applicable"
    if online:
        queue_state = (
            "unstable"
            if "unstable" in queues
            else "stable"
            if set(queues) == {"stable"}
            else "unmodeled"
        )
    placing = job["status"] == "queued"
    assessment = {
        "basis": "composed_point_estimate"
        if any(
            f.lineage["prediction_semantics"].get("basis") == "composed_point_estimate"
            for f in forecasts
        )
        else "aic_direct_point",
        "kind": "point",
        "status": "success",
        "queue_slo_verified": False,
        "queue_state": queue_state,
        "service_basis": service["basis"],
    }
    if queue_state == "unstable":
        if not placing:
            raise ValueError("cannot move active service onto an unstable queue")
        assessment["selection_mode"] = "work_conserving"
    health = job.get("health") or {}
    reason = None
    if not placing:
        active = current_ranks(snapshot.get_job_detail(jid))
        before = {r.placement.rank_id: r.placement for r in active}
        if set(before) == {p.rank_id for p in draft.placements}:
            old_count = sum(p.total_gpus() for p in before.values())
            new_count = sum(p.total_gpus() for p in draft.placements)
            reason = (
                "scale_up"
                if new_count > old_count
                else "scale_down"
                if new_count < old_count
                else "retune"
            )
        elif {p.target for p in before.values()} != {p.target for p in draft.placements}:
            reason = "migrate"
        else:
            reason = "replace"
    action = PlanAction(
        jid,
        ActionType.PLACE if placing else ActionType.SWAP,
        ranks,
        target_tps=target,
        achieved_tps=achieved,
        unmet_tps=target - achieved,
        served_fraction=achieved / target,
        meets_target=covers and latency_ok,
        prediction_assessment=assessment,
        predicted_y=y,
        queue_state=queue_state,
        queue_slo_verified=False,
        point_capacity_covers_target=covers,
        base_latency_within_target=latency_ok,
        service_class="supported" if covers and latency_ok else "partial",
        swap_reason=reason,
        rehabilitation_status=health.get("status")
        if not placing and health.get("status") in {"critical", "degraded"}
        else None,
        rehabilitation_reasons=list(health.get("reasons", [])) if not placing else None,
        rationale=f"{draft.source}: {achieved:.2f}/{target:.2f} sizing tokens/s; queue {queue_state}",
        target_p99_ttft_ms=job.get("target_p99_ttft_ms") if online else None,
        target_p99_tpot_ms=job.get("target_p99_tpot_ms") if online else None,
    )
    if queue_state == "unstable":
        action.service_class = "idle_capacity_fallback"
    terms = sigma_terms(inputs, action, service)
    if not placing:
        action.keep_baseline_sigma = terms["keep_baseline_sigma"]
        action.swap_gain_over_keep = terms["swap_gain_over_keep"]
    for rank in ranks:
        assert rank.planning.prediction_lineage is not None
        rank.planning.prediction_lineage.update(
            service_class=action.service_class, prediction_assessment=deepcopy(assessment)
        )
    return action, terms

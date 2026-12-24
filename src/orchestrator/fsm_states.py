"""Per-tick state machine: the deterministic spine that drives S0 -> S7.

The tick is Koi's single front door. Runtime events (chain deaths, launch
failures, degradations, completions) are recorded as facts in durable state
when they happen; no event triggers an LLM. The next tick observes them and
the one root planner reasons over the whole cluster with those facts
included. This prevents local reflex prompts from racing the global planner.

One tick is a closed learning loop:

    S0 ENTER_TICK     Freeze a consistent snapshot and reconcile previous requests.
    S1 OBSERVE        Collect rank observations for the saved time window.
    S2 VALIDATE       Per rank: residuals -> applicable mechanisms ->
                      per-mechanism (V-CUSUM, Y-CUSUM) -> per-mechanism Q ->
                      ICP per edge -> one evidence batch committed.
    S3 SLOW_UPDATE    1) Decision-band coverage, then DRO residual ingestion.
                      2) Beta(alpha, beta) fan-out: every decided
                         (row, mechanism) pair updates that mechanism and
                         its edges via ConfidenceService.
                      3) SlowLoop.slow_update_all: w_t, z_star_t,
                         lambda_swit, beta_t, B_t, epsilon_dro.
                      4) Meta cadence: CUSUM (delta, h) recalibration every
                         `recalibrate_every` ticks.
    S4 AGENTIC_PLAN   Search and jointly optimize the complete desired fleet.
    S5 VALIDATE_PLAN  C0..C6 and an independent check of the sealed target and
                      transition. One repair on the same inputs; then keep-all.
    S6 DEPLOY         Export validated cluster YAML. Only actual deployment
                      receipts can feed back into the next tick.
    S7 EXIT_TICK      Sleep the REMAINDER of the tick interval (interval
                      minus elapsed), so ticks do not drift.

Evidence semantics decided here (and why):

    Observation is rank-scoped; verdicts are mechanism-scoped. One rank
    produces one set of V/Y trajectories; every applicable mechanism filters
    those trajectories through ITS bundle to get ITS (v_verdict, y_verdict)
    and Q label. One row therefore feeds N Beta updates - evidence compounds
    across mechanisms.

    Q comes from the two CUSUM axes ONLY. ICP never nulls a Q label: the
    EDGE_BETA_UPDATE table has an explicit "undecided" row (small-magnitude
    deltas), so undecided invariance modulates EDGE updates rather than
    gating learning. Nulling Q on undecided ICP would freeze every Beta
    update until each edge had n_env_min envs with n_b samples - a bootstrap
    deadlock on a young cluster. q_label_per_mechanism[mid] is None only
    when the mechanism's bundle was not observable in this rank's telemetry
    (a bundle variable missing from the trajectories).

    CUSUM (delta, h) resolution: the slow loop's recalibrated tables first
    (meta timescale), self-calibration from this rank's own residuals as the
    cold-start fallback (0.5 sigma, 4 sigma) - never fixed unit-blind
    defaults, which would misfire on raw-unit objectives.

Failure policy: any unhandled exception in S0-S6 aborts the tick into the
keep-all fallback (keep active jobs, defer pending). The running cluster is
the safe state; a half-planned tick is not.

This module is wiring only. The math lives in cusum / icp / quadrants /
regret / slow_loop / dro / eig / tchebecheff / switchcost; the planning
lives in agent.py; the tools live in agent_tools.py.
"""

import copy
import logging
import math
import time
from collections import defaultdict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Any, cast

import numpy as np
from src.agent.learning.slow_loop import SlowState
from src.agent.planning.decision import FleetPlan, committed_ranks
from src.agent.planning.transitions import ready_chains, unready_reason
from src.agent.prediction.tchebycheff import compute_tchebycheff
from src.agent.validation.cusum import CusumResult
from src.agent.validation.icp import ICPResult
from src.config.hyperparameters import PARTIAL_DIVERGENCE_BETA, SIZING_HEADROOM_FACTOR
from src.core.models import (
    SWAP_BUDGET_ACTIONS,
    ActionType,
    EvidenceMetric,
    EvidenceRow,
    Plan,
    PlanAction,
    RankPlanningView,
    deployment_ladder_identity,
    deployment_rank_identity,
    env_gpu_type,
)
from src.deployment_x import (
    assemble_deployment_x,
    build_deployment_x,
    build_deployment_x_index,
)
from src.orchestrator.plan_export import (
    RouteConfirmation,
    export_cluster_plans,
    store_placement_intent,
)
from src.system.infra.metrics.base import RankKey, RankObservations
from src.system.infra.resource_map import current_ranks, placement_environment
from tandemn.resourcemap.v1alpha1 import resource_map_pb2

log = logging.getLogger("koi.fsm")

_DEPLOYMENT_GRACE_TICKS = 1
_DEPLOYMENT_RETRY_BACKOFF_TICKS = 1
_DEPLOYMENT_MAX_ATTEMPTS = 3
_ACCEPTED = {"accepted", "created", "applied", "ready"}
_REJECTED = {"failed", "rejected", "error"}
_FAILED_ATTEMPTS = {"executor_rejected", "partially_rejected"}
_UNMATERIALIZED_ATTEMPTS = _FAILED_ATTEMPTS | {"timed_out", "launch_failed"}
# Consecutive ticks of zero throughput with a backlog before a shape is declared
# dead - the same two-tick bar health uses before a degraded job becomes
# rehabilitation-eligible.
_DEAD_SHAPE_STREAK_TICKS = 2
# Ticks after the last starved observation before a dead shape may be tried
# again. Every stall seen so far was a fixed property of the shape, so the mark
# is long-lived, but not permanent: an engine or catalog fix mid-run gets one
# more chance an hour later, and a repeat stall re-arms the mark from scratch.
_DEAD_SHAPE_RETRY_TICKS = 12


def _receipt_for_tick(ack, tick):
    revision = ack.get("plan_id", ack.get("plan-id", ack.get("tick")))
    return revision is None or str(revision) in {str(tick), f"plan-{tick}"}


def _matches_receipt(ack, cluster_id, job_id, rank_id):
    cluster = ack.get("cluster_id", ack.get("cluster-id", ack.get("cluster")))
    job = ack.get("job_id", ack.get("job-id"))
    rank = ack.get("rank_id", ack.get("rank-id"))
    # Rank IDs are job-local. A bare rank ID cannot identify an acknowledged action.
    return (
        cluster in (None, cluster_id)
        and job in (None, job_id)
        and (rank is None or (job == job_id and rank == rank_id))
    )


class FSMState(Enum):
    S0_ENTER_TICK = "S0_ENTER_TICK"
    S1_OBSERVE = "S1_OBSERVE"
    S2_VALIDATE = "S2_VALIDATE"
    S3_SLOW_UPDATE = "S3_SLOW_UPDATE"
    S4_AGENTIC_PLAN = "S4_AGENTIC_PLAN"
    S5_VALIDATE_PLAN = "S5_VALIDATE_PLAN"
    S6_DEPLOY = "S6_DEPLOY"
    S7_EXIT_TICK = "S7_EXIT_TICK"
    ABORT = "ABORT"


@dataclass(frozen=True)
class _StartupObservation:
    counter: int
    reports: int


@dataclass
class TickContext:
    """Per-tick scratch space carrying every artifact a tick produces.

    Everything needed to trace, replay, and debug one tick lives here:
    the snapshot, the rank observations, the evidence rows written, the
    candidate and validated plans, per-state durations, and
    the failure record when a tick aborts.
    """

    tick: int
    tick_started_at: float = 0.0
    telemetry_start: datetime | None = None
    telemetry_end: datetime | None = None

    cluster_snapshot: Any = None
    telemetry: dict[RankKey, RankObservations] = field(default_factory=dict)
    telemetry_diagnostics: dict[str, Any] = field(default_factory=dict)
    deployment_x: Any = None
    evidence_rows: list[Any] = field(default_factory=list)
    mechanism_diagnostics: list[dict[str, Any]] = field(default_factory=list)
    confidence_diagnostics: list[dict[str, Any]] = field(default_factory=list)
    slow_update_diagnostics: dict[str, Any] = field(default_factory=dict)
    new_slow_state: Any = None
    planning_settings: SlowState | None = field(default=None, init=False)
    planning_failure: list[str] = field(default_factory=list, init=False)
    candidate_plan: Any = None
    validated_plan: Any = None
    plan_exports: dict[str, str] = field(default_factory=dict)
    deploy_acks: list[dict[str, Any]] = field(default_factory=list)
    deployment_reconciliation: list[dict[str, Any]] = field(default_factory=list)
    active_health: dict[str, dict[str, Any]] = field(default_factory=dict)

    s5_repair_count: int = 0
    max_s5_repairs: int = 1

    state_durations_ms: dict[str, float] = field(default_factory=dict)
    state_history: list[FSMState] = field(default_factory=list)

    error: Exception | None = None
    aborted_from_state: FSMState | None = None


class _MechanismBundle:
    """Cusum-facing view of a mechanism: its V and Y variable bundles.

    Mechanism stores edge_ids only; the bundles are derived through the
    CandidateGraph. Mechanisms are immutable once admitted, so TickRunner
    caches one bundle per mechanism_id for the runner's lifetime.
    """

    def __init__(self, mechanism, candidate_graph):
        self.mechanism_id = mechanism.mechanism_id
        self.edge_ids = list(mechanism.edge_ids)
        edges = [
            candidate_graph.edge_table[eid]
            for eid in mechanism.edge_ids
            if eid in candidate_graph.edge_table
        ]
        v_names = {e.dst for e in edges if e.dst_type == "V"}
        v_names |= {e.src for e in edges if e.src_type == "V"}
        self.bundle_v_variables = sorted(v_names)
        self.bundle_y_outcomes = sorted({e.dst for e in edges if e.dst_type == "Y"})


class TickRunner:
    """One global TickRunner; run_tick(tick_id) drives one full tick.

    should_stop ends the terminal wait without interrupting active states.

    Telemetry supplies measured V/Y. The frozen snapshot supplies deployment X
    and any associated prediction metadata.

    Args:
        evidence_store: Append-only EvidenceRow ledger (EvidenceService).
        telemetry: Federated collector called with the saved window and snapshot.
        cusum: Cusum instance (V and Y trajectory drift).
        icp: ICP instance (per-edge invariance).
        quadrant_validator: QuadrantValidator (two-verdict classify).
        confidence_service: The single Beta(alpha, beta) writer.
        slow_loop: SlowLoop instance.
        dro: DRO instance.
        mechanism_registry: MechanismRegistry.
        resource_map: Cluster state service with
            snapshot_resource_map(tick), snapshot_resource_state(tick), and build_keep_all_plan(snapshot).
        agent: KoiAgentHarness (run_agent_loop / receive_validator_feedback).
        plan_validator: Validator with val_plan(plan, cluster_snapshot,
            slow_state) -> result(.feasible, .violations).
        candidate_graph: CandidateGraph; defaults to the one inside
            confidence_service.
        trace_logger: Optional sink with persist_tick(ctx).
        tick_interval_sec: Tick period; S7 sleeps the remainder.
        recalibrate_every: Meta-cadence (ticks) for CUSUM (delta, h)
            recalibration. 0 disables.
        plan_dir: Root for one current plan.yaml per cluster.
    """

    def __init__(
        self,
        *,
        evidence_store,
        telemetry,
        cusum,
        icp,
        quadrant_validator,
        confidence_service,
        slow_loop,
        dro,
        mechanism_registry,
        resource_map,
        agent,
        plan_validator,
        candidate_graph=None,
        trace_logger=None,
        tick_interval_sec: int = 300,
        recalibrate_every: int = 100,
        pool=None,
        plan_dir: str | Path = "plans",
    ):
        self.evidence_store = evidence_store
        self.telemetry = telemetry
        self.cusum = cusum
        self.icp = icp
        self.qv = quadrant_validator
        self.confidence_service = confidence_service
        self.slow_loop = slow_loop
        self.dro = dro
        self.mechanism_registry = mechanism_registry
        self.resource_map = resource_map
        self.agent = agent
        self.plan_validator = plan_validator
        self.plan_dir = Path(plan_dir)
        self._route_confirmations: dict[str, RouteConfirmation] = {}
        self._pool = pool
        self.candidate_graph = candidate_graph or getattr(
            confidence_service, "candidate_graph", None
        )
        self.trace = trace_logger
        self.tick_interval_sec = int(tick_interval_sec)
        self.should_stop: Callable[[], bool] | None = None
        self.recalibrate_every = int(recalibrate_every)

        self._bundle_cache: dict[str, _MechanismBundle] = {}
        self._last_submission_tick: int | None = None
        self._last_swap_count = 0
        self._last_active_count = 0
        self._deployment_ledger: dict[str, dict[str, Any]] = {}
        self._startups: dict[tuple, _StartupObservation] = {}
        self._prediction_ledger: dict[RankKey, RankPlanningView] = {}
        self._health_state: dict[str, dict[str, Any]] = {}
        # Run-lifetime memory of shapes that launched and served nothing under
        # load, keyed (model_id, gpu_type, tp, pp). Surfaced on job descriptors
        # as observed_dead_shapes so neither the candidate builder nor the LLM
        # proposes them again this run.
        self._dead_shapes: dict[tuple[str, str, int, int], dict[str, Any]] = {}
        # Consecutive starved ticks per (job, rank). A shape is only declared dead
        # after _DEAD_SHAPE_STREAK_TICKS in a row, so a warm-up or a one-tick
        # blip never bans it; the mark clears again if any rank of that shape
        # later serves.
        self._starved_streaks: dict[tuple[str, str], int] = {}

    # ------------------------------------------------------------------
    # Entry point
    # ------------------------------------------------------------------

    def run_tick(self, tick_id: int) -> TickContext:
        """Drive the FSM from S0 to S7 (or ABORT) for one tick.

        Every state is duration-instrumented; any unhandled exception
        captures the error, aborts into the keep-all fallback, and still
        persists the trace.

        Args:
            tick_id: Monotonic tick id.

        Returns:
            The TickContext with all per-state artifacts.
        """
        ctx = TickContext(tick=tick_id, tick_started_at=time.time())
        state = FSMState.S0_ENTER_TICK

        while state not in (FSMState.S7_EXIT_TICK, FSMState.ABORT):
            ctx.state_history.append(state)
            t0 = time.time()
            try:
                next_state = self._dispatch(state, ctx)
            except Exception as exc:
                log.exception("FSM error in %s at tick %d", state.value, tick_id)
                ctx.error = exc
                ctx.aborted_from_state = state
                next_state = FSMState.ABORT
            finally:
                ctx.state_durations_ms[state.value] = (time.time() - t0) * 1000.0
                self._persist_state(state, ctx)
            state = next_state

        ctx.state_history.append(state)
        if state == FSMState.ABORT:
            self._handle_abort(ctx)
        else:
            self._handle_s7(ctx)
        return ctx

    def _dispatch(self, state: FSMState, ctx: TickContext) -> FSMState:
        """Route to the handler for the current state."""
        handlers = {
            FSMState.S0_ENTER_TICK: self.S0,
            FSMState.S1_OBSERVE: self.S1,
            FSMState.S2_VALIDATE: self.S2,
            FSMState.S3_SLOW_UPDATE: self.S3,
            FSMState.S4_AGENTIC_PLAN: self.S4,
            FSMState.S5_VALIDATE_PLAN: self.S5,
            FSMState.S6_DEPLOY: self.S6,
        }
        return handlers[state](ctx)

    def _persist_state(self, state: FSMState, ctx: TickContext) -> None:
        """Persist optional per-state debug events without affecting the FSM."""
        sink = getattr(self.trace, "persist_state", None)
        if not callable(sink):
            return
        try:
            sink(state, ctx)
        except Exception:
            log.exception("state trace persist failed for %s at tick %d", state.value, ctx.tick)

    # ------------------------------------------------------------------
    # S0 - S6
    # ------------------------------------------------------------------

    def S0(self, ctx: TickContext) -> FSMState:
        """Assign the telemetry window and freeze the snapshot for all later states."""
        if self._pool is not None:
            # This puts the timestamp in the store saying that
            # "HEY the tick started at XXXXXXX timestamp!""
            ctx.telemetry_start, ctx.telemetry_end = self._load_telemetry_window(ctx.tick)
        self.resource_map.snapshot_resource_map(ctx.tick)
        ctx.cluster_snapshot = self.resource_map.snapshot_resource_state(ctx.tick)
        for job_id, job in ctx.cluster_snapshot.job_intents.items():
            for rank_id, entry in job.ranks.items():
                if entry.resource_state is None:
                    continue
                cached = self._prediction_ledger.get((job_id, rank_id))
                if cached and (cached.planning.prediction_lineage or {}).get(
                    "x_features"
                ) == build_deployment_x(
                    assemble_deployment_x(
                        snapshot=ctx.cluster_snapshot, job_id=job_id, placement=entry.placement
                    )
                ):
                    entry.planning = copy.deepcopy(cached.planning)
        ctx.deployment_reconciliation = self._reconcile_deployments(ctx)
        self._annotate_dead_shapes(ctx)
        return FSMState.S1_OBSERVE

    def _load_telemetry_window(self, tick: int) -> tuple[datetime, datetime]:
        end = datetime.now(UTC)
        # TODO (hetarth): After the EvidenceRow migration, derive telemetry_start from
        # the end of the last successfully persisted evidence window.
        start = end - timedelta(seconds=self.tick_interval_sec)
        with self._pool.connection() as conn:
            row = conn.execute(
                """
                INSERT INTO plans (tick, telemetry_start, telemetry_end) VALUES (%s, %s, %s)
                ON CONFLICT (tick) DO NOTHING
                RETURNING telemetry_start, telemetry_end
                """,
                (tick, start, end),
            ).fetchone()
            if row is None:
                row = conn.execute(
                    "SELECT telemetry_start, telemetry_end FROM plans WHERE tick = %s", (tick,)
                ).fetchone()
        return row["telemetry_start"].astimezone(UTC), row["telemetry_end"].astimezone(UTC)

    def S1(self, ctx: TickContext) -> FSMState:
        """Collect rank observations for the saved window and build deployment X."""
        if ctx.telemetry_start is None or ctx.telemetry_end is None:
            raise RuntimeError("S0 must assign a telemetry window before S1")
        ctx.telemetry = self.telemetry.collect_telemetry(
            snapshot=ctx.cluster_snapshot,
            start=ctx.telemetry_start,
            end=ctx.telemetry_end,
        )
        ctx.deployment_x = self._build_deployment_x_index(ctx)
        ctx.telemetry_diagnostics = self._telemetry_diagnostics(ctx)
        return FSMState.S2_VALIDATE

    def S2(self, ctx: TickContext) -> FSMState:
        """Validate observed ranks and write the evidence backbone.

        Per rank: compute residuals; resolve applicable mechanisms
        (committed + scope matches, restricted to bundles fully observable
        in this rank's telemetry); run V-CUSUM and Y-CUSUM per mechanism;
        classify a Q per mechanism; run ICP once per edge in the union of
        applicable bundles; commit one row per reported rank. S3 evaluates the
        immutable decision-time DRO band before feeding this row's residual.

        No Beta updates here - S2 writes evidence, S3 reads it.
        """
        self.resource_map.reconcile_job_statuses(ctx.cluster_snapshot)
        cached_v_params = self.slow_loop.get_sss_cusum_params_v()
        cached_y_params = self.slow_loop.get_sss_cusum_params_y()
        w_t = self.slow_loop.get_sss_wt()
        z_star_t = self.slow_loop.get_sss_z_star_t()
        typical_ranges = self.slow_loop.typical_ranges
        snapshot = ctx.cluster_snapshot
        rows: list[EvidenceRow] = []
        health_samples: dict[str, list[dict[str, float]]] = defaultdict(list)
        starved_streaks: dict[tuple[str, str], int] = {}
        # TODO (hetarth): there should be a more graceful way to
        # store dead shapes and obvious non-tries
        dead_shapes = copy.deepcopy(self._dead_shapes)
        tick_icp_details: dict[str, dict[str, Any]] = {}
        x_fields = getattr(self.candidate_graph, "x", ())

        reported = (
            (job_id, rank_id, job, rank)
            for job_id, job in sorted(snapshot.job_intents.items())
            for rank_id, rank in sorted(job.ranks.items())
            if rank.resource_state is not None
        )
        for job_id, rank_id, job, rank in reported:
            planning = rank.planning
            features = ctx.deployment_x.resolve(job_id, rank_id)
            x = {name: value for name, value in features.items() if name in x_fields}
            x["workload_type"] = features["workload_type"]
            env_label = placement_environment(rank.placement, snapshot)
            phase = resource_map_pb2.WorkloadPhase.Name(rank.resource_state.status.phase)
            row = EvidenceRow(
                tick=ctx.tick,
                job_id=job_id,
                rank_id=rank_id,
                evidence_env_label=env_label,
                job_status=job.job["status"],
                rank_status=phase.removeprefix("WORKLOAD_PHASE_").lower(),
                x_snapshot=x,
                v_predicted=dict(planning.predicted_v or {}),
                y_predicted=dict(planning.predicted_y or {}),
                # TODO (hetarth): Revisit prediction lineage in V1.
                prediction_lineage=planning.prediction_lineage or {},
                mechanism_id=planning.mechanism_id,
                # TODO (hetarth): Have the agent provide a rationale per evidence row.
                reasoning="",
            )
            rows.append(row)
            observations = ctx.telemetry.get((job_id, rank_id))
            if observations is None:
                continue
            v_obs = {
                name: arr
                for name, arr in cast(dict[str, np.ndarray], observations.v).items()
                if len(arr)
            }
            y_obs = {
                name: arr
                for name, arr in cast(dict[str, np.ndarray], observations.y).items()
                if len(arr)
            }
            y_observed_mean = {name: float(np.mean(arr)) for name, arr in y_obs.items() if len(arr)}
            usable_v = {
                name: arr for name, arr in v_obs.items() if name not in observations.partial_fields
            }
            queue_depth = max(
                (float(value) for value in usable_v.get("depth_req_q", ())),
                default=None,
            )
            health_sample = {
                name: value
                for name, value in y_observed_mean.items()
                if name not in observations.partial_fields
            }
            if queue_depth is not None:
                health_sample["depth_req_q"] = queue_depth
            health_samples[job_id].append(health_sample)
            if not v_obs and not y_obs:
                continue

            scoreable = {
                name: value
                for name, value in y_observed_mean.items()
                if name in w_t and name in z_star_t and name in typical_ranges
            }
            if scoreable:
                try:
                    score = compute_tchebycheff(scoreable, w_t, z_star_t, typical_ranges)
                    if math.isfinite(score):
                        row.j_realized = score
                except (TypeError, ValueError, ArithmeticError):
                    log.exception("Could not score evidence row %s", row.key)

            v_pred, y_pred = row.v_predicted, row.y_predicted

            residuals_per_v = self._residuals(usable_v, v_pred)
            comparable_y_obs = {
                name: arr for name, arr in y_obs.items() if name not in observations.partial_fields
            }
            # TODO (hetarth): Re-evaluate these queue rules separately from the evidence migration.
            if job.job["kind"] == "online":
                if queue_depth is None or queue_depth <= 0:
                    comparable_y_obs.pop("throughput_token_per_sec", None)
                # Comparing engine latency to a prediction requires known idle queue conditions.
                if queue_depth is None or queue_depth > 0:
                    comparable_y_obs.pop("p99_ttft_ms", None)
                    comparable_y_obs.pop("p99_tpot_ms", None)
            residuals_per_y = self._residuals(comparable_y_obs, y_pred)
            row.v_observed = self._evidence_metrics(v_obs, observations, residuals_per_v)
            row.y_observed = self._evidence_metrics(y_obs, observations, residuals_per_y)
            # Zero throughput with a backlog is the strongest observation a rank can
            # make: the shape ran and served nothing. Remember it for the run and let
            # it classify below even though no latency could be measured.
            observed_tps = health_sample.get("throughput_token_per_sec")
            starved = (
                observed_tps is not None
                and observed_tps <= 0.0
                and queue_depth is not None
                and queue_depth > 0
            )
            streak_key = (job_id, rank_id)
            # TODO (hetarth): this seems like a hack - not memory safe
            # this cache can keep ever growing and ultimately crash...
            # revisit during making-koirestart-safe PR.
            if starved:
                starved_streaks[streak_key] = self._starved_streaks.get(streak_key, 0) + 1
            elif observed_tps is not None and observed_tps > 0.0:
                self._clear_dead_shape(job.job, env_label, x, dead_shapes)
            dead_rank = starved_streaks.get(streak_key, 0) >= _DEAD_SHAPE_STREAK_TICKS
            if dead_rank and queue_depth is not None:
                self._record_dead_shape(
                    ctx, job_id, rank_id, job.job, env_label, x, queue_depth, dead_shapes
                )

            applicable = self._applicable_mechanisms(
                features,
                planning.mechanism_id,
                diagnostics=ctx.mechanism_diagnostics,
                job_id=job_id,
                rank_id=rank_id,
            )

            v_params = self._resolve_cusum_params(residuals_per_v, cached_v_params)
            y_params = self._resolve_cusum_params(residuals_per_y, cached_y_params)

            cusum_per_mech: dict[str, Any] = {}
            q_per_mech: dict[str, Any] = {}
            touched_edge_ids: set = set()
            rank_diagnostics: list[dict[str, Any]] = []

            for mech in applicable:
                bundle = self._bundle(mech)
                missing = self._missing_bundle_inputs(bundle, v_obs, v_pred, y_obs, y_pred)
                available_v = [
                    name for name in bundle.bundle_v_variables if name in residuals_per_v
                ]
                available_y = [name for name in bundle.bundle_y_outcomes if name in residuals_per_y]
                missing["v_unusable"] = [
                    name for name in bundle.bundle_v_variables if name not in residuals_per_v
                ]
                missing["y_unusable"] = [
                    name for name in bundle.bundle_y_outcomes if name not in residuals_per_y
                ]
                v_verdict = (
                    self.cusum.cusum_per_bundle(available_v, v_obs, v_pred, v_params)
                    if available_v
                    else CusumResult.MATCHED
                    if not bundle.bundle_v_variables
                    else None
                )
                y_verdict = (
                    self.cusum.cusum_per_bundle(available_y, y_obs, y_pred, y_params)
                    if available_y
                    else CusumResult.MATCHED
                    if not bundle.bundle_y_outcomes
                    else None
                )
                if v_verdict is not None or y_verdict is not None:
                    cusum_per_mech[mech.mechanism_id] = (v_verdict, y_verdict)
                # A dead rank completes no requests, so its latency outcomes cannot
                # be measured. That absence is the divergence, not missing data:
                # let the diverged throughput classify the mechanism instead of
                # leaving it unlabelled tick after tick.
                y_keys = {"y_observed", "y_predicted", "y_unusable"}
                v_complete = not any(value for key, value in missing.items() if key not in y_keys)
                y_complete = not any(missing.get(key) for key in y_keys) or (
                    dead_rank and y_verdict is CusumResult.DIVERGED
                )
                fully_observable = v_complete and y_complete
                q_per_mech[mech.mechanism_id] = (
                    self.qv.classify_quadrant(v_verdict, y_verdict) if fully_observable else None
                )
                observable_edges = self._observable_edge_ids(
                    bundle, set(available_v), set(available_y)
                )
                touched_edge_ids.update(observable_edges)
                diagnostic_status = (
                    "evaluated"
                    if fully_observable
                    else "partially_evaluated"
                    if v_verdict is not None or y_verdict is not None
                    else "unobservable"
                )
                rank_diagnostics.append(
                    {
                        "job_id": job_id,
                        "rank_id": rank_id,
                        "mechanism_id": mech.mechanism_id,
                        "status": diagnostic_status,
                        "missing": missing,
                        "cusum": {
                            "V": self._cusum_axis_diagnostics(available_v, v_obs, v_pred, v_params),
                            "Y": self._cusum_axis_diagnostics(available_y, y_obs, y_pred, y_params),
                        },
                        "v_verdict": getattr(v_verdict, "value", v_verdict),
                        "y_verdict": getattr(y_verdict, "value", y_verdict),
                        "q_label": q_per_mech[mech.mechanism_id],
                        "_edge_ids": observable_edges,
                    }
                )

            icp_per_edge: dict[str, Any] = {}
            icp_diagnostics: dict[str, dict[str, Any]] = {}
            for edge_id in sorted(touched_edge_ids):
                edge = self._resolve_edge(edge_id)
                if edge is None:
                    continue
                if edge_id not in tick_icp_details:
                    tick_icp_details[edge_id] = self.icp.compute_icp_details_per_edge(
                        edge=edge,
                        evidence_store=self.evidence_store,
                        before_tick=ctx.tick,
                    )
                details = tick_icp_details[edge_id]
                icp_per_edge[edge_id] = details["result"]
                icp_diagnostics[edge_id] = details

            for diagnostic in rank_diagnostics:
                edge_ids = diagnostic.pop("_edge_ids", [])
                if edge_ids:
                    diagnostic["icp"] = [icp_diagnostics[edge_id] for edge_id in edge_ids]
            ctx.mechanism_diagnostics.extend(rank_diagnostics)

            row.mechanism_ids = [m.mechanism_id for m in applicable]
            row.cusum_per_mechanism = cusum_per_mech
            row.q_label_per_mechanism = q_per_mech
            row.icp_result_per_edge = icp_per_edge

        self.evidence_store.write_tick(rows)
        ctx.evidence_rows = rows
        self._starved_streaks = starved_streaks
        self._dead_shapes = dead_shapes
        ctx.active_health = self._update_active_health(ctx, health_samples)

        return FSMState.S3_SLOW_UPDATE

    # TODO (hetarth): revisit restart safety here: if S2 write to DB fails
    # S3 does not run. It shoulnt be this fragile.
    def S3(self, ctx: TickContext) -> FSMState:
        """Commit the prepared learning changes before making them visible."""
        # TODO (hetarth): document this behavior - first, save the state of the slow loop
        # (staging) and then committing to DB and then resuming. Important restart behavior.
        staged = copy.copy(self)
        staged.confidence_service = self.confidence_service.stage_updates()
        staged.mechanism_registry = staged.confidence_service.mechanism_registry
        staged.dro = copy.deepcopy(self.dro)
        staged.slow_loop = copy.copy(self.slow_loop)
        staged.slow_loop.state = copy.deepcopy(self.slow_loop.state)
        staged.slow_loop.dro = staged.dro
        prepared = copy.copy(ctx)
        did_confidence_update = staged._update_learning(prepared)
        with self._pool.connection() as conn, conn.transaction():
            if did_confidence_update:
                staged.confidence_service.save(conn)
            self.evidence_store.save_fleet_settings(conn, prepared.new_slow_state)

        self.confidence_service.publish(staged.confidence_service)
        self.dro.publish(staged.dro)
        self.slow_loop.state = prepared.new_slow_state
        self.slow_loop.target_swap_rate = staged.slow_loop.target_swap_rate
        self.slow_loop.target_slope = staged.slow_loop.target_slope
        ctx.new_slow_state = prepared.new_slow_state
        ctx.confidence_diagnostics = prepared.confidence_diagnostics
        ctx.slow_update_diagnostics = prepared.slow_update_diagnostics
        if ctx.slow_update_diagnostics["cusum_recalibration"]["ran"]:
            log.info("CUSUM (delta, h) recalibrated at tick %d", ctx.tick)
        return FSMState.S4_AGENTIC_PLAN

    def restore_learning(self) -> None:
        """Restore S3 settings, DRO history, and the last completed scheduled fit."""
        saved = self.evidence_store.get_fleet_settings()
        if saved is None:
            return
        saved.w_t = dict(self.slow_loop.default_weights)
        self.slow_loop.state = saved
        self.dro.epsilon = saved.epsilon_dro
        fit_tick = self.evidence_store.last_fit_tick(self.recalibrate_every)
        history_tick = fit_tick if fit_tick is not None else saved.tick
        self.dro.restore_residual_history(
            self.evidence_store.completed_y_history(history_tick, self.dro.residual_capacity)
        )
        if fit_tick is not None:
            self.slow_loop.recalibrate_cusum_params(tick=fit_tick)
        if history_tick != saved.tick:
            self.dro.restore_residual_history(
                self.evidence_store.completed_y_history(saved.tick, self.dro.residual_capacity)
            )

    def _settings_for_tick(self, ctx: TickContext) -> SlowState:
        if ctx.planning_settings is not None:
            return ctx.planning_settings
        settings = self.evidence_store.get_fleet_settings(ctx.tick)
        if settings is None:
            raise RuntimeError(f"Missing fleet settings for tick {ctx.tick}")
        settings.w_t = dict(self.slow_loop.default_weights)
        # These diagnostics are not settings and are only available in the current tick.
        if ctx.new_slow_state is not None and ctx.new_slow_state.tick == ctx.tick:
            if ctx.new_slow_state.w_t:
                settings.w_t = dict(ctx.new_slow_state.w_t)
            settings.regret_slope = ctx.new_slow_state.regret_slope
            settings.q1_rate = ctx.new_slow_state.q1_rate
            settings.observed_swap_rate = ctx.new_slow_state.observed_swap_rate
            settings.observed_coverage = ctx.new_slow_state.observed_coverage
        ctx.planning_settings = settings
        return settings

    def _update_learning(self, ctx: TickContext) -> bool:
        """Apply the learning updates, then refresh the slow-loop knobs.

        Part 1 - Evaluate decision-time DRO coverage, then append every
        current residual to DRO history.

        Part 2 - Beta fan-out: every decided (row, mechanism) pair updates
        that mechanism's Beta and the Betas of ITS edges, with the edge
        delta modulated by that edge's ICP result. An edge shared by
        several applicable mechanisms receives one update per mechanism
        context - each context is independent evidence about the edge.
        ConfidenceService also records env coverage and recency (single
        writer for all confidence state).

        Part 3 - SlowLoop.slow_update_all receives coverage, the observed
        swap rate (recorded by last tick's S6), the R2 gradient (v0 stub),
        and annealed targets.

        Part 4 - meta cadence: CUSUM (delta, h) recalibration from
        accumulated residual history every recalibrate_every ticks.
        """
        ctx.confidence_diagnostics = []
        slow_before = self._slow_state_snapshot()
        coverage = self._observed_coverage_details(ctx)
        for row in ctx.evidence_rows:
            comparable_y = set(row.residuals_per_y)
            self.dro.append_residual_history(
                pred_y={
                    name: float(np.mean(value))
                    for name, value in row.y_predicted.items()
                    if name in comparable_y
                },
                obs_y={
                    name: value
                    for name, value in row.y_observed_mean.items()
                    if name in comparable_y
                },
            )

        did_confidence_update = False
        for row in ctx.evidence_rows:
            for mid, q in row.q_label_per_mechanism.items():
                if q is None:
                    verdicts = row.cusum_per_mechanism.get(mid) or ()
                    if any(
                        getattr(verdict, "value", verdict) == "diverged" for verdict in verdicts
                    ):
                        try:
                            mechanism = self.mechanism_registry.get_mechanism(mid)
                        except KeyError:
                            continue
                        observable_edges = self._observable_edge_ids(
                            self._bundle(mechanism),
                            set(row.residuals_per_v),
                            set(row.residuals_per_y),
                            include_v=any(
                                getattr(verdict, "value", verdict) == "diverged"
                                for verdict in verdicts[:1]
                            ),
                            include_y=any(
                                getattr(verdict, "value", verdict) == "diverged"
                                for verdict in verdicts[1:2]
                            ),
                        )
                        apply_partial = getattr(
                            self.confidence_service, "apply_partial_divergence", None
                        )
                        if not callable(apply_partial):
                            continue
                        apply_partial(
                            mid,
                            observable_edges,
                            PARTIAL_DIVERGENCE_BETA,
                            icp_results=row.icp_result_per_edge,
                            env_label=row.evidence_env_label,
                            tick=ctx.tick,
                        )
                        did_confidence_update = True
                        ctx.confidence_diagnostics.append(
                            {
                                "evidence_key": row.key,
                                "job_id": row.job_id,
                                "rank_id": row.rank_id,
                                "mechanism_id": mid,
                                "q_label": None,
                                "partial_divergence": True,
                                "observable_edges": observable_edges,
                                "beta_delta": PARTIAL_DIVERGENCE_BETA,
                            }
                        )
                    continue
                mechanism_before = self._mechanism_confidence_snapshot(mid)
                mechanism_delta = self.confidence_service.get_delta_c_mechanism(q)
                self.confidence_service.apply_delta_c_mechanism(
                    mid, q, env_label=row.evidence_env_label, tick=ctx.tick
                )
                did_confidence_update = True
                diagnostic = {
                    "evidence_key": row.key,
                    "job_id": row.job_id,
                    "rank_id": row.rank_id,
                    "mechanism_id": mid,
                    "q_label": getattr(q, "value", q),
                    "mechanism": {
                        "before": mechanism_before,
                        "delta": self._confidence_delta(mechanism_delta),
                        "after": self._mechanism_confidence_snapshot(mid),
                    },
                    "edges": [],
                }
                try:
                    mech = self.mechanism_registry.get_mechanism(mid)
                except KeyError:
                    log.warning("row %s references unknown mechanism %s", row.key, mid)
                    ctx.confidence_diagnostics.append(diagnostic)
                    continue
                for edge_id in mech.edge_ids:
                    icp_result = row.icp_result_per_edge.get(edge_id, ICPResult.UNDECIDED)
                    edge_before = self._edge_confidence_snapshot(edge_id)
                    edge_delta = self.confidence_service.get_delta_c_edge(q, icp_result)
                    self.confidence_service.apply_delta_c_edge(
                        edge_id, q, icp_result, env_label=row.evidence_env_label, tick=ctx.tick
                    )
                    diagnostic["edges"].append(
                        {
                            "edge_id": edge_id,
                            "icp_result": getattr(icp_result, "value", icp_result),
                            "before": edge_before,
                            "delta": self._confidence_delta(edge_delta),
                            "after": self._edge_confidence_snapshot(edge_id),
                        }
                    )
                ctx.confidence_diagnostics.append(diagnostic)

        observed_swap_rate = self._observed_swap_rate(ctx)
        r2_gradient = self._r2_gradient(ctx)
        target_overrides = self.slow_loop.anneal_targets(ctx.tick)
        dro_before = self._dro_parameters()
        ctx.new_slow_state = self.slow_loop.slow_update_all(
            tick=ctx.tick,
            observed_swap_rate=observed_swap_rate,
            observed_coverage=coverage["value"],
            r2_gradient=r2_gradient,
            target_overrides=target_overrides,
        )

        recalibration = {"ran": False}
        if self.recalibrate_every > 0 and ctx.tick > 0 and ctx.tick % self.recalibrate_every == 0:
            recalibration = {
                "ran": True,
                "before_v": slow_before.get("cusum_params_v", {}),
                "before_y": slow_before.get("cusum_params_y", {}),
            }
            params_v, params_y = self.slow_loop.recalibrate_cusum_params(tick=ctx.tick)
            recalibration["after_v"] = params_v
            recalibration["after_y"] = params_y

        ctx.slow_update_diagnostics = {
            "inputs": {
                "observed_swap_rate": observed_swap_rate,
                "observed_coverage": coverage["value"],
                "r2_gradient": r2_gradient,
                "target_overrides": target_overrides,
            },
            "before": slow_before,
            "after": self._slow_state_snapshot(),
            "dro": {
                "before": dro_before,
                "after": self._dro_parameters(),
                "coverage": coverage,
            },
            "cusum_recalibration": recalibration,
        }

        return did_confidence_update

    def S4(self, ctx: TickContext) -> FSMState:
        """Run the selected harness or resume its repair with the same S3 policy."""
        if not ctx.s5_repair_count and callable(getattr(type(self.agent), "begin_tick", None)):
            interval = getattr(self, "tick_interval_sec", 0)
            remaining = None
            if interval > 0 and ctx.tick_started_at:
                remaining = time.monotonic() + max(
                    0, interval - (time.time() - ctx.tick_started_at)
                )
            self.agent.begin_tick(
                deadline=remaining,
                telemetry_start=ctx.telemetry_start,
                telemetry_end=ctx.telemetry_end,
            )
        ctx.candidate_plan = self.agent.run_agent_loop(
            cluster_snapshot=ctx.cluster_snapshot,
            slow_state=self._settings_for_tick(ctx),
            evidence_store=self.evidence_store,
            mechanism_registry=self.mechanism_registry,
            tick=ctx.tick,
        )
        return FSMState.S5_VALIDATE_PLAN

    def S5(self, ctx: TickContext) -> FSMState:
        """Validate the candidate plan; repair once; fall back to keep-all.

        A None candidate (harness produced nothing usable) skips straight
        to the fallback. Violations from the first failure go back to the
        agent for one repair iteration; a second failure keeps the running
        cluster untouched and defers pending jobs.
        """
        slow_state = self._settings_for_tick(ctx)
        if ctx.candidate_plan is None:
            log.error("S4 returned no plan at tick %d; keep-all fallback", ctx.tick)
            ctx.planning_failure = ["no valid complete target"]
            if callable(getattr(type(self.agent), "close_session", None)):
                self.agent.close_session(None)
            ctx.validated_plan = self._fallback_keep_all(ctx)
            return FSMState.S6_DEPLOY

        result = self.plan_validator.val_plan(
            plan=ctx.candidate_plan,
            cluster_snapshot=ctx.cluster_snapshot,
            slow_state=slow_state,
        )
        violations = [] if result.feasible else list(result.violations)
        if isinstance(ctx.candidate_plan, FleetPlan):
            violations.extend(
                self.agent.validate_decision(ctx.candidate_plan, ctx.cluster_snapshot, slow_state)
            )
        elif callable(getattr(type(self.agent), "validate_decision", None)):
            violations.append("search requires a sealed fleet decision")
        if result.feasible and not violations:
            ctx.validated_plan = ctx.candidate_plan
            if isinstance(ctx.validated_plan, FleetPlan):
                self.agent.close_session(ctx.validated_plan)
            return FSMState.S6_DEPLOY

        if ctx.s5_repair_count < ctx.max_s5_repairs:
            ctx.s5_repair_count += 1
            log.info(
                "S5 infeasible at tick %d; repair %d: %s",
                ctx.tick,
                ctx.s5_repair_count,
                violations,
            )
            self.agent.receive_validator_feedback(violations)
            return FSMState.S4_AGENTIC_PLAN

        log.warning(
            "S5 still infeasible after %d repair(s) at tick %d: %s; keep-all",
            ctx.max_s5_repairs,
            ctx.tick,
            violations,
        )
        ctx.planning_failure = violations or ["validator rejected the repaired decision"]
        if callable(getattr(type(self.agent), "close_session", None)):
            self.agent.close_session(None)
        ctx.validated_plan = self._fallback_keep_all(ctx)
        return FSMState.S6_DEPLOY

    def S6(self, ctx: TickContext) -> FSMState:
        """Publishing YAML creates no deployment or learning feedback."""
        plan = ctx.validated_plan
        if not ctx.planning_failure and plan is not None:
            if isinstance(plan, FleetPlan) and plan.operator_blockers:
                log.warning("tick=%s cluster export blocked: %s", ctx.tick, plan.operator_blockers)
            else:
                if plan.tick != ctx.tick:
                    raise ValueError("cannot publish a plan from a different tick")
                if isinstance(plan, FleetPlan) and getattr(self, "_pool", None):
                    store_placement_intent(self._pool, plan)
                acks = self._submit_plan(plan, ctx=ctx)
                if acks is not None:
                    self._process_receipts(ctx, acks)
        persist_tick = getattr(self.trace, "persist_tick", None)
        if callable(persist_tick):
            try:
                persist_tick(ctx)
            except Exception:
                log.exception("trace persist failed at tick %d", ctx.tick)
        return FSMState.S7_EXIT_TICK

    def _submit_plan(self, plan: Plan, *, ctx: TickContext) -> list[dict[str, Any]] | None:
        """Export desired state. A future Kubernetes transport can return scoped receipts."""
        if isinstance(plan, FleetPlan):
            if plan.operator_warnings:
                log.info("tick=%s operator compatibility: %s", plan.tick, plan.operator_warnings)
            ctx.plan_exports = export_cluster_plans(
                plan, ctx.cluster_snapshot, self.plan_dir, self._route_confirmations
            )
        return None

    def confirm_routing(self, job_id, plan_id, shares, *, drained_rank_ids=()):
        """Record the global router's actual cutover, never a proposed traffic split."""
        previous = self._route_confirmations.get(job_id)
        if previous is not None and previous.plan_id > plan_id:
            return
        self._route_confirmations[job_id] = RouteConfirmation(
            plan_id, dict(shares), frozenset(drained_rank_ids)
        )

    def _process_receipts(self, ctx, acks):
        if not acks or any(ack.get("status") not in _ACCEPTED | _REJECTED for ack in acks):
            raise ValueError("plan submission returned no definitive acknowledgement")
        ctx.deploy_acks = [ack for ack in acks if _receipt_for_tick(ack, ctx.tick)]
        if not ctx.deploy_acks:
            return
        attempts = self._record_deployment_requests(ctx)
        accepted = self._record_deployment_acks(attempts, ctx.deploy_acks, ctx.tick)
        if not accepted and any(ack["status"] in _REJECTED for ack in ctx.deploy_acks):
            raise RuntimeError("plan submission rejected")
        self._record_prediction_ledger(ctx, accepted)
        confirmed = {
            jid
            for jid, _ in attempts
            if self._deployment_ledger[jid]["attempt_details"][-1]["state"] == "acknowledged"
        }
        if attempts and not confirmed:
            return
        active_ids = {view.job["job_id"] for view in ctx.cluster_snapshot.active_jobs()}
        self._last_active_count = len(active_ids)
        self._last_swap_count = sum(
            action.type in SWAP_BUDGET_ACTIONS
            and action.job_id in active_ids
            and action.job_id in confirmed
            for action in ctx.validated_plan.actions
        )
        self._last_submission_tick = ctx.tick

    def _observed_swap_rate(self, ctx: TickContext) -> float | None:
        """Use the previous tick's accepted plan; an unsent tick is not a zero-swap plan."""
        if self._last_submission_tick == ctx.tick - 1 and self._last_active_count:
            return self._last_swap_count / self._last_active_count
        return None

    def _startup_grace(self, snapshot, job_id):
        """Never time out a cold start before the catalog's minimum warmup."""
        view = snapshot.job_intents.get(job_id)
        if view is None:
            return _DEPLOYMENT_GRACE_TICKS
        catalog = snapshot.model_catalogs.get(view.job["model_id"], {})
        warmup = catalog.get("min_chain_warmup_time")
        if not warmup or not math.isfinite(warmup) or self.tick_interval_sec <= 0:
            return _DEPLOYMENT_GRACE_TICKS
        return max(_DEPLOYMENT_GRACE_TICKS, math.ceil(warmup / self.tick_interval_sec))

    def _observe_startups(self, ctx):
        """Track only continuously observed, zero-ready ranks, even without a transport receipt."""
        snapshot = ctx.cluster_snapshot
        previous = getattr(self, "_startups", {})
        self._startups = {}
        if snapshot is None or not snapshot.job_intents:
            return
        held = {jid for jid, view in snapshot.job_intents.items() if view.held}
        self._startups = {k: v for k, v in previous.items() if k[0] in held}
        counters = {c.cluster.cluster_id: c.logical_counter for c in snapshot.schedulable_clusters}
        for jid, view in snapshot.job_intents.items():
            if view.held or not view.active_intent:
                continue
            request = self._deployment_ledger.get(jid, {})
            for rank in committed_ranks(view):
                p = rank.placement
                rid = p.rank_id
                if not rid or p.cluster_id not in counters:
                    continue
                view.replacement_reason_by_rank.pop(rid, None)
                reason = unready_reason(rank)
                if not reason:
                    continue
                if reason != "starting":
                    view.replacement_reason_by_rank[rid] = reason
                    continue
                identity = deployment_rank_identity(p)
                key = (jid, rid, identity)
                counter = counters[p.cluster_id]
                watch = previous.get(key)
                if watch is None:
                    # An acknowledged request anchors the first interval. Without one,
                    # the first observed STARTING report establishes the baseline.
                    matched = request.get("rank_shapes", {}).get(rid) == identity
                    watch = _StartupObservation(counter, int(matched))
                elif counter > watch.counter:
                    watch = _StartupObservation(counter, watch.reports + 1)
                self._startups[key] = watch
                if (
                    watch.reports
                    > self._startup_grace(snapshot, jid) + _DEPLOYMENT_RETRY_BACKOFF_TICKS
                ):
                    view.replacement_reason_by_rank[rid] = "startup_timeout"

    def _reconcile_deployments(self, ctx: TickContext) -> list[dict[str, Any]]:
        """Compare prior PLACE/SWAP requests with the next frozen active snapshot."""
        self._observe_startups(ctx)
        if not self._deployment_ledger:
            return []
        snapshot = ctx.cluster_snapshot
        active_jobs = snapshot.active_jobs() if snapshot is not None else []
        active_ranks: dict[str, set[str]] = defaultdict(set)
        active_shapes: dict[str, dict[str, tuple]] = {}
        active_shares: dict[str, dict[str, float]] = defaultdict(dict)
        for view in active_jobs:
            jid = view.job["job_id"]
            active_shapes[jid] = {}
            for entry in view.active_ranks():
                rank = entry.placement
                if ready_chains(entry) < rank.min_chains:
                    continue
                rank_id = rank.rank_id
                if rank_id:
                    active_ranks[jid].add(str(rank_id))
                    active_shapes[jid][rank_id] = deployment_rank_identity(rank)
                    if rank.rank_traffic_share is not None:
                        active_shares[jid][rank_id] = rank.rank_traffic_share
        reconciled = []
        completed = []
        for jid, request in self._deployment_ledger.items():
            view = snapshot.job_intents.get(jid)
            if view is not None and view.held:
                continue
            if view is not None and (
                view.job["status"] == "finished"
                or (view.waiting and view.job["status"] == "pending")
                or "cluster_lost" in view.replacement_reason_by_rank.values()
            ):
                completed.append(jid)
                continue
            attempts = request.get("attempt_details") or [
                {
                    "attempt_number": index + 1,
                    "request_tick": request.get("request_tick", ctx.tick),
                    "rank_ids": rank_ids,
                    "rank_shapes": request.get("rank_shapes") or {},
                    "state": "submitted",
                }
                for index, rank_ids in enumerate(
                    request.get("rank_id_attempts") or [request.get("rank_ids") or []]
                )
            ]
            matching_attempt = next(
                (
                    attempt
                    for attempt in attempts
                    if attempt.get("state") not in _FAILED_ATTEMPTS
                    and self._deployment_attempt_active(
                        attempt,
                        active_ranks.get(jid, set()),
                        active_shapes.get(jid, {}),
                        active_shares[jid],
                        getattr(self, "_route_confirmations", {}).get(jid),
                    )
                ),
                None,
            )
            latest_attempt = attempts[-1]
            if matching_attempt is not None:
                matching_attempt["state"] = "materialized"
                matching_attempt["terminal_tick"] = ctx.tick
                if (
                    matching_attempt.get("action_type") or request.get("action_type")
                ) == ActionType.SWAP.value:
                    state = self._health_state.setdefault(jid, {})
                    previous_swap = int(state.get("last_swap_tick", -10_000))
                    streak = int(state.get("unhealthy_ticks", 0))
                    since = ctx.tick - previous_swap
                    if previous_swap > -10_000 and 0 < since <= streak:
                        # Unhealthy on every tick since the previous swap: that swap
                        # did not help, so the next one must wait longer. Without
                        # this, a few jobs re-swapped every cooldown consumed most
                        # of the swap slots while never improving.
                        state["swap_cooldown_ticks"] = min(
                            6, 2 * int(state.get("swap_cooldown_ticks", 2) or 2)
                        )
                    else:
                        state["swap_cooldown_ticks"] = 2
                    state["last_swap_tick"] = ctx.tick
                status = "active"
                completed.append(jid)
            else:
                attempt_state = str(latest_attempt.get("state") or "submitted")
                request_tick = int(latest_attempt.get("request_tick", request["request_tick"]))
                age = ctx.tick - request_tick
                for rid, shape in latest_attempt.get("rank_shapes", {}).items():
                    watch = self._startups.get((jid, rid, shape))
                    if watch:
                        age = min(age, watch.reports)
                failed = view is not None and any(
                    reason != "startup_timeout"
                    and latest_attempt.get("rank_shapes", {}).get(rid)
                    == deployment_rank_identity(view.ranks[rid])
                    for rid, reason in view.replacement_reason_by_rank.items()
                )
                if attempt_state in _UNMATERIALIZED_ATTEMPTS:
                    status = "deployment_not_materialized"
                elif not failed and age <= self._startup_grace(snapshot, jid):
                    status = "deployment_pending"
                else:
                    latest_attempt["state"] = "launch_failed" if failed else "timed_out"
                    latest_attempt["terminal_tick"] = ctx.tick
                    # A reported failure needs no startup grace. Still pace successive requests.
                    last_tick = request_tick if failed else ctx.tick
                    latest_attempt["retry_after_tick"] = last_tick + _DEPLOYMENT_RETRY_BACKOFF_TICKS
                    status = "deployment_not_materialized"
            request["attempt_details"] = attempts
            row = {
                **request,
                "job_id": jid,
                "status": status,
                "observed_rank_ids": sorted(active_ranks.get(jid, set())),
            }
            reconciled.append(row)
            descriptor = snapshot.job_intents[jid].job if jid in snapshot.job_intents else None
            if descriptor is not None:
                descriptor["deployment_status"] = status
                descriptor["deployment_attempts"] = request.get("attempts", 1)
                descriptor["deployment_action_type"] = request.get("action_type")
                descriptor["last_requested_shapes"] = copy.deepcopy(request.get("shapes") or [])
                if status == "deployment_not_materialized":
                    terminal_attempts = [
                        attempt
                        for attempt in attempts
                        if attempt.get("state") in _UNMATERIALIZED_ATTEMPTS
                    ]
                    retry_after_tick = latest_attempt.get("retry_after_tick")
                    attempt_count = int(request.get("attempts") or len(attempts))
                    retry_exhausted = attempt_count >= _DEPLOYMENT_MAX_ATTEMPTS
                    descriptor["deployment_retry_after_tick"] = retry_after_tick
                    descriptor["deployment_retry_exhausted"] = retry_exhausted
                    # Exhaustion reports how many attempts a shape series has cost;
                    # it does NOT retire the job. Retrying is paced by the backoff
                    # alone, so a job whose placements keep failing stays plannable
                    # against untried hardware instead of being stranded for the
                    # rest of the run while capacity sits idle.
                    descriptor["deployment_retry_allowed"] = bool(
                        retry_after_tick is not None and ctx.tick >= int(retry_after_tick)
                    )
                    descriptor["attempted_deployment_identities"] = [
                        copy.deepcopy(attempt.get("deployment_identity"))
                        for attempt in terminal_attempts
                        if attempt.get("deployment_identity")
                    ]
                    descriptor["recent_failures"] = max(
                        1, int(descriptor.get("recent_failures") or 0)
                    )
        for jid in completed:
            self._deployment_ledger.pop(jid, None)
        return reconciled

    def _record_deployment_requests(self, ctx: TickContext) -> list[tuple[str, int]]:
        new_attempts: list[tuple[str, int]] = []
        for action in getattr(ctx.validated_plan, "actions", []) or []:
            if action.type not in {ActionType.PLACE, ActionType.SWAP} or not action.ladder:
                continue
            shapes = [rank.to_dict() for rank in action.ladder]
            previous = self._deployment_ledger.get(action.job_id)
            previous_record = previous or {}
            current_rank_ids = {
                rank.placement.rank_id for rank in action.ladder if rank.placement.rank_id
            }
            rank_shapes = {
                rank.placement.rank_id: deployment_rank_identity(rank.placement)
                for rank in action.ladder
                if rank.placement.rank_id
            }
            shares = {r.placement.rank_id: r.placement.rank_traffic_share for r in action.ladder}
            prior_shares = {}
            if ctx.cluster_snapshot is not None and action.type == ActionType.SWAP:
                prior_shares = {
                    r.placement.rank_id: r.placement.rank_traffic_share
                    for r in current_ranks(ctx.cluster_snapshot.get_job_detail(action.job_id))
                    if r.placement.rank_id
                }
            retiring = sorted(prior_shares.keys() - current_rank_ids)
            attempt_number = int(previous_record.get("attempts", 0)) + 1
            attempt = {
                "attempt_number": attempt_number,
                "request_tick": ctx.tick,
                "action_type": action.type.value,
                "rank_ids": sorted(current_rank_ids),
                "rank_shapes": rank_shapes,
                "rank_clusters": {
                    r.placement.rank_id: r.placement.cluster_id for r in action.ladder
                },
                "rank_shares": shares,
                "retiring_rank_ids": retiring,
                "route_required": bool(retiring) or (len(shares) > 1 and shares != prior_shares),
                "deployment_identity": deployment_ladder_identity(
                    rank.to_dict() for rank in action.ladder
                ),
                "executor_ack": [],
                "state": "submitted",
                "terminal_tick": None,
                "retry_after_tick": None,
            }
            attempt_details = [*list(previous_record.get("attempt_details") or []), attempt]
            self._deployment_ledger[action.job_id] = {
                "request_tick": ctx.tick,
                "first_tick": previous_record.get("first_tick", ctx.tick),
                "attempts": attempt_number,
                "action_type": action.type.value,
                "rank_ids": sorted(current_rank_ids),
                "rank_shapes": rank_shapes,
                "attempt_details": attempt_details,
                "shapes": shapes,
            }
            new_attempts.append((action.job_id, attempt_number))
        return new_attempts

    def _record_deployment_acks(
        self,
        attempt_refs: list[tuple[str, int]],
        acks: list[Any],
        tick: int,
    ) -> set[RankKey]:
        """An unscoped receipt covers the plan; a scoped one covers only matching ranks."""
        accepted: set[RankKey] = set()
        for job_id, attempt_number in attempt_refs:
            request = self._deployment_ledger.get(job_id) or {}
            attempt = next(
                (
                    item
                    for item in request.get("attempt_details") or []
                    if int(item.get("attempt_number") or 0) == attempt_number
                ),
                None,
            )
            if attempt is None:
                continue
            if attempt["request_tick"] != tick:
                continue
            statuses = attempt.setdefault("rank_status", {})
            matched = attempt["executor_ack"]
            for rank_id, cluster_id in attempt["rank_clusters"].items():
                receipts = [
                    ack
                    for ack in acks
                    if _receipt_for_tick(ack, tick)
                    and _matches_receipt(ack, cluster_id, job_id, rank_id)
                ]
                matched.extend(ack for ack in receipts if ack not in matched)
                if any(ack["status"] in _REJECTED for ack in receipts):
                    statuses[rank_id] = "executor_rejected"
                elif any(ack["status"] in _ACCEPTED for ack in receipts):
                    statuses[rank_id] = "acknowledged"
                else:
                    statuses.setdefault(rank_id, "submitted")
                if statuses[rank_id] == "acknowledged":
                    accepted.add((job_id, rank_id))
            attempt["executor_ack"] = copy.deepcopy(matched)
            if "executor_rejected" in statuses.values():
                attempt["state"] = (
                    "partially_rejected"
                    if "acknowledged" in statuses.values()
                    else "executor_rejected"
                )
                attempt["terminal_tick"] = tick
                attempt["retry_after_tick"] = tick + _DEPLOYMENT_RETRY_BACKOFF_TICKS
            elif set(statuses.values()) == {"acknowledged"}:
                attempt["state"] = "acknowledged"
        return accepted

    @staticmethod
    def _deployment_shape_signature(raw: dict[str, Any]) -> tuple:
        return deployment_rank_identity(raw)

    @staticmethod
    def _deployment_attempt_active(
        attempt: dict[str, Any],
        observed_rank_ids: set[str],
        observed_shapes: dict[str, tuple],
        observed_shares: dict[str, float],
        route: RouteConfirmation | None,
    ) -> bool:
        expected_ids = set(attempt.get("rank_ids") or [])
        expected_shapes = dict(attempt.get("rank_shapes") or {})
        ids_active = bool(expected_ids) and expected_ids <= observed_rank_ids
        shares = attempt.get("rank_shares", {})
        retiring = attempt.get("retiring_rank_ids", [])
        if attempt.get("route_required"):
            if route is None or not route.matches(attempt["request_tick"], shares):
                return False
            active = {rid: value for rid, value in observed_shares.items() if rid not in retiring}
            if not route.matches(attempt["request_tick"], active):
                return False
            if not set(retiring) <= route.drained:
                return False
        if not expected_shapes:
            return ids_active
        return ids_active and all(
            observed_shapes.get(rank_id) == tuple(expected_shapes.get(rank_id) or ())
            for rank_id in expected_ids
        )

    def _record_prediction_ledger(self, ctx: TickContext, accepted: set[RankKey]) -> None:
        for action in getattr(ctx.validated_plan, "actions", []) or []:
            for rank in action.ladder or []:
                if (action.job_id, rank.placement.rank_id) not in accepted:
                    continue
                self._prediction_ledger[(action.job_id, rank.placement.rank_id)] = RankPlanningView(
                    placement=copy.deepcopy(rank.placement),
                    planning=copy.deepcopy(
                        replace(
                            rank.planning,
                            mechanism_id=rank.planning.mechanism_id or action.mechanism_id,
                        )
                    ),
                )

    # Rank failure reasons that are a property of the shape, not of the moment.
    _DETERMINISTIC_RANK_FAILURES = frozenset(
        {"SOFTWARE_STACK_RANK_FAILURE", "OOM", "MODEL_CATALOG_INVALID"}
    )

    def _record_dead_shape(
        self,
        ctx: TickContext,
        job_id: str,
        rank_id: str,
        features: dict[str, Any],
        env_label: Any,
        x: dict[str, Any],
        queue_depth: float,
        dead_shapes: dict,
    ) -> None:
        model_id = features.get("model_id") or x.get("model_id")
        gpu_type = env_gpu_type(env_label) or x.get("gpu_type")
        if not model_id or not gpu_type:
            return
        try:
            tp, pp = int(x.get("tp") or 1), int(x.get("pp") or 1)
        except (TypeError, ValueError):
            return
        key = (str(model_id), str(gpu_type), tp, pp)
        entry = dead_shapes.setdefault(
            key,
            {
                "model_id": str(model_id),
                "gpu_type": str(gpu_type),
                "tp": tp,
                "pp": pp,
                "reason": "zero_throughput_under_load",
                "first_tick": ctx.tick,
                "ticks": 0,
            },
        )
        entry.update(
            last_tick=ctx.tick,
            retry_after_tick=ctx.tick + _DEAD_SHAPE_RETRY_TICKS,
            ticks=int(entry.get("ticks") or 0) + 1,
            job_id=job_id,
            rank_id=rank_id,
            queue_depth=float(queue_depth),
        )

    def _clear_dead_shape(
        self, features: dict[str, Any], env_label: Any, x: dict[str, Any], dead_shapes: dict
    ) -> None:
        model_id = features.get("model_id") or x.get("model_id")
        gpu_type = env_gpu_type(env_label) or x.get("gpu_type")
        if not model_id or not gpu_type:
            return
        try:
            key = (str(model_id), str(gpu_type), int(x.get("tp") or 1), int(x.get("pp") or 1))
        except (TypeError, ValueError):
            return
        dead_shapes.pop(key, None)

    # TODO (hetarth): clean this up, not really needed.
    # the evidence row should be the
    def _annotate_dead_shapes(self, ctx: TickContext) -> None:
        """
        Attach observed_dead_shapes to every job descriptor for its model.

        Two sources: ranks S2 saw serve nothing under load this run, and rank
        launch failures the RM reports with a deterministic reason. Keyed on
        (gpu_type, tp, pp) - never replicas - so a dead shape is not retried
        wider.
        """
        snapshot = ctx.cluster_snapshot
        if snapshot is None:
            return
        for view in snapshot.active_jobs() + snapshot.pending_jobs():
            if view.held:
                continue
            job = view.job
            model_id = job["model_id"]
            dead: dict[tuple[str, int, int], dict[str, Any]] = {}
            for entry in self._dead_shapes.values():
                if entry.get("model_id") != model_id:
                    continue
                # An expired mark is kept for the record but no longer attached, so
                # the shape is proposable again; a repeat stall re-records it.
                if ctx.tick >= int(entry.get("retry_after_tick", ctx.tick)):
                    continue
                dead[(entry["gpu_type"], entry["tp"], entry["pp"])] = dict(entry)
            for rank_id, entry in view.ranks.items():
                state = entry.resource_state
                if state is None:
                    continue
                statuses = [state.status]
                if rank_id in view.replacement_reason_by_rank:
                    for chain in state.chains:
                        statuses.append(chain.status)
                        statuses.extend(pod.status for pod in chain.pods)
                failure = next(
                    (
                        status.reason
                        for status in statuses
                        if status.phase == resource_map_pb2.WORKLOAD_PHASE_FAILED
                        and status.reason in self._DETERMINISTIC_RANK_FAILURES
                    ),
                    None,
                )
                if not failure:
                    continue
                placement = entry.placement
                gpu_type = snapshot.get_node_type(*placement.target).accelerator_model
                tp, pp = placement.tensor_parallelism, placement.pipeline_parallelism
                dead.setdefault(
                    (str(gpu_type), tp, pp),
                    {
                        "model_id": model_id,
                        "gpu_type": str(gpu_type),
                        "tp": tp,
                        "pp": pp,
                        "reason": failure,
                        "rank_id": rank_id,
                    },
                )
            if dead:
                job["observed_dead_shapes"] = sorted(
                    dead.values(), key=lambda item: (item["gpu_type"], item["tp"], item["pp"])
                )

    # TODO (hetarth): Code Smells
    # why is it needed and split it into different sub components
    # especially around partial samples and all
    # How is this used by the Agent during planning?
    def _update_active_health(
        self,
        ctx: TickContext,
        samples: dict[str, list[dict[str, float]]],
    ) -> dict[str, dict[str, Any]]:
        health: dict[str, dict[str, Any]] = {}
        active_jobs = ctx.cluster_snapshot.active_jobs()
        for view in active_jobs:
            if view.held:
                continue
            job = view.job
            jid = job["job_id"]
            rows = samples.get(jid, [])
            job_type = job["kind"]
            ttft_target = job.get("target_p99_ttft_ms")
            tpot_target = job.get("target_p99_tpot_ms")
            observed = {
                name: max(
                    (float(row[name]) for row in rows if row.get(name) is not None),
                    default=None,
                )
                for name in ("p99_ttft_ms", "p99_tpot_ms", "depth_req_q")
            }
            throughput_values = [
                float(row["throughput_token_per_sec"])
                for row in rows
                if row.get("throughput_token_per_sec") is not None
            ]
            # A partial sum would make healthy, unmeasured ranks look like zero throughput.
            observed_throughput = (
                sum(throughput_values) if rows and len(throughput_values) == len(rows) else None
            )
            observed["throughput_token_per_sec"] = observed_throughput
            required_fields = ["throughput_token_per_sec"]
            if job_type == "online":
                required_fields.append("depth_req_q")
                if ttft_target is not None:
                    required_fields.append("p99_ttft_ms")
                if tpot_target is not None:
                    required_fields.append("p99_tpot_ms")
            telemetry_incomplete = not rows or any(
                row.get(name) is None for row in rows for name in required_fields
            )
            reasons = []
            previous = self._health_state.get(jid, {})
            previous_depth = previous.get("last_queue_depth")
            current_depth = observed["depth_req_q"]
            complete_depth = (
                current_depth if all(row.get("depth_req_q") is not None for row in rows) else None
            )
            has_backlog = current_depth is not None and current_depth > 0
            queue_critical = current_depth is not None and current_depth >= 100
            try:
                if job_type == "batch":
                    required_throughput = float(job.get("total_token_budget") or 0.0) / max(
                        1.0,
                        float(job.get("deadline_hrs", 24.0)) * 3600.0,
                    )
                else:
                    required_throughput = (
                        float(job.get("request_arrival_rate") or 0.0)
                        * float(job.get("osl_token_avg") or 0.0)
                        * SIZING_HEADROOM_FACTOR
                    )
            except (TypeError, ValueError, OverflowError):
                required_throughput = 0.0
            if job_type == "batch":
                if observed_throughput is not None and observed_throughput <= 0:
                    reasons.append("zero_throughput")
                elif (
                    observed_throughput is not None
                    and required_throughput > 0
                    and observed_throughput < required_throughput
                ):
                    reasons.append("throughput_shortfall")
            else:
                if has_backlog and observed_throughput is not None and observed_throughput <= 0:
                    reasons.append("zero_throughput")
                elif (
                    has_backlog
                    and observed_throughput is not None
                    and required_throughput > 0
                    and observed_throughput < 0.5 * required_throughput
                ):
                    reasons.append("throughput_shortfall")
                if (
                    ttft_target
                    and observed["p99_ttft_ms"] is not None
                    and observed["p99_ttft_ms"] > float(ttft_target)
                ):
                    reasons.append("ttft_breach")
                if (
                    tpot_target
                    and observed["p99_tpot_ms"] is not None
                    and observed["p99_tpot_ms"] > float(tpot_target)
                ):
                    reasons.append("tpot_breach")
                if (
                    complete_depth is not None
                    and previous_depth is not None
                    and complete_depth > max(10.0, previous_depth * 1.1)
                ):
                    reasons.append("queue_growing")
                if queue_critical:
                    reasons.append("queue_critical")
            critical = (
                "zero_throughput" in reasons
                or (
                    observed_throughput is not None
                    and required_throughput > 0
                    and observed_throughput < 0.1 * required_throughput
                    and (job_type == "batch" or has_backlog)
                )
                or (job_type != "batch" and queue_critical)
                or (
                    job_type != "batch"
                    and ttft_target
                    and observed["p99_ttft_ms"] is not None
                    and observed["p99_ttft_ms"] >= 3 * float(ttft_target)
                )
            )
            unknown = telemetry_incomplete and not reasons
            streak = int(previous.get("unhealthy_ticks", 0))
            if reasons:
                streak += 1
            elif not unknown:
                streak = 0
            last_swap_tick = int(previous.get("last_swap_tick", -10_000))
            swap_cooldown = int(previous.get("swap_cooldown_ticks", 2) or 2)
            # A job serving nothing under load keeps the base cooldown: with dead
            # shapes remembered, each retry lands on different hardware, and speed
            # matters more than damping there.
            effective_cooldown = 2 if "zero_throughput" in reasons else swap_cooldown
            slo_breached = any(
                reason in reasons
                for reason in (
                    "zero_throughput",
                    "throughput_shortfall",
                    "ttft_breach",
                    "tpot_breach",
                )
            )
            if telemetry_incomplete:
                reasons.append("telemetry_incomplete")
            if unknown:
                status = "unknown"
            elif critical:
                status = "critical"
            else:
                status = "degraded" if reasons else "healthy"
            entry = {
                "status": status,
                "reasons": reasons,
                "unhealthy_ticks": streak,
                "observed": observed,
                "observed_slo_met": False
                if slo_breached
                else None
                if telemetry_incomplete
                else True,
                "telemetry_complete": not telemetry_incomplete,
                "rehabilitation_eligible": bool(
                    not unknown
                    and (critical or streak >= 2)
                    and ctx.tick - last_swap_tick >= effective_cooldown
                ),
                "last_swap_tick": last_swap_tick,
                "swap_cooldown_ticks": swap_cooldown,
                "last_queue_depth": complete_depth,
            }
            # TODO (hetarth): why is this deepcopy needed?
            self._health_state[jid] = copy.deepcopy(entry)
            ctx.cluster_snapshot.job_intents[jid].job["health"] = copy.deepcopy(entry)
            job["recent_failures"] = streak
            health[jid] = copy.deepcopy(entry)
        return health

    # ------------------------------------------------------------------
    # Terminal handlers
    # ------------------------------------------------------------------

    def _handle_s7(self, ctx: TickContext) -> None:
        """Wait the tick remainder unless shutdown is requested."""
        self._sleep_tick_remainder(ctx)

    def _sleep_tick_remainder(self, ctx: TickContext) -> None:
        if self.tick_interval_sec <= 0:
            return
        elapsed = time.time() - ctx.tick_started_at
        remaining = self.tick_interval_sec - elapsed
        if remaining > 0:
            deadline = time.monotonic() + remaining
            while remaining > 0:
                if self.should_stop is not None and self.should_stop():
                    return
                time.sleep(min(remaining, 0.1))
                remaining = deadline - time.monotonic()
        else:
            log.warning("tick %d overran its interval by %.1fs", ctx.tick, -remaining)

    # TODO (hetarth) : we had the last abort signature function here in the legacy implementation
    # it was added to make the build all function that enabled no plan to be sent if there is a problem
    # in planning.
    def _handle_abort(self, ctx: TickContext) -> None:
        """Trace a keep-all fallback without submitting it, then wait at tick pace."""
        agent = getattr(self, "agent", None)
        if agent is not None and callable(getattr(type(agent), "close_session", None)):
            agent.close_session(None)
        try:
            ctx.validated_plan = self._fallback_keep_all(ctx)
        except Exception:
            log.exception("could not build keep-all fallback at tick %d", ctx.tick)
        if self.trace is not None:
            persist_tick = getattr(self.trace, "persist_tick", None)
            if callable(persist_tick):
                try:
                    persist_tick(ctx)
                except Exception:
                    log.exception("trace persist failed at tick %d (abort)", ctx.tick)
        self._sleep_tick_remainder(ctx)

    # ------------------------------------------------------------------
    # S2 helpers
    # ------------------------------------------------------------------

    def _build_deployment_x_index(self, ctx: TickContext):
        """Build rank-level deployment X from the inputs captured in S0."""
        x_fields = getattr(self.candidate_graph, "x", None)
        if not x_fields:
            raise ValueError("candidate graph X fields are required for deployment X")
            # TODO (hetarth): Deployment_X has to be revamped.
        return build_deployment_x_index(ctx.cluster_snapshot, x_fields=x_fields)

    def _telemetry_diagnostics(self, ctx: TickContext) -> dict[str, Any]:
        """The collector includes every eligible rank, even if it has no samples."""
        observed = {key: rank for key, rank in ctx.telemetry.items() if rank.v or rank.y}
        return {
            "window": {"start": ctx.telemetry_start, "end": ctx.telemetry_end},
            "expected_rank_count": len(ctx.telemetry),
            "observed_rank_count": len(observed),
            "missing_ranks": [
                {"job_id": job_id, "rank_id": rank_id}
                for job_id, rank_id in sorted(ctx.telemetry.keys() - observed.keys())
            ],
            "observed_ranks": [
                {
                    "job_id": job_id,
                    "rank_id": rank_id,
                    "v_sample_counts": {
                        name: len(values)
                        for name, values in cast(Mapping[str, np.ndarray], rank.v).items()
                    },
                    "y_sample_counts": {
                        name: len(values)
                        for name, values in cast(Mapping[str, np.ndarray], rank.y).items()
                    },
                }
                for (job_id, rank_id), rank in sorted(observed.items())
            ],
            "query_messages": [
                {
                    "job_id": job_id,
                    "rank_id": rank_id,
                    "warnings": rank.warnings,
                    "infos": rank.infos,
                    "partial_fields": sorted(rank.partial_fields),
                }
                for (job_id, rank_id), rank in sorted(ctx.telemetry.items())
                if rank.warnings or rank.infos
            ],
        }

    @staticmethod
    def _evidence_metrics(
        samples: dict[str, np.ndarray], observations: RankObservations, compared: dict
    ) -> dict[str, EvidenceMetric]:
        return {
            name: EvidenceMetric(
                values=values.tolist(),
                timestamps=observations.timestamps[name].tolist(),
                partial=name in observations.partial_fields,
                compared=name in compared,
            )
            for name, values in samples.items()
        }

    @staticmethod
    def _residuals(observed: dict[str, Any], predicted: dict[str, Any]) -> dict[str, np.ndarray]:
        """Per-variable residual arrays; scalar predictions broadcast."""
        out: dict[str, np.ndarray] = {}
        for name, obs in observed.items():
            pred = predicted.get(name)
            if pred is None:
                continue
            obs_arr = np.asarray(obs, dtype=float)
            if isinstance(pred, (int, float)):
                pred_arr = np.full_like(obs_arr, float(pred))
            else:
                pred_arr = np.asarray(pred, dtype=float)
                if pred_arr.shape != obs_arr.shape:
                    log.warning("residual shape mismatch for %s; skipped", name)
                    continue
            out[name] = obs_arr - pred_arr
        return out

    def _applicable_mechanisms(
        self,
        context: dict[str, Any],
        committed_id: str | None,
        *,
        diagnostics: list[dict[str, Any]] | None = None,
        job_id: str | None = None,
        rank_id: str | None = None,
    ) -> list[Any]:
        """Resolve the mechanisms this rank's evidence speaks to.

        Active structured matches on deployed X and workload values, plus the
        committed mechanism regardless of status. Every returned mechanism has
        all X values required by its edges, scope, and conditions.
        """
        if self.candidate_graph is None:
            raise ValueError("candidate graph is required for mechanism X validation")
        candidates = {
            mechanism.mechanism_id: mechanism
            for mechanism, _ in self.mechanism_registry.find_applicable(context)
        }
        if committed_id is not None and committed_id not in candidates:
            try:
                candidates[committed_id] = self.mechanism_registry.get_mechanism(committed_id)
            except KeyError:
                log.warning("committed mechanism %s not in registry", committed_id)

        applicable = []
        for mechanism in candidates.values():
            required_x = self.candidate_graph.required_x_for_mechanism(mechanism)
            missing_x = [name for name in required_x if name not in context]
            if missing_x:
                if diagnostics is not None:
                    diagnostics.append(
                        {
                            "job_id": job_id,
                            "rank_id": rank_id,
                            "mechanism_id": mechanism.mechanism_id,
                            "status": "skipped",
                            "reason": "missing_x",
                            "missing_x": missing_x,
                            "icp": [],
                        }
                    )
                continue
            applicable.append(mechanism)
        return applicable

    def _bundle(self, mechanism) -> _MechanismBundle:
        """Cached V/Y bundle view for one mechanism."""
        mid = mechanism.mechanism_id
        if mid not in self._bundle_cache:
            self._bundle_cache[mid] = _MechanismBundle(mechanism, self.candidate_graph)
        return self._bundle_cache[mid]

    @staticmethod
    def _bundle_observable(bundle, v_obs, v_pred, y_obs, y_pred) -> bool:
        """True iff every bundle variable has observed AND predicted data."""
        return not any(
            TickRunner._missing_bundle_inputs(bundle, v_obs, v_pred, y_obs, y_pred).values()
        )

    @staticmethod
    def _missing_bundle_inputs(bundle, v_obs, v_pred, y_obs, y_pred) -> dict[str, list[str]]:
        """Return missing CUSUM inputs grouped by trajectory type."""
        return {
            "v_observed": [name for name in bundle.bundle_v_variables if v_obs.get(name) is None],
            "v_predicted": [name for name in bundle.bundle_v_variables if v_pred.get(name) is None],
            "y_observed": [name for name in bundle.bundle_y_outcomes if y_obs.get(name) is None],
            "y_predicted": [name for name in bundle.bundle_y_outcomes if y_pred.get(name) is None],
        }

    def _observable_edge_ids(
        self,
        bundle: _MechanismBundle,
        available_v: set[str],
        available_y: set[str],
        *,
        include_v: bool = True,
        include_y: bool = True,
    ) -> list[str]:
        """Return mechanism edges whose measured endpoints can be evaluated."""
        observable = []
        for edge_id in bundle.edge_ids:
            edge = self._resolve_edge(edge_id)
            if edge is None:
                continue
            if (
                include_v
                and edge.src_type == "X"
                and edge.dst_type == "V"
                and edge.dst in available_v
            ) or (
                include_y
                and edge.src_type == "V"
                and edge.dst_type == "Y"
                and edge.src in available_v
                and edge.dst in available_y
            ):
                observable.append(edge_id)
        return observable

    def _cusum_diagnostics(self, bundle, v_obs, v_pred, y_obs, y_pred, v_params, y_params):
        """Return the exact per-variable CUSUM calculations for one mechanism."""
        return {
            "V": self._cusum_axis_diagnostics(bundle.bundle_v_variables, v_obs, v_pred, v_params),
            "Y": self._cusum_axis_diagnostics(bundle.bundle_y_outcomes, y_obs, y_pred, y_params),
        }

    def _cusum_axis_diagnostics(self, names, observed, predicted, params):
        """Return one CUSUM trace per named variable."""
        traces = []
        for name in sorted(names):
            obs = np.asarray(observed[name], dtype=float)
            prediction = np.asarray(predicted[name], dtype=float)
            if prediction.ndim == 0:
                logged_prediction: float | list[float] = float(prediction)
                pred = np.full_like(obs, logged_prediction)
            else:
                pred = prediction
                if pred.shape != obs.shape:
                    raise ValueError(
                        f"shape mismatch: observed {obs.shape} vs predicted {pred.shape}"
                    )
                logged_prediction = pred.tolist()
            delta, h = params[name]
            residuals = obs - pred
            s_plus, s_minus, (direction, fired, fire_tick) = self.cusum.compute_cusum_statistic(
                residuals, delta, h
            )
            traces.append(
                {
                    "name": name,
                    "observed": obs.tolist(),
                    "predicted": logged_prediction,
                    "residual": residuals.tolist(),
                    "delta": float(delta),
                    "h": float(h),
                    "s_plus": s_plus.tolist(),
                    "s_minus": s_minus.tolist(),
                    "direction": direction.value,
                    "fired": fired,
                    "first_fire_sample": fire_tick,
                }
            )
        return traces

    def _resolve_cusum_params(
        self,
        residuals: dict[str, np.ndarray],
        cached: dict[str, Any],
    ) -> dict[str, Any]:
        """(delta, h) per variable: recalibrated table, else self-calibrate.

        The fallback derives (0.5 sigma, 4 sigma) from this rank's own
        residuals, so cold-start thresholds are scaled to each variable's
        actual units instead of unit-blind constants.
        """
        params: dict[str, Any] = {}
        for name, res in residuals.items():
            if name in cached:
                params[name] = cached[name]
            else:
                params[name] = self.cusum.cusum_params_per_v(name, res)
        return params

    def _resolve_edge(self, edge_id: str):
        """Edge object by id, or None when not in the CandidateGraph."""
        if self.candidate_graph is None:
            return None
        return self.candidate_graph.edge_table.get(edge_id)

    # ------------------------------------------------------------------
    # S3 helpers
    # ------------------------------------------------------------------

    def _mechanism_confidence_snapshot(self, mechanism_id: str) -> dict[str, float | int]:
        """Return the current Beta posterior for one mechanism."""
        alpha, beta = self.confidence_service.get_mechanism_alpha_beta(mechanism_id)
        return {
            "alpha": alpha,
            "beta": beta,
            "confidence": self.confidence_service.get_mechanism_confidence(mechanism_id),
            "visit_count": self.confidence_service.get_mechanism_visit_count(mechanism_id),
        }

    def _edge_confidence_snapshot(self, edge_id: str) -> dict[str, float | int]:
        """Return the current Beta posterior for one edge."""
        alpha, beta = self.confidence_service.get_edge_alpha_beta(edge_id)
        return {
            "alpha": alpha,
            "beta": beta,
            "confidence": self.confidence_service.get_edge_confidence(edge_id),
            "visit_count": self.confidence_service.get_edge_visit_count(edge_id),
        }

    @staticmethod
    def _confidence_delta(delta: tuple[float, float]) -> dict[str, float]:
        """Name the configured Beta increments for a log record."""
        return {"alpha": float(delta[0]), "beta": float(delta[1])}

    def _slow_state_snapshot(self) -> dict[str, Any]:
        """Copy the slow-loop state before or after an S3 mutation."""
        state = getattr(self.slow_loop, "state", None)
        if state is None:
            return {}
        return dict(vars(state))

    def _dro_parameters(self) -> dict[str, float | None]:
        """Return the DRO controller values that affect epsilon updates."""
        return {
            "epsilon": self._float_or_none(getattr(self.dro, "epsilon", None)),
            "target_coverage": self._float_or_none(getattr(self.dro, "target", None)),
            "dead_band": self._float_or_none(getattr(self.dro, "dead_band", None)),
        }

    @staticmethod
    def _float_or_none(value: Any) -> float | None:
        """Convert an optional numeric debug value without affecting control flow."""
        return None if value is None else float(value)

    def _observed_coverage_details(self, ctx: TickContext) -> dict[str, Any]:
        """Evaluate outcomes against immutable DRO bands persisted at decision time.

        The target coverage is the existing float API's neutral no-signal
        value. A persisted but unusable band is measured as uncovered; only
        a missing band or missing required observation is non-evaluable.
        """
        target = float(getattr(self.dro, "target", 0.90))
        rows = [r for r in ctx.evidence_rows if r.y_observed_mean]
        if not rows:
            return {
                "value": target,
                "inside_rows": 0,
                "row_count": 0,
                "evaluable_row_count": 0,
                "has_signal": False,
                "reason": "no_evidence",
                "rows": [],
            }
        inside = 0
        evaluable = 0
        row_details = []
        for row in rows:
            lineage = getattr(row, "prediction_lineage", None)
            has_band = isinstance(lineage, Mapping) and "decision_dro_band" in lineage
            band = (
                lineage.get("decision_dro_band")
                if isinstance(lineage, Mapping) and has_band
                else None
            )
            required = (
                lineage.get("decision_required_objectives")
                if isinstance(lineage, Mapping) and has_band
                else None
            )
            comparable_names = set(row.residuals_per_y)
            if required is None:
                requested_names = list(band) if isinstance(band, Mapping) else []
            elif isinstance(required, (list, tuple, set, frozenset)):
                requested_names = [name for name in required if isinstance(name, str)]
            else:
                requested_names = []
            required_names = [name for name in requested_names if name in comparable_names]
            comparable_observed = {
                name: value
                for name, value in row.y_observed_mean.items()
                if name in comparable_names
            }
            status = (
                self.dro._coverage_status(comparable_observed, band, required_names)
                if required_names
                else None
            )
            row_inside = status is True
            if status is not None:
                evaluable += 1
            if row_inside:
                inside += 1
            objectives = {}
            for name in required_names:
                observed = row.y_observed_mean.get(name)
                objective_band = band.get(name) if isinstance(band, Mapping) else None
                if not isinstance(objective_band, Mapping):
                    objectives[name] = {
                        "observed": self._float_or_none(observed),
                        "band": None,
                        "inside": False,
                    }
                    continue
                objectives[name] = {
                    "observed": self._float_or_none(observed),
                    "point": objective_band.get("point"),
                    "lower": objective_band.get("lower"),
                    "upper": objective_band.get("upper"),
                    "inside": self.dro._all_objectives_inside(
                        {name: observed}, {name: objective_band}, [name]
                    ),
                }
            row_details.append(
                {
                    "evidence_key": row.key,
                    "inside": row_inside,
                    "evaluable": status is not None,
                    "objectives": objectives,
                }
            )
        if not evaluable:
            return {
                "value": target,
                "inside_rows": 0,
                "row_count": len(rows),
                "evaluable_row_count": 0,
                "has_signal": False,
                "reason": "no_evaluable_decision_bands",
                "rows": row_details,
            }
        return {
            "value": inside / evaluable,
            "inside_rows": inside,
            "row_count": len(rows),
            "evaluable_row_count": evaluable,
            "has_signal": True,
            "reason": "measured",
            "rows": row_details,
        }

    def _r2_gradient(self, ctx: TickContext) -> dict[str, float] | None:
        """R2 Pareto-coverage gradient. None until implemented (v0).

        None makes compute_wt a no-op, so w_t holds steady. The production
        implementation finite-differences the R2 indicator over recent
        y_observed_mean rows against z_star.
        """
        return None

    # ------------------------------------------------------------------
    # S6 / fallback helpers
    # ------------------------------------------------------------------

    def _fallback_keep_all(self, ctx: TickContext) -> Plan:
        """Keep every active job; defer every pending. Typed, tick-correct.

        Feasible by construction - the running cluster is the safe state.
        Built here (not via the agent) so the abort path stays correct
        even when the tick aborted before S4 ever ran, and so a mock agent
        in tests cannot break recovery. Prefers the resource map's typed
        builder when present.
        """
        snapshot = ctx.cluster_snapshot
        if snapshot is not None and hasattr(self.resource_map, "build_keep_all_plan"):
            try:
                return Plan.from_raw(self.resource_map.build_keep_all_plan(snapshot), tick=ctx.tick)
            except (ValueError, TypeError):
                log.exception("resource_map keep-all plan malformed; synthesizing")

        actions: list[PlanAction] = []
        if snapshot is not None:
            for view in snapshot.active_jobs():
                actions.append(PlanAction(job_id=view.job["job_id"], type=ActionType.KEEP))
            for view in snapshot.pending_jobs():
                actions.append(PlanAction(job_id=view.job["job_id"], type=ActionType.DEFER))
        return Plan(tick=ctx.tick, actions=actions, tick_rationale="safe keep-all fallback")


# ----------------------------------------------------------------------
# Module-level convenience
# ----------------------------------------------------------------------

_DEFAULT_RUNNER: TickRunner | None = None


def bind_runner(runner: TickRunner) -> None:
    """Bind the cluster's TickRunner to the module-level run_tick."""
    global _DEFAULT_RUNNER
    _DEFAULT_RUNNER = runner


def run_tick(tick_id: int) -> TickContext:
    """Run one tick through the bound TickRunner."""
    if _DEFAULT_RUNNER is None:
        raise RuntimeError("No TickRunner bound. Call fsm_states.bind_runner(runner) at boot.")
    return _DEFAULT_RUNNER.run_tick(tick_id)

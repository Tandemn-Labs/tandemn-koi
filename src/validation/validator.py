"""Deterministic plan and mechanism-proposal validation.

The Validator is the authoritative C0-C6 feasibility gate. The FSM runs
``val_plan`` in S5 (one repair iteration back to the agent on failure, then a
keep-all fallback); the agent pre-screens K_P candidates with the same call;
agent tools expose it as ``check_feasibility``. ``val_mechanism_proposal`` and
``val_scopeability`` gate new mechanisms before the registry admits them.

Validation runs against the FROZEN cluster snapshot S0 produced, so it sees the
same state the plan was built against. Dependencies (candidate_graph,
mechanism_registry, ...) are injected once and any check whose dependency is
absent is skipped rather than failing - so the gate is usable in tests with only
a snapshot, and progressively stricter as more of the system is wired.

Constraint hierarchy (tenant policy ahead of resource feasibility):

    C0 structure      plan parses; one action per job (no duplicates)
    C1 state          job exists in the snapshot; action legal for its state
    C2 coverage       every job in the snapshot has an action
    C3 tenant/budget  per-tenant policy (skipped when no tenant_registry)
    C4 swap budget    active-job churn does not exceed B_t
    C5 capacity       allocation-unit footprint fits snapshot free capacity
    C6 chain physics  each rank is launchable; partial-admission accounting is coherent

MVP note: SLO/DRO risk is score-only via compute_sigma, not validation-gated.
TODO(v1): revisit a hard SLO gate once the cutoff policy is well understood.
"""

import math
from dataclasses import dataclass, field
from typing import Any

from src.config.hyperparameters import FOOTPRINT_FLEET_FRACTION
from src.config.policy import MODEL_MAX_TP, load_config_policy
from src.core.models import (
    LADDER_ACTIONS,
    REQUIRED_JOB_STATE,
    SWAP_BUDGET_ACTIONS,
    ActionType,
    Mechanism,
    Placement,
    Plan,
)
from src.infra.deployment_x import materialize_launch_config

# Actions whose target job must already exist in the cluster snapshot. PLACE and
# DEFER admit waiting jobs; TERMINATE may reference jobs outside the
# running/waiting inventory (cleanup), so existence is not enforced for it.
# TODO(v0): add preempt/resume/retry with lifecycle snapshot support.
_EXISTENCE_REQUIRED = frozenset({ActionType.KEEP, ActionType.SWAP})

_KNOWN_WORKLOAD_TYPES = frozenset({"any", "online", "batch"})
_KNOWN_MODEL_TYPES = frozenset({"any", "moe", "dense_small", "dense_large"})
_CONDITION_OPERATORS = frozenset({">", "<", ">=", "<=", "=="})
_ALLOWED_SCOPE_KEYS = frozenset({"x", "v", "workload_type", "model_type", "conditions"})
_SERVICE_ACCOUNTING_FIELDS = (
    "achieved_tps",
    "unmet_tps",
    "meets_target",
    "served_fraction",
    "admitted_tps",
    "admission_mode",
)
_PARTIAL_ONLINE_ADMISSION_MODES = frozenset({"off", "advisory"})
_ADMISSION_REL_TOL = 1e-3
_ADMISSION_ABS_TOL = 1e-6
_SOFT_PREDICTION_STATUSES = frozenset(
    {
        "unsupported_prediction",
        "prediction_failed",
        "prediction_empty",
        "prediction_incomplete",
        "zero_predicted_capacity",
        "demand_unmodeled",
    }
)


@dataclass
class ValidationResult:
    """Outcome of a validation pass.

    Attributes:
        feasible: True iff no violations were found.
        violations: Flat, tier-ordered list of human-readable violation
            strings (these are fed back to the agent for one repair pass).
        by_constraint: Violations grouped by constraint code (C0..C7) for
            diagnostics and tracing.
    """

    feasible: bool
    violations: list[str] = field(default_factory=list)
    by_constraint: dict[str, list[str]] = field(default_factory=dict)


def rank_configuration_error(placement: Placement, job: dict[str, Any], snapshot) -> str | None:
    # TODO (hetarth): extend this code when a new 
    """Model sharding and launch policy for an already-parsed rank.
    Check whether the proposed settings can run this model on the chosen GPU.

    Available resources alone do not make a deployment valid:
    - TP must divide the model's attention-head count, when that count is known.
    - TP must respect the model's maximum and any GPU-specific allowed values.
    - Weight precision must satisfy the configured model/GPU policy. Placement
      settings override catalog defaults when determining effective precision.

    Read model and GPU facts from the frozen planning snapshot. Do not modify
    the placement or check available resource capacity here.

    Return the first error message, or None if all applicable checks pass."""
    
    model_id = job.get("model_id", "")
    try:
        node = snapshot.get_node_type(*placement.target)
        catalog = (
            snapshot.model_catalog(model_id, placement.engine_name)
            if model_id in snapshot.model_catalogs
            else {}
        )
    except (KeyError, TypeError, ValueError) as exc:
        return str(exc)
    tp = placement.tensor_parallelism
    heads = catalog.get("num_attn_heads")
    if heads and heads % tp != 0:
        return f"tp={tp} does not divide the model's {heads} attention heads (cannot shard)"
    if model_id in MODEL_MAX_TP and tp > MODEL_MAX_TP[model_id]:
        return f"{model_id} policy limits TP to {MODEL_MAX_TP[model_id]} (got TP={tp})"
    policy = load_config_policy()
    rule = policy.rule_for(node.accelerator_model, model_id)
    if rule is not None:
        if tp not in rule.allowed_tp:
            return f"{model_id} policy on {node.accelerator_model} allows TP {list(rule.allowed_tp)} (got TP={tp})"
        precision = {
            key: catalog[key]
            for key in ("model_id", "weight_dtype", "weight_quantization_method")
            if key in catalog
        }
        config = {
            **materialize_launch_config(precision, node.accelerator_model),
            **placement.launch_config(),
        }
        if (
            policy.precision_matches(
                rule, config.get("weight_dtype"), config.get("weight_quantization_method")
            )
            is False
        ):
            return (
                f"{model_id} policy on {node.accelerator_model} requires {rule.precision} precision"
            )
    return None


class Validator:
    """C0-C7 plan validator plus mechanism-proposal validation.

    Args:
        candidate_graph: CandidateGraph; required for mechanism/scope checks.
        mechanism_registry: MechanismRegistry; used for duplicate detection.
        tenant_registry: Optional tenant policy service. When present and it
            exposes ``check_plan(plan, snapshot) -> (ok, violations)``, C3 runs.
        slo_predictor: Reserved for a future hard SLO gate; MVP does not call it.
        slo_breach_threshold: Reserved threshold for the future SLO gate.
        resource_map: Optional resource service; when present it owns allocation
            footprint semantics for C5/C6.
    """

    def __init__(
        self,
        candidate_graph=None,
        mechanism_registry=None,
        tenant_registry=None,
        slo_predictor=None,
        slo_breach_threshold: float = 0.5,
        resource_map=None,
        partial_online_admission_mode: str = "off",
    ):
        if partial_online_admission_mode not in _PARTIAL_ONLINE_ADMISSION_MODES:
            raise ValueError("partial_online_admission_mode must be exactly 'off' or 'advisory'")
        self.candidate_graph = candidate_graph
        self.mechanism_registry = mechanism_registry
        self.tenant_registry = tenant_registry
        self.resource_map = resource_map
        self.slo_predictor = slo_predictor
        self.slo_breach_threshold = float(slo_breach_threshold)
        self.partial_online_admission_mode = partial_online_admission_mode

    # ------------------------------------------------------------------
    # Plan validation
    # ------------------------------------------------------------------

    def val_plan(self, plan, cluster_snapshot=None, slow_state=None) -> ValidationResult:
        """Validate a cluster plan against the snapshot and slow state.

        Runs the C0-C6 hierarchy. C0 (structure) short-circuits: a plan that
        does not parse or repeats a job cannot be checked further. The
        remaining tiers all run and their violations are collected together
        (tier-ordered), so one repair pass can fix everything at once.

        Args:
            plan: A typed Plan or any raw form Plan.from_raw accepts.
            cluster_snapshot: The frozen S0 snapshot. Checks that need it
                (existence, coverage, capacity) are skipped when it is None.
            slow_state: The tick's SlowState; C4 reads its swap budget B_t.

        Returns:
            A ValidationResult with .feasible and .violations.
        """
        by: dict[str, list[str]] = {}

        # C0 - structure. Must hold before anything else can be trusted.
        typed, c0 = self._check_structure(plan, cluster_snapshot)
        if c0:
            by["C0"] = c0
            return self._result(by)
        assert typed is not None

        states = (
            cluster_snapshot.get_canonical_job_states() if cluster_snapshot is not None else None
        )

        self._record(by, "C1", self._check_state(typed, states))
        self._record(by, "C2", self._check_coverage(typed, states))
        self._record(by, "C3", self._check_tenant(typed, cluster_snapshot))
        self._record(by, "C4", self._check_swap_budget(typed, cluster_snapshot, slow_state))
        self._record(by, "C5", self._check_capacity(typed, cluster_snapshot))
        self._record(by, "C6", self._check_chain_physics(typed, cluster_snapshot))
        # TODO(v1): Re-enable when SLO/DRO has a clear hard-gate policy.
        # MVP keeps SLO/DRO score-only in agent_tools.compute_sigma.
        # self._record(by, "C7", self._check_slo(typed, cluster_snapshot))

        return self._result(by)

    # ----- C0 structure -----

    @staticmethod
    def _check_structure(plan, snapshot=None) -> tuple[Plan | None, list[str]]:
        """Coerce to a typed Plan and reject duplicate job actions."""
        try:
            typed = Plan.from_raw(
                plan, tick=0, job_kinds=snapshot.job_kinds() if snapshot is not None else None
            )
        except (ValueError, TypeError) as exc:
            return None, [f"C0 structure: plan does not parse ({exc})"]

        violations: list[str] = []
        seen: set[str] = set()
        for action in typed.actions:
            if action.job_id in seen:
                violations.append(f"C0 structure: duplicate action for job {action.job_id}")
            seen.add(action.job_id)
        return typed, violations

    # ----- C1 state legality -----

    @staticmethod
    def _check_state(typed: Plan, states: dict[str, str] | None) -> list[str]:
        """Job exists in the snapshot and the action is legal for its state.

        Existence is only enforced for actions that must target a live job
        (see _EXISTENCE_REQUIRED). State legality is enforced only when the
        job's state is known and a required state is defined.
        """
        if states is None:
            return []
        violations: list[str] = []
        for action in typed.actions:
            jid = action.job_id
            known = jid in states
            if not known and action.type in _EXISTENCE_REQUIRED:
                violations.append(f"C1 state: job {jid} ({action.type.value}) not in snapshot")
                continue
            required = REQUIRED_JOB_STATE.get(action.type)
            actual = states.get(jid)
            if required is not None and actual is not None and actual != required:
                violations.append(
                    f"C1 state: job {jid} {action.type.value} needs state "
                    f"{required!r}, job is {actual!r}"
                )
        return violations

    # ----- C2 coverage -----

    @staticmethod
    def _check_coverage(typed: Plan, states: dict[str, str] | None) -> list[str]:
        """Every job in the snapshot inventory must carry exactly one action."""
        if states is None:
            return []
        covered = typed.job_ids()
        return [
            f"C2 coverage: job {jid} ({state}) has no action in the plan"
            for jid, state in states.items()
            if jid not in covered
        ]

    # ----- C3 tenant / budget -----

    def _check_tenant(self, typed: Plan, snapshot) -> list[str]:
        """Delegate to the tenant registry's policy check when one is wired."""
        registry = self.tenant_registry
        if registry is None or not hasattr(registry, "check_plan"):
            return []
        try:
            ok, violations = registry.check_plan(typed, snapshot)
        except Exception as exc:  # a policy backend error must not crash S5
            return [f"C3 tenant: policy check failed ({exc})"]
        return [] if ok else [f"C3 tenant: {v}" for v in (violations or [])]

    # ----- C4 swap budget -----

    def _check_swap_budget(self, typed: Plan, snapshot, slow_state) -> list[str]:
        """Active-job churn must not exceed the slow loop's swap budget B_t.

        Counts actions in SWAP_BUDGET_ACTIONS (swap) on jobs
        that are currently active - matching the C4 definition that only
        running-workload churn is budgeted.
        """
        budget = getattr(slow_state, "B_t", None)
        if budget is None:
            return []
        active = self._active_job_ids(snapshot)
        churn = [
            a
            for a in typed.actions
            if a.type in SWAP_BUDGET_ACTIONS and (not active or a.job_id in active)
        ]
        if len(churn) > int(budget):
            ids = ", ".join(a.job_id for a in churn)
            return [
                f"C4 swap budget: {len(churn)} churning actions ({ids}) exceed B_t={int(budget)}"
            ]
        return []

    # ----- C5 resource feasibility -----

    def _check_capacity(self, typed: Plan, snapshot) -> list[str]:
        """Use the same pod simulation as candidate sizing and joint selection."""
        if snapshot is None:
            return []
        from src.infra.resource_map import ResourceMapManager

        result = (self.resource_map or ResourceMapManager()).simulate_plan_resources(
            typed, snapshot
        )
        violations = [f"C5 capacity: {violation['message']}" for violation in result.violations]
        total = sum(
            node.total_count * node.accelerators_per_node
            for cluster in snapshot.resource_map.cluster_resource_maps
            for pool in cluster.capacity_pools
            for node in pool.node_types
        )
        if total > 0:
            ceiling = max(1, math.ceil(FOOTPRINT_FLEET_FRACTION * total))
            for action in typed.actions:
                if action.type != ActionType.PLACE:
                    continue
                requested = sum(rank.placement.total_gpus() for rank in action.ladder or [])
                if requested > ceiling:
                    violations.append(
                        f"C5 capacity: job {action.job_id}: ladder holds {requested} GPUs, above "
                        f"the per-job footprint ceiling of {ceiling} "
                        f"({int(FOOTPRINT_FLEET_FRACTION * 100)}% of the {total}-GPU fleet)"
                    )
        return violations

    # ----- C6 chain physics -----

    def _check_chain_physics(self, typed: Plan, snapshot) -> list[str]:
        """Check model/launch policy and optional service-accounting metadata."""
        violations: list[str] = []
        for action in typed.actions:
            if action.type not in LADDER_ACTIONS:
                continue
            violations.extend(self._check_partial_admission(action))
            if not action.ladder:
                violations.append(
                    f"C6 physics: job {action.job_id} {action.type.value} has no ladder"
                )
                continue
            if snapshot is None or action.job_id not in snapshot.job_intents:
                continue
            job = snapshot.get_job_detail(action.job_id).job
            for i, rank in enumerate(action.ladder):
                error = rank_configuration_error(rank.placement, job, snapshot)
                if error:
                    violations.append(f"C6 policy: job {action.job_id} rank {i}: {error}")
        return violations

    def _check_partial_admission(self, action) -> list[str]:
        """Validate service accounting, rank shares, and guarded online admission."""
        prefix = f"C6 admission: job {action.job_id}"
        violations: list[str] = []
        assessment = getattr(action, "prediction_assessment", None)
        if assessment is not None and not isinstance(assessment, dict):
            violations.append(f"{prefix} prediction_assessment must be a dict")
            assessment = {}
        assessment = assessment or {}
        point_estimate = assessment.get("basis") in {
            "aic_direct_point",
            "composed_point_estimate",
        }
        exploratory = point_estimate and assessment.get("kind") == "exploratory"
        if assessment and not point_estimate:
            violations.append(f"{prefix} prediction_assessment basis is unsupported")
        if point_estimate and assessment.get("queue_slo_verified") is not False:
            violations.append(f"{prefix} Direct prediction cannot verify queue SLOs")
        if point_estimate and assessment.get("kind") not in {"point", "exploratory"}:
            violations.append(f"{prefix} prediction_assessment kind is invalid")
        if exploratory and assessment.get("status") not in _SOFT_PREDICTION_STATUSES:
            violations.append(f"{prefix} exploratory prediction status is not recognized")
        if exploratory and action.type != ActionType.PLACE:
            violations.append(f"{prefix} exploratory prediction is supported only for PLACE")
        if (
            point_estimate
            and assessment.get("kind") == "point"
            and assessment.get("status") != "success"
        ):
            violations.append(f"{prefix} point prediction status must be 'success'")
        if (
            point_estimate
            and action.queue_slo_verified is not None
            and action.queue_slo_verified is not False
        ):
            violations.append(f"{prefix} queue_slo_verified must be false for point prediction")
        if action.queue_state is not None and action.queue_state not in {
            "stable",
            "unstable",
            "unmodeled",
            "not_applicable",
        }:
            violations.append(f"{prefix} queue_state is invalid")
        if action.type == ActionType.SWAP and action.rehabilitation_status is not None:
            if action.rehabilitation_status not in {"critical", "degraded"}:
                violations.append(f"{prefix} SWAP requires critical/degraded rehabilitation")
            swap_gain = self._finite_number(action.swap_gain_over_keep)
            if swap_gain is None or swap_gain <= 0:
                violations.append(f"{prefix} SWAP must improve on KEEP baseline")
        accounting_present = any(
            getattr(action, name) is not None for name in _SERVICE_ACCOUNTING_FIELDS
        )
        fraction = self._finite_number(action.served_fraction)
        if not accounting_present:
            return self._check_rank_traffic_shares(action, fraction, prefix)

        positive: dict[str, float] = {}
        for name in ("target_tps", "achieved_tps"):
            number = self._finite_number(getattr(action, name))
            if number is None or number <= 0.0:
                violations.append(f"{prefix} {name} must be a finite positive number")
            else:
                positive[name] = number

        admitted = None
        if action.admitted_tps is not None:
            admitted = self._finite_number(action.admitted_tps)
            if admitted is None or admitted <= 0.0:
                violations.append(f"{prefix} admitted_tps must be a finite positive number")
                admitted = None

        unmet = self._finite_number(action.unmet_tps)
        if unmet is None or unmet < 0.0:
            violations.append(f"{prefix} unmet_tps must be a finite non-negative number")

        if fraction is None or fraction <= 0.0 or fraction > 1.0:
            violations.append(f"{prefix} served_fraction must be finite and in (0, 1]")

        if not isinstance(action.meets_target, bool):
            violations.append(f"{prefix} meets_target must be a boolean")
        if action.admission_mode == "enforced":
            violations.append(
                f"{prefix} admission_mode='enforced' is unsupported by the downstream router"
            )
        elif action.admission_mode is not None and action.admission_mode != "advisory":
            violations.append(f"{prefix} admission_mode must be 'advisory' when present")

        target = positive.get("target_tps")
        achieved = positive.get("achieved_tps")
        has_latency_target = any(
            target_value is not None
            for target_value in (action.target_p99_ttft_ms, action.target_p99_tpot_ms)
        )
        if (
            admitted is not None
            and achieved is not None
            and not self._admission_close(admitted, achieved)
        ):
            violations.append(f"{prefix} admitted_tps must approximately equal achieved_tps")
        if target is not None:
            for name, value in (("admitted_tps", admitted), ("achieved_tps", achieved)):
                if (
                    value is not None
                    and value > target
                    and not self._admission_close(value, target)
                ):
                    violations.append(f"{prefix} {name} must be <= target_tps")
        if (
            target is not None
            and achieved is not None
            and unmet is not None
            and not self._admission_close(unmet, max(0.0, target - achieved))
        ):
            violations.append(
                f"{prefix} unmet_tps must approximately equal target_tps - achieved_tps"
            )
        if (
            target is not None
            and achieved is not None
            and fraction is not None
            and not self._admission_close(fraction, min(1.0, achieved / target))
        ):
            violations.append(
                f"{prefix} served_fraction must approximately equal achieved_tps / target_tps"
            )
        if target is not None and achieved is not None and isinstance(action.meets_target, bool):
            throughput_met = achieved >= target or self._admission_close(achieved, target)
            invalid_meets_target = action.meets_target and not throughput_met
            invalid_miss = not action.meets_target and throughput_met and not has_latency_target
            if invalid_meets_target or invalid_miss:
                violations.append(
                    f"{prefix} meets_target must match whether achieved_tps meets target_tps "
                    "and any declared latency SLO"
                )

        if has_latency_target and fraction is not None and fraction < 1.0 and not point_estimate:
            if admitted is None:
                violations.append(f"{prefix} online partial service requires admitted_tps")
            if action.admission_mode != "advisory":
                violations.append(
                    f"{prefix} online partial service requires admission_mode='advisory'"
                )
            if self.partial_online_admission_mode != "advisory":
                violations.append(
                    f"{prefix} advisory online partial service is disabled by the validator"
                )

        violations.extend(self._check_rank_traffic_shares(action, fraction, prefix))
        return violations

    @classmethod
    def _check_rank_traffic_shares(cls, action, fraction, prefix: str) -> list[str]:
        """Validate explicit shares and require them for partial or multi-rank service."""
        ranks = list(action.ladder or [])
        if not ranks:
            return []
        explicit_share = any(rank.placement.rank_traffic_share is not None for rank in ranks)
        assessment = getattr(action, "prediction_assessment", None) or {}
        if assessment.get("kind") == "exploratory" and not explicit_share and len(ranks) == 1:
            return []
        partial_service = fraction is not None and fraction < 1.0
        point_estimate = assessment.get("basis") in {
            "aic_direct_point",
            "composed_point_estimate",
        }
        if len(ranks) == 1 and not explicit_share and (point_estimate or not partial_service):
            return []

        violations: list[str] = []
        shares: list[float] = []
        for index, rank in enumerate(ranks):
            share = cls._finite_number(rank.placement.rank_traffic_share)
            if share is None or share <= 0.0 or share > 1.0:
                violations.append(
                    f"{prefix} rank {index} rank_traffic_share must be finite and in (0, 1]"
                )
            else:
                shares.append(share)

        expected = 1.0 if point_estimate else fraction if fraction is not None else 1.0
        if len(shares) == len(ranks) and not cls._admission_close(sum(shares), expected):
            expected_name = (
                "1 for point-estimate routing"
                if point_estimate
                else "served_fraction"
                if action.served_fraction is not None
                else "1"
            )
            violations.append(
                f"{prefix} rank_traffic_share sum must approximately equal {expected_name}"
            )
        return violations

    @staticmethod
    def _finite_number(value) -> float | None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        number = float(value)
        return number if math.isfinite(number) else None

    @staticmethod
    def _admission_close(left: float, right: float) -> bool:
        return math.isclose(
            left,
            right,
            rel_tol=_ADMISSION_REL_TOL,
            abs_tol=_ADMISSION_ABS_TOL,
        )

    # ----- Future C7 SLO chance (disabled in MVP) -----

    def _check_slo(self, typed: Plan, snapshot) -> list[str]:
        """Future hard SLO gate; intentionally not called in MVP.

        SLO/DRO risk is currently score-only via agent_tools.compute_sigma.
        """
        predictor = self.slo_predictor
        if predictor is None:
            return []
        violations: list[str] = []
        for action in typed.actions:
            if action.type not in LADDER_ACTIONS or not action.ladder:
                continue
            try:
                pr = float(predictor(action, snapshot))
            except Exception:
                continue
            if pr > self.slo_breach_threshold:
                violations.append(
                    f"C7 SLO: job {action.job_id} predicted breach probability "
                    f"{pr:.2f} exceeds {self.slo_breach_threshold:.2f}"
                )
        return violations

    # ------------------------------------------------------------------
    # Mechanism-proposal validation
    # ------------------------------------------------------------------

    def val_mechanism_proposal(self, proposal) -> tuple[bool, list[str]]:
        """Validate a new-mechanism proposal before the registry admits it.

        Checks (mirroring the admission path): every edge exists in the graph;
        the bundle topology only uses X->V and V->Y edges; the proposal is not
        a duplicate of an existing mechanism; and the scope is well-formed
        (delegated to val_scopeability).

        Args:
            proposal: a Mechanism, or a dict with edge_ids / scope / narrative.

        Returns:
            (ok, violations).
        """
        try:
            mechanism = self._as_mechanism(proposal)
        except (TypeError, ValueError) as exc:
            return False, [f"mechanism: proposal does not parse ({exc})"]
        violations: list[str] = []

        if not mechanism.edge_ids:
            violations.append("mechanism: proposal has no edges")

        cg = self.candidate_graph
        if cg is None:
            violations.append("mechanism: validator has no candidate_graph bound")
        else:
            edge_objs = []
            for eid in mechanism.edge_ids:
                if eid not in cg.edge_table:
                    violations.append(f"mechanism: edge {eid!r} not in CandidateGraph")
                else:
                    edge_objs.append(cg.edge_table[eid])
            if edge_objs:
                if not cg.val_topology(edge_objs):
                    violations.append(
                        "mechanism: topology violation - only X->V and V->Y edges allowed"
                    )
                else:
                    if not cg.check_connected(edge_objs):
                        violations.append("mechanism: edge bundle is disconnected")
                    if not self._has_complete_path(edge_objs):
                        violations.append("mechanism: edge bundle has no complete X->V->Y path")

        if self.mechanism_registry is not None:
            is_dup, existing = self.mechanism_registry.is_duplicate_mechanism(mechanism)
            if is_dup:
                violations.append(f"mechanism: duplicate of existing mechanism {existing}")

        ok_scope, scope_violations = self.val_scopeability(mechanism.scope)
        if not ok_scope:
            violations.extend(scope_violations)

        return len(violations) == 0, violations

    def val_scopeability(self, scope) -> tuple[bool, list[str]]:
        """Validate a mechanism scope.

        Structural checks always run: scope is a dict, names at least one X or
        V variable, uses known workload/model qualifiers, and has well-formed
        conditions. Graph checks ensure scoped and conditioned variables have
        the expected node types.

        Args:
            scope: The proposal's canonical scope dict.

        Returns:
            (ok, violations).
        """
        try:
            scope = self._canonical_scope(scope)
        except ValueError as exc:
            return False, [f"scope: {exc}"]

        x_vars = scope["x"]
        v_vars = scope["v"]
        violations: list[str] = []
        if not x_vars:
            violations.append("scope: must name at least one X variable")

        workload_type = scope.get("workload_type")
        if workload_type is not None and str(workload_type).lower() not in _KNOWN_WORKLOAD_TYPES:
            violations.append(
                f"scope: unknown workload_type {workload_type!r} "
                f"(expected one of {sorted(_KNOWN_WORKLOAD_TYPES)})"
            )

        model_type = scope.get("model_type")
        if model_type is not None and str(model_type).lower() not in _KNOWN_MODEL_TYPES:
            violations.append(
                f"scope: unknown model_type {model_type!r} "
                f"(expected one of {sorted(_KNOWN_MODEL_TYPES)})"
            )

        conditions = scope["conditions"]

        condition_features = []
        for index, condition in enumerate(conditions):
            if not isinstance(condition, dict):
                violations.append(f"scope: conditions[{index}] must be a dict")
                continue
            feature = condition.get("feature")
            operator = condition.get("op")
            value = condition.get("value")
            if not isinstance(feature, str) or not feature:
                violations.append(f"scope: conditions[{index}].feature must be a non-empty string")
            else:
                condition_features.append((index, feature))
            if operator not in _CONDITION_OPERATORS:
                violations.append(
                    f"scope: conditions[{index}].op {operator!r} is unknown "
                    f"(expected one of {sorted(_CONDITION_OPERATORS)})"
                )
            if operator in {">", "<", ">=", "<="} and (
                isinstance(value, bool) or not isinstance(value, (int, float))
            ):
                violations.append(
                    f"scope: conditions[{index}].value must be numeric for {operator}"
                )
            elif operator == "==" and not isinstance(value, (bool, int, float)):
                violations.append(
                    f"scope: conditions[{index}].value must be boolean or numeric for =="
                )

        cg = self.candidate_graph
        if cg is not None:
            node_table = cg.node_table
            for var in x_vars:
                node = node_table.get(var)
                if node is None:
                    violations.append(f"scope: X variable {var!r} is not a graph node")
                elif node.node_type != "X":
                    violations.append(f"scope: {var!r} is a {node.node_type} node, not X")
            for var in v_vars:
                node = node_table.get(var)
                if node is None:
                    violations.append(f"scope: V variable {var!r} is not a graph node")
                elif node.node_type != "V":
                    violations.append(f"scope: {var!r} is a {node.node_type} node, not V")
            for index, feature in condition_features:
                node = node_table.get(feature)
                if node is None:
                    violations.append(
                        f"scope: conditions[{index}].feature {feature!r} is not a graph node"
                    )
                elif node.node_type != "X":
                    violations.append(
                        f"scope: conditions[{index}].feature {feature!r} is a "
                        f"{node.node_type} node, not X"
                    )

        return len(violations) == 0, violations

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _result(by_constraint: dict[str, list[str]]) -> ValidationResult:
        """Flatten per-constraint violations into a tier-ordered result."""
        ordered = [v for code in sorted(by_constraint) for v in by_constraint[code]]
        return ValidationResult(
            feasible=len(ordered) == 0,
            violations=ordered,
            by_constraint=by_constraint,
        )

    @staticmethod
    def _record(by: dict[str, list[str]], code: str, violations: list[str]) -> None:
        if violations:
            by[code] = violations

    @classmethod
    def _as_mechanism(cls, proposal) -> Mechanism:
        """Coerce a proposal dict into a Mechanism (pass objects through)."""
        if isinstance(proposal, Mechanism):
            proposal.scope = cls._canonical_scope(proposal.scope)
            return proposal
        if isinstance(proposal, dict):
            scope = proposal.get("scope") or proposal.get("applicable_to") or {}
            return Mechanism(
                edge_ids=list(proposal.get("edge_ids", [])),
                scope=cls._canonical_scope(scope),
                narrative=str(proposal.get("narrative", proposal.get("llm_blurb", ""))),
            )
        raise ValueError(
            f"mechanism proposal must be a Mechanism or dict, got {type(proposal).__name__}"
        )

    @staticmethod
    def _canonical_scope(scope) -> dict[str, Any]:
        if not isinstance(scope, dict):
            raise ValueError("scope must be a dict")
        unknown = sorted(set(scope) - _ALLOWED_SCOPE_KEYS)
        if unknown:
            raise ValueError(f"unknown scope keys: {unknown}")

        def variables(key: str) -> list[str]:
            value = scope.get(key, [])
            if not isinstance(value, list) or not all(
                isinstance(item, str) and item for item in value
            ):
                raise ValueError(f"{key} must be a list of non-empty strings")
            return sorted(set(value))

        conditions = scope.get("conditions", [])
        if not isinstance(conditions, list):
            raise ValueError("conditions must be a list")
        condition_keys = {"feature", "op", "value"}
        if any(
            not isinstance(condition, dict) or set(condition) != condition_keys
            for condition in conditions
        ):
            raise ValueError("conditions require feature, op, and value")

        return {
            "x": variables("x"),
            "v": variables("v"),
            "workload_type": str(scope.get("workload_type", "any")).lower(),
            "model_type": str(scope.get("model_type", "any")).lower(),
            "conditions": [dict(condition) for condition in conditions],
        }

    @staticmethod
    def _has_complete_path(edges) -> bool:
        mediators = {edge.dst for edge in edges if edge.src_type == "X" and edge.dst_type == "V"}
        return any(
            edge.src in mediators and edge.src_type == "V" and edge.dst_type == "Y"
            for edge in edges
        )

    @staticmethod
    def _active_job_ids(snapshot) -> set[str]:
        if snapshot is None:
            return set()
        return {view.job["job_id"] for view in snapshot.active_jobs()}

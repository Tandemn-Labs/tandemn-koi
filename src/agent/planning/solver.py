"""Time-limited joint menu optimization and independent verification of whole assignments."""

import math
import time
from collections import defaultdict
from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from src.agent.planning.decision import complete_target, current_ranks
from src.agent.planning.scoring import score_plan
from src.agent.planning.session import fingerprint
from src.agent.planning.transitions import Change
from src.core.models import ActionType, Plan, PlanAction, target_key
from src.system.infra.resource_map import ResourceMapManager


@dataclass(frozen=True)
class Option:
    ref: str
    action: PlanAction
    terms: dict
    change: Change
    identity: str

    @property
    def gain(self):
        return self.terms["gain"]


@dataclass(frozen=True)
class Assignment:
    ref: str
    choices: dict[str, str]
    score: float
    swaps: int
    added_gpus: int
    exposure: dict[str, float]
    violations: list[str]
    identity: tuple[str, ...]

    @property
    def order(self):
        return (
            -self.score,
            max(self.exposure.values(), default=0),
            self.swaps,
            self.added_gpus,
            self.identity,
        )


class FleetSolver:
    """The only writer of the verified incumbent. Solver proposals never bypass C0-C6."""

    def __init__(self, inputs, transitions, validator):
        self.inputs = inputs
        self.snapshot = inputs.cluster_snapshot
        self.transitions = transitions
        self.validator = validator
        self.jobs = sorted(self.snapshot.get_canonical_job_states())
        self.options: dict[str, Option] = {}
        self.by_identity: dict[str, Option] = {}
        self.menu: dict[str, list[str]] = {j: [] for j in self.jobs}
        self.plans: dict[str, Assignment] = {}
        self.destinations: dict[str, Assignment] = {}
        self.by_choices: dict[tuple, str] = {}
        self.excluded: set[str] = set()
        self.incumbent: Assignment | None = None
        self.base_score = 0.0
        self.base = {}
        for jid in self.jobs:
            waiting = self.snapshot.get_job_detail(jid).job["status"] == "queued"
            if waiting:
                self.base_score -= inputs.penalty(jid)
            action = PlanAction(
                jid,
                ActionType.DEFER if waiting else ActionType.KEEP,
                rationale="No higher-value reachable admission"
                if waiting
                else "Preserve committed intent",
            )
            ref = f"{self.snapshot.tick}:b{len(self.options)}"
            self.base[jid] = ref
            self.add(ref, action, {"gain": 0.0})
        self.baseline = self.verify(self.base)

    def add(self, ref: str, action: PlanAction, terms: dict):
        if ref not in self.options:
            identity = fingerprint(
                [
                    action.job_id,
                    action.type,
                    sorted(fingerprint(r.placement) for r in action.ladder or []),
                ]
            )
            # A capacity-sized split can resolve to an already evaluated explicit split.
            # Keep both caller handles but one solver variable and one exclusion identity.
            if identity in self.by_identity:
                self.options[ref] = self.by_identity[identity]
                return
            change = self.transitions.change(action)
            if (
                action.queue_state == "unstable"
                and self.validator.partial_online_admission_mode == "off"
            ):
                change.violations.append("unstable queue: idle placement disabled")
            self.options[ref] = Option(ref, action, terms, change, identity)
            self.by_identity[identity] = self.options[ref]
            self.menu[action.job_id].append(ref)

    def proposal(self, choices) -> Plan:
        return Plan(self.snapshot.tick, [self.options[choices[jid]].action for jid in self.jobs])

    def verify(self, choices: dict[str, str], *, destination=False) -> Assignment:
        choices = {j: self.options[r].ref if r in self.options else r for j, r in choices.items()}
        if set(choices) != set(self.jobs) or any(choices[j] not in self.menu[j] for j in self.jobs):
            raise ValueError("assignment must use one evaluated option per job")
        key = tuple(choices[j] for j in self.jobs)
        if not destination and key in self.by_choices:
            return self.plans[self.by_choices[key]]
        options = [self.options[r] for r in key]
        plan = self.proposal(choices)
        if destination:
            exposure, violations = {}, list(self.transitions.conflicts)
            if self.transitions.outstanding:
                witness = ResourceMapManager().simulate_plan_resources(plan, self.snapshot)
                if witness.feasible:
                    try:
                        self.transitions.pack(self.transitions.outstanding, witness.remaining)
                    except ValueError as exc:
                        violations.append(f"destination loses pending intent: {exc}")
        else:
            exposure, violations = self.transitions.verify(o.change for o in options)
        try:
            complete_target(plan, self.snapshot)
        except ValueError as exc:
            violations.append(str(exc))
        policy = self.inputs.slow_state
        if destination:
            policy = replace(policy, B_t=len(self.jobs))
        result = self.validator.val_plan(
            plan=plan, cluster_snapshot=self.snapshot, slow_state=policy
        )
        if not result.feasible:
            violations.extend(result.violations or ["validator rejected assignment"])
        ref = (
            f"{self.snapshot.tick}:future{len(self.destinations)}"
            if destination
            else f"{self.snapshot.tick}:p{len(self.plans)}"
        )
        assignment = Assignment(
            ref,
            dict(zip(self.jobs, key, strict=True)),
            score_plan(self.base_score, options),
            sum(o.action.type == ActionType.SWAP for o in options),
            sum(sum(widths) for o in options for widths in o.change.pods.values()),
            exposure,
            violations,
            tuple(o.identity for o in options),
        )
        if destination:
            self.destinations[ref] = assignment
            return assignment
        self.by_choices[key] = ref
        self.plans[ref] = assignment
        if not violations and (self.incumbent is None or assignment.order < self.incumbent.order):
            self.incumbent = assignment
        return assignment

    def reject(self, ref: str):
        self.excluded.add(ref)
        self.incumbent = min(
            (p for p in self.plans.values() if p.ref not in self.excluded and not p.violations),
            key=lambda p: p.order,
            default=None,
        )

    def extend_incumbent(self, refs, fixed=None):
        """Keep a verified admission witness even if the subsequent MILP times out."""
        if not self.incumbent:
            return
        choices = {**self.incumbent.choices, **(fixed or {})}
        pods: dict[str, list[int]] = defaultdict(list)
        for ref in choices.values():
            for key, widths in self.options[ref].change.pods.items():
                pods[key].extend(widths)
        free = dict(self.transitions.free)
        try:
            free.update(self.transitions.pack(pods))
        except ValueError:
            return
        candidates = [self.options[r] for r in refs if r in self.options]
        for option in sorted(candidates, key=lambda o: (-o.gain, o.identity)):
            jid = option.action.job_id
            if (
                option.gain <= 0
                or option.change.violations
                or self.options[choices[jid]].action.type != ActionType.DEFER
            ):
                continue
            try:
                free.update(self.transitions.pack(option.change.pods, free))
            except ValueError:
                continue
            choices[jid] = option.ref
        if choices != self.incumbent.choices:
            self.verify(choices)

    def score_batch(self, edits: list[dict], base_ref: str | None, deadline: float, top=16):
        """Reject impossible rows in bulk. Rejected rows never take an eligible finalist slot."""
        base = self.plans[base_ref].choices if base_ref else self.base
        index = {ref: i for i, ref in enumerate(self.options)}
        columns = {j: i for i, j in enumerate(self.jobs)}
        gains = np.array([o.gain for o in self.options.values()])
        churn = np.array([int(o.action.type == ActionType.SWAP) for o in self.options.values()])
        invalid = np.array([bool(o.change.violations) for o in self.options.values()])
        costs = np.array(
            [sum(sum(w) for w in o.change.pods.values()) for o in self.options.values()]
        )
        constraints = []
        for target in {t for o in self.options.values() for t in o.change.pods}:
            free = self.transitions.free[target]
            widths = [o.change.pods.get(target, ()) for o in self.options.values()]
            for k in {1, *(w for row in widths for w in row)}:
                needs = np.array([sum(w // k for w in row) for row in widths])
                constraints.append((needs, sum(n // k for n in free)))
        risks = {
            g: np.array([o.change.lost.get(g, 0.0) for o in self.options.values()])
            for g in {g for o in self.options.values() for g in o.change.lost}
            if self.transitions.capacity[g] > 0
        }
        base_row = np.array([index[base[j]] for j in self.jobs], dtype=np.int32)
        block_size = max(1, 250_000 // max(1, len(columns)))
        ranked: list[tuple] = []
        rejected_sample = None
        scored = 0
        for start in range(0, len(edits), block_size):
            if time.monotonic() >= deadline:
                break
            block = edits[start : start + block_size]
            matrix = np.tile(base_row, (len(block), 1))
            for row, edit in enumerate(block):
                for jid, ref in edit.items():
                    if ref not in self.options or self.options[ref].action.job_id != jid:
                        raise ValueError(f"{ref} is not an evaluated option for {jid}")
                    matrix[row, columns[jid]] = index[ref]
            scores = self.base_score + gains[matrix].sum(axis=1)
            swaps = churn[matrix].sum(axis=1)
            valid = ~invalid[matrix].any(axis=1) & (swaps <= self.inputs.slow_state.B_t)
            peak = np.zeros(len(block))
            for needs, ceiling in constraints:
                valid &= needs[matrix].sum(axis=1) <= ceiling
            for group, losses in risks.items():
                amount = losses[matrix].sum(axis=1)
                valid &= amount <= self.transitions.allowance(group) + 1e-9
                peak = np.maximum(peak, amount / self.transitions.capacity[group])
            footprints = costs[matrix].sum(axis=1)
            scored += len(block)
            if rejected_sample is None and not valid.all():
                rejected_sample = start + int(np.flatnonzero(~valid)[0])
            ranked.extend(
                (-scores[i], peak[i], swaps[i], footprints[i], start + i)
                for i in np.flatnonzero(valid)
            )
        checked: list[Assignment] = []
        seen = set()
        for negative, _, _, _, index_in_batch in sorted(ranked):
            if len(checked) >= top or time.monotonic() >= deadline:
                break
            plan = self.verify({**base, **edits[index_in_batch]})
            if not math.isclose(plan.score, -negative, abs_tol=1e-8):
                raise ArithmeticError("batch and verified scalar scores disagree")
            if plan.ref in seen or plan.ref in self.excluded:
                continue
            seen.add(plan.ref)
            if not plan.violations:
                checked.append(plan)
            elif rejected_sample is None:
                rejected_sample = index_in_batch
        if rejected_sample is not None and time.monotonic() < deadline:
            checked.append(self.verify({**base, **edits[rejected_sample]}))
        return checked, scored

    def _destination_inventory(self, options):
        """Only remove movable jobs in the counterfactual. Keep all external commitments."""
        movable = {o.action.job_id for o in options if o.action.type == ActionType.SWAP}
        free, errors = ResourceMapManager._remaining(self.snapshot.resource_map, movable)
        if errors:
            raise ValueError(errors[0]["message"])
        free.update(self.transitions.pack(self.transitions.outstanding, free))
        demands = {}
        for o in options:
            jid = o.action.job_id
            if jid not in movable:
                demands[o.ref] = o.change.pods
                continue
            ranks = o.action.ladder or current_ranks(self.snapshot.job_intents[jid])
            pods = defaultdict(list)
            for r in ranks:
                p = r.placement
                pods[target_key(p)].extend(
                    [p.tensor_parallelism] * (p.pipeline_parallelism * p.max_chains)
                )
            demands[o.ref] = pods
        return free, demands

    def solve(
        self, deadline, *, force=None, forbid=(), reserves=None, finalists=2, destination=False
    ):
        """One binary per option, one equality per job. Cut failed packings and retry."""
        if time.monotonic() >= deadline:
            return {"status": "deadline", "plans": []}
        force = force or {}
        reserves = reserves or {}
        if set(force) - self.menu.keys() or set(forbid) - self.options.keys():
            raise ValueError("unknown job or option in restriction")
        force = {j: self.options[r].ref if r in self.options else r for j, r in force.items()}
        forbid = {self.options[r].ref for r in forbid}
        if any(ref not in self.menu[jid] for jid, ref in force.items()):
            raise ValueError("forced option must belong to its job")
        if any(
            key not in self.transitions.free or type(n) is not int or n < 0
            for key, n in reserves.items()
        ):
            raise ValueError("reserves require an exact target key and nonnegative GPU count")
        options = [
            o
            for o in self.by_identity.values()
            if o.ref not in forbid
            and force.get(o.action.job_id, o.ref) == o.ref
            and not o.change.violations
        ]
        options.sort(key=lambda o: (o.action.job_id, o.identity))
        if {o.action.job_id for o in options} != set(self.jobs):
            return {"status": "infeasible", "plans": [], "reason": "empty restricted menu"}
        if not options:
            return {"status": "empty", "plans": [self.baseline.ref]}
        indexes = {o.ref: i for i, o in enumerate(options)}
        if destination:
            free_by_target, demands = self._destination_inventory(options)
        else:
            free_by_target = self.transitions.free
            demands = {o.ref: o.change.pods for o in options}
        by_job: dict[str, dict] = defaultdict(dict)
        by_target: dict[str, dict] = defaultdict(dict)
        by_group: dict[str, dict] = defaultdict(dict)
        swaps = {}
        for i, option in enumerate(options):
            by_job[option.action.job_id][i] = 1
            if option.action.type == ActionType.SWAP:
                swaps[i] = 1
            for target, widths in demands[option.ref].items():
                by_target[target][i] = widths
            if not destination:
                for group, loss in option.change.lost.items():
                    if loss > 0:
                        by_group[group][i] = loss
        rows = []
        cols = []
        values = []
        lower = []
        upper: list[float] = []

        def constraint(coeffs, maximum, minimum=-np.inf):
            rows.extend([len(upper)] * len(coeffs))
            cols.extend(coeffs)
            values.extend(coeffs.values())
            lower.append(minimum)
            upper.append(maximum)

        for jobs in by_job.values():
            constraint(jobs, 1, 1)
        peak_column = len(options)
        if not destination:
            constraint(swaps, self.inputs.slow_state.B_t)
        for group, coefficients in by_group.items():
            constraint(coefficients, self.transitions.allowance(group))
            constraint({**coefficients, peak_column: -self.transitions.capacity[group]}, 0)
        for target in sorted(by_target.keys() | reserves.keys()):
            requests = by_target[target]
            free = free_by_target[target]
            constraint(
                {i: sum(w) for i, w in requests.items()}, sum(free) - reserves.get(target, 0)
            )
            # Necessary pod-width cuts reject e.g. a TP4 on two 2-GPU fragments.
            for width in sorted({w for widths in requests.values() for w in widths if w > 1}):
                constraint(
                    {i: sum(w // width for w in widths) for i, widths in requests.items()},
                    sum(n // width for n in free),
                )

        def cut(choices):
            if all(ref in indexes for ref in choices.values()):
                constraint({indexes[r]: 1 for r in choices.values()}, len(choices) - 1)

        if not destination:
            for ref in sorted(self.excluded):
                cut(self.plans[ref].choices)
        found: list[str] = []
        rejected: list[str] = []
        bound = None
        status = "deadline"
        costs = np.array([-o.gain for o in options] + [0.0])
        integrality = np.array([1] * len(options) + [0])
        footprint = np.array([sum(sum(w) for w in demands[o.ref].values()) for o in options] + [0])
        change_cost = np.array([int(i in swaps) for i in range(len(options))] + [0])
        # One fewer change dominates the largest possible difference in footprint.
        secondary = change_cost * (1 + sum(sum(f) for f in free_by_target.values())) + footprint

        def minimize(objective, fixed):
            matrix = coo_matrix(
                (
                    np.asarray(values, dtype=float),
                    (np.asarray(rows, dtype=int), np.asarray(cols, dtype=int)),
                ),
                shape=(len(upper), len(options) + 1),
            ).tocsc()
            return milp(
                objective,
                integrality=integrality,
                bounds=Bounds(0, 1),
                constraints=[LinearConstraint(matrix, lower, upper), *fixed],
                options={"time_limit": max(0.001, deadline - time.monotonic()), "mip_rel_gap": 0.0},
            )

        while time.monotonic() < deadline and len(found) < finalists and len(rejected) < 32:
            result = minimize(costs, [])
            if result.x is None:
                if result.status == 2:
                    status = "infeasible" if not found else "exhausted"
                break
            if bound is None and getattr(result, "mip_dual_bound", None) is not None:
                bound = self.base_score - float(result.mip_dual_bound)
            # Optimize ties over the *entire* primary-optimal face, not just the
            # first two arbitrary incumbents returned by HiGHS.
            point = result.x
            if result.success:
                fixed = [LinearConstraint(costs, -np.inf, result.fun)]
                phases = [secondary]
                if by_group:
                    phases.insert(0, np.array([0.0] * len(options) + [1.0]))
                for objective in phases:
                    if time.monotonic() >= deadline:
                        break
                    tied = minimize(objective, fixed)
                    if tied.x is None or costs @ tied.x > result.fun + 1e-10:
                        break
                    point = tied.x
                    fixed.append(LinearConstraint(objective, -np.inf, tied.fun))
            choices = {
                o.action.job_id: o.ref for o, x in zip(options, point[:-1], strict=True) if x > 0.5
            }
            if len(choices) != len(self.jobs):
                break
            proposal = self.verify(choices, destination=destination)
            cut(choices)
            if proposal.violations or proposal.ref in self.excluded:
                rejected.append(proposal.ref)
            else:
                found.append(proposal.ref)
                status = "verified" if result.success else "time_limited"
        archive = self.destinations if destination else self.plans
        found.sort(key=lambda r: archive[r].order)
        return {
            "status": status,
            "plans": found,
            "rejected": rejected,
            "menu_upper_bound": bound,
            "view": "destination" if destination else "reachable",
        }

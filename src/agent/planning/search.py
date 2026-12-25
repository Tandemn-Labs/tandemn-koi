"""Search over sparse, resolved ladders. References are local to one decision tick."""

import json
import math
import time
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, wait
from copy import deepcopy
from dataclasses import asdict
from itertools import product

from src.agent.planning.decision import materialize
from src.agent.planning.evaluation import (
    ENGINE_FIELDS,
    STRESS,
    TPS,
    Draft,
    ForecastPool,
    ScoringInputs,
    check_engine_support,
    resolve_draft,
    score_option,
)
from src.agent.planning.finalists import (
    WEIGHTS,
    rank_finalists,
    select_finalists,
)
from src.agent.planning.knowledge import EvidenceIndex, qualify
from src.agent.planning.scoring import demand, thresholds
from src.agent.planning.session import Deadlines, fingerprint, predictor_identity, recording
from src.agent.planning.solver import FleetSolver
from src.agent.planning.transitions import TransitionModel
from src.agent.prediction.backends.aic import AICBackend
from src.agent.prediction.compatibility import canonicalize_gpu
from src.config.hyperparameters import GAMMA_SLO
from src.core.models import ActionType, Plan, PlanAction, RankPlanningView, target_key
from src.system.infra.resource_map import current_ranks
from src.validation import Validator

STRATEGIES = (
    "evidence",
    "global",
    "local",
    "resource",
    "mechanism",
    "uncertainty",
    "evolution",
    "agent",
)
INITIAL_ALLOCATION = {
    "evidence": 0.125,
    "mechanism": 0.125,
    "global": 0.2,
    "local": 0.10,
    "evolution": 0.10,
    "resource": 0.2,
    "uncertainty": 0.075,
    "agent": 0.075,
}


def geometry(p, edits=()):
    return {
        "target": list(p.target),
        "tp": p.tensor_parallelism,
        "pp": p.pipeline_parallelism,
        "max_chains": p.max_chains,
        "min_chains": p.min_chains,
        "share": p.rank_traffic_share,
        "engine": p.engine_name,
        **{field: getattr(p, field) for field in edits if getattr(p, field) is not None},
    }


class SearchSession:
    """Single-writer archive shared across roots, children, solver calls and one S5 repair."""

    def __init__(
        self, snapshot, settings, store, registry, services, validator, limits, config, trace, seeds
    ):
        windows = Deadlines.start(float(config["wall_clock_sec"]), config.get("tick_deadline"))
        self.deadline = windows.finish
        self.challenge_deadline = windows.challenge
        self.search_deadline = windows.search
        if settings.tick != snapshot.tick:
            raise ValueError("mismatched settings and inventory tick")
        self.snapshot = snapshot = deepcopy(snapshot)
        self.trace = trace
        self.seeds = seeds
        self.validator = validator
        self.live_registry = registry
        self.predictor = predictor_identity(services["surrogate"])
        primary = getattr(services["surrogate"], "primary", None)
        self.direct = isinstance(primary, AICBackend)
        self.engine_support = frozenset(
            getattr(
                services["surrogate"],
                "supported_engine_fields",
                getattr(primary, "supported_engine_fields", ()),
            )
        )
        self.transitions = TransitionModel(snapshot, limits, validator.resource_map)
        self.resource_map = self.transitions.resource_map
        self.inputs = ScoringInputs.freeze(
            snapshot,
            settings,
            store,
            registry,
            services,
            self.transitions.resources,
            config.get("evidence_cutoff") or time.time(),
            max(1, config.get("tick_interval_sec", 300)),
        )
        self.solver = FleetSolver(self.inputs, self.transitions, validator)
        self.proposal_validator = Validator(
            self.inputs.candidate_graph, self.inputs.mechanism_registry
        )
        self.pool = ForecastPool(
            self.inputs,
            services["surrogate"],
            config["surrogate_call_budget"],
            config["prediction_workers"],
            services.get("workers"),
        )
        self.drafts: dict[str, Draft] = {}
        self.draft_pods: dict[str, dict[str, list[int]]] = {}
        self.keys: dict[tuple, str] = {}
        self.failures: dict[str, str] = {}
        self.hypotheses: dict[str, dict] = {}
        self.analyses: dict[str, dict] = {}
        self.profiles: dict[str, dict] = {}
        self.calls = 0
        self.notes: dict[str, str] = {}
        self.challenges: dict[str, dict] = {}
        self.strategy_counts: Counter = Counter()
        self.sources: dict[str, set[str]] = {}
        self.parents: dict[str, list[str]] = {}
        self.evidence_refs: dict[str, list] = {}
        self.rejections: dict[str, Counter] = {job: Counter() for job in self.solver.jobs}
        self.blocked: dict[str, str] = {}
        self.unfunded: dict[str, None] = {}
        self.probes: dict[str, list] = {}
        self.claims: dict[str, set[str]] = {}
        self.bundles: list[dict] = []
        self.batches: dict[str, dict] = {}
        self.strategy_credit: Counter = Counter(config.get("strategy_credit", {}))
        self.funded: Counter = Counter()
        self.covered: set[str] = set()
        self.seed_options: dict[str, str | None] = {}
        self.scarcity: dict[str, dict] = {}
        self.seed_free = dict(self.transitions.free)
        self.round = 0
        self.shadow: dict = {}
        self.release_cases: list[dict] = []
        self.finish_requested = False
        self.repaired = False
        self.release_feedback = self._reconcile_releases(config.get("release_history", ()))
        self.uncertainty: dict[str, dict] = {}
        self.telemetry_window = recording(config.get("telemetry_window"))
        self.admission_mode = getattr(validator, "partial_online_admission_mode", "advisory")
        self.exploration_loss = float(config.get("exploration_loss", 0.0))
        self.knowledge = EvidenceIndex(self.inputs.evidence_store.rows)
        self.strategy_outcomes = self.knowledge.strategy_outcomes()
        self.observability = self.knowledge.observable
        self.contrasts: list[list[str]] = []
        self.revision = self.inputs.revision(self.policy())
        self.seal: str | None = None
        self.trace.add(
            "search_opened",
            tick=snapshot.tick,
            policy=self.policy(),
            revision=self.revision,
            baseline=asdict(self.solver.baseline),
        )
        if config.get("record_inputs"):
            self.trace.add(
                "frozen_inputs",
                data=recording(
                    {
                        "snapshot": snapshot,
                        "settings": self.inputs.slow_state,
                        "pricing_map": self.inputs.pricing_map,
                        "graph": self.inputs.graph_tables(),
                        "evidence": self.inputs.evidence_store.rows,
                        "residuals": self.inputs.dro.residual_snapshot(),
                    }
                ),
            )

    def policy(self):
        s = self.inputs.slow_state
        return {
            "tick": s.tick,
            "score": "sigma_routed_v2",
            "beta_t": s.beta_t,
            "lambda_swit": s.lambda_swit,
            "B_t": s.B_t,
            "epsilon_dro": s.epsilon_dro,
            "z_star_t": s.z_star_t,
            "w_t": s.w_t,
            "mode_weights": self.inputs.slow_loop.w_by_mode,
            "typical_ranges": self.inputs.slow_loop.typical_ranges,
            "exposure_limits": asdict(self.transitions.limits),
            "evidence_cutoff": self.inputs.evidence_store.cutoff,
            "perfdb": {"source": "EvidenceRow", "table": "master_table"},
            "predictor": self.predictor,
            "priorities": self.inputs.priorities,
            "gamma": GAMMA_SLO,
            "horizon": self.inputs.horizon,
            "telemetry_window": self.telemetry_window,
            "partial_online_admission": self.admission_mode,
            "score_version": "sigma-routed-v2",
            "scenario_set": ["mean", "peak", "minimum", "multiturn", "dro"],
            "engine_support": sorted(self.engine_support),
            "direct": self.direct,
            "forecast_limit": self.pool.limit,
            "challenge_reserve": self.pool.reserve,
            "fleet_weights": WEIGHTS,
            "exploration_loss": self.exploration_loss,
        }

    def _engine_context(self, jid):
        job = self.snapshot.job_intents[jid].job
        catalog = self.snapshot.model_catalogs.get(job["model_id"], {})
        engines = catalog.get("engine_defaults") or {}
        engine = "vllm" if "vllm" in engines else next(iter(engines), None)
        version = engines.get(engine, {}).get("engine_version")
        if not version and engine == "vllm" and job["kind"] == "online":
            version = "0.33.0"
        return {
            **job,
            "workload_type": job["kind"],
            "engine_name": engine,
            "engine_version": version,
            "weight_dtype": catalog.get("weight_dtype"),
        }

    def measured_profiles(self, jid, *, draft=None, scope=None, limit=32):
        """One PerfDB: the EvidenceRows pinned after S3. Report each routed leg separately."""
        job = self.snapshot.job_intents[jid].job
        version = {
            "version": self.revision["evidence"],
            "cutoff": self.inputs.evidence_store.cutoff,
        }
        if draft is not None:
            return {
                **version,
                "source": "EvidenceRow",
                "table": "master_table",
                "ranks": [
                    self.knowledge.performance(job, x, scope=scope, exact=True, limit=limit)
                    for x in self.drafts[draft].features
                ],
            }
        if scope is not None:
            return {
                **version,
                **self.knowledge.performance(
                    job, self._engine_context(jid), scope=scope, limit=limit
                ),
            }
        if jid not in self.profiles:
            self.profiles[jid] = self.knowledge.performance(
                job, self._engine_context(jid), limit=64
            )
        result = self.profiles[jid]
        return {
            **version,
            **result,
            "rows": result["rows"][:limit],
            "failure_keys": result["failure_keys"][:limit],
        }

    def propose(self, jid, specs, source):
        draft = resolve_draft(self.transitions, jid, specs, source)
        return self._archive(draft)

    def _archive(self, draft):
        key = (draft.job_id, draft.identity)
        if key in self.keys:
            ref = self.keys[key]
            self.sources[ref].add(draft.source)
            return ref, False
        ref = f"{self.snapshot.tick}:d{len(self.drafts)}"
        self.drafts[ref] = draft
        self.keys[key] = ref
        self.strategy_counts[draft.source] += 1
        self.sources[ref] = {draft.source}
        self.unfunded[ref] = None
        pods = self.resource_map.pod_demands(
            draft.placements, retained=current_ranks(self.snapshot.get_job_detail(draft.job_id))
        )
        self.draft_pods[ref] = pods
        try:
            self.resource_map.pack_pods(pods, self.transitions.free)
        except (ValueError, KeyError) as exc:
            self.blocked[ref] = str(exc)
        self.trace.add(
            "draft",
            ref=ref,
            job=draft.job_id,
            source=draft.source,
            placements=[p.to_dict() for p in draft.placements],
            blocked=self.blocked.get(ref),
            engine_edits=draft.engine_edits,
        )
        return ref, True

    def stage_contrast(self, hypothesis):
        refs = list(hypothesis["contrast"])
        baseline = self.drafts[refs[0]]
        axes = hypothesis["scope"]["x"]
        # Prefer an existing negative control: the intervention is held fixed
        # while a different input moves, using the same workload.
        control = next(
            (
                r
                for r, d in self.drafts.items()
                if r not in refs
                and d.job_id == baseline.job_id
                and len(d.features) == len(baseline.features)
                and all(
                    a.get(k) == b.get(k)
                    for a, b in zip(d.features, baseline.features, strict=True)
                    for k in axes
                )
                and d.features != baseline.features
            ),
            None,
        )
        if control is None and len(baseline.placements) == 1:
            for axis in ("max_chains", "tp", "pp"):
                if {"max_chains": "dp", "tp": "tp", "pp": "pp"}[axis] in axes:
                    continue
                raw = geometry(baseline.placements[0])
                raw[axis] *= 2
                if axis == "max_chains" and baseline.scenario == "mean":
                    raw["min_chains"] = raw["max_chains"]
                try:
                    control, _ = self.propose(baseline.job_id, [raw], "mechanism")
                    break
                except (KeyError, ValueError, TypeError):
                    continue
        if control:
            refs.append(control)
        hypothesis["negative_control"] = control
        self.contrasts.append(refs)
        for ref in refs:
            self.claims.setdefault(ref, set()).add(hypothesis["ref"])
            self.sources[ref].add("mechanism")
        self.trace.add("contrast_queued", hypothesis=deepcopy(hypothesis))

    def admit_hypotheses(self):
        """One post-S5 owner; neither the live catalog nor its priors are edited during search."""
        for ref, record in self.hypotheses.items():
            claim = qualify(
                record, self.drafts, self.knowledge, self.inputs.candidate_graph, self.live_registry
            )
            if not claim:
                self.trace.add("hypothesis_research_only", ref=ref)
                continue
            valid, issues = self.validator.val_mechanism_proposal(claim)
            if valid and not self.live_registry.is_duplicate_mechanism(claim)[0]:
                admit = getattr(
                    self.live_registry, "admit_hypothesis", self.live_registry.add_mechanism
                )
                mid = admit(claim)
                self.trace.add(
                    "hypothesis_admitted" if mid else "hypothesis_conflict",
                    ref=ref,
                    mechanism_id=mid,
                )
            else:
                self.trace.add("hypothesis_rejected", ref=ref, issues=issues)

    def _parallel_axes(self, jid):
        """Search all permitted partitions, including non-power-of-two sharding."""
        model = self.snapshot.model_catalogs.get(self.snapshot.job_intents[jid].job["model_id"], {})
        targets = self.transitions.resources.values()
        width = max((t["accelerators_per_node"] for t in targets), default=0)
        heads = [model.get("num_attn_heads"), model.get("num_kv_heads")]
        tensor = [tp for tp in range(1, width + 1) if all(not n or n % tp == 0 for n in heads)]
        layers = model.get("num_hidden_layers")
        largest = max((t["total"] for t in targets), default=0)
        pipeline = [
            pp for pp in range(1, min(largest, layers or 8) + 1) if not layers or layers % pp == 0
        ]
        return tensor, pipeline

    def _variants(self, jid, strategy, domains, parents):
        view = self.snapshot.get_job_detail(jid)
        job = view.job
        resources = self.transitions.resources
        targets = domains.get(
            "targets",
            [
                json.loads(k)
                for k in sorted(
                    resources,
                    key=lambda k: (
                        -max(self.transitions.free[k], default=0),
                        -sum(self.transitions.free[k]),
                        k,
                    ),
                )
            ],
        )
        current = current_ranks(view)
        specs: list[dict]
        if strategy == "agent" and parents:
            axes = ["target" if key == "targets" else key for key in domains]
            for ref in parents:
                parent = self.drafts[ref]
                if parent.job_id != jid:
                    continue
                for index in range(len(parent.placements)):
                    for combination in product(*domains.values()):
                        edit = dict(zip(axes, combination, strict=True))
                        if job["kind"] == "batch" and "max_chains" in edit:
                            edit.setdefault("min_chains", edit["max_chains"])
                        specs = []
                        for i, p in enumerate(parent.placements):
                            if p.rank_id in view.ranks and (
                                i != index or edit.keys() <= {"min_chains", "max_chains"}
                            ):
                                specs.append(
                                    {
                                        "retain": p.rank_id,
                                        "min_chains": p.min_chains,
                                        "max_chains": p.max_chains,
                                        "share": p.rank_traffic_share,
                                    }
                                )
                            else:
                                specs.append(geometry(p, parent.engine_edits))
                        specs[index].update(edit)
                        yield specs
            return
        options = [self.solver.options[r] for r in self.solver.menu[jid] if r in self.drafts]
        options.sort(key=lambda o: -o.gain)
        refs = [ref for ref in parents if self.drafts[ref].job_id == jid] or [
            o.ref for o in options[:6]
        ]
        if strategy == "evidence":
            if self.seeds.get(jid, {}).get("model") == job["model_id"]:
                yield self.seeds[jid]["specs"]
            for row in self.measured_profiles(jid)["rows"]:
                if (row["y"].get(TPS) or 0) <= 0:
                    continue
                for target in targets:
                    if (
                        canonicalize_gpu(resources[target_key(target)]["accelerator_model"])
                        == row["gpu"]
                    ):
                        yield [
                            {
                                "target": target,
                                "tp": row["features"]["tp"],
                                "pp": row["features"]["pp"],
                                "max_chains": row["features"]["dp"],
                            }
                        ]
            return
        if strategy == "local":
            for i, rank in enumerate(current):
                p = rank.placement
                for n in (p.max_chains + 1, p.max_chains - 1):
                    if n < p.min_chains and job["kind"] != "batch":
                        continue
                    if n < 1:
                        continue
                    specs = [{"retain": r.placement.rank_id} for r in current]
                    specs[i]["max_chains"] = n
                    if job["kind"] == "batch":
                        specs[i]["min_chains"] = n
                    yield specs
            for ref in refs:
                draft = self.drafts[ref]
                if len(draft.placements) == 2:
                    first, second = draft.placements
                    for offset in (-0.1, 0.1):
                        share = (first.rank_traffic_share or 0.0) + offset
                        if 0.01 < share < 0.99:
                            yield [
                                {**geometry(first, draft.engine_edits), "share": share},
                                {**geometry(second, draft.engine_edits), "share": 1 - share},
                            ]
                for i, p in enumerate(draft.placements):
                    counts = [p.max_chains + 1, max(1, p.max_chains - 1), 2 * p.max_chains]
                    if ref in self.solver.options:
                        service = self.solver.options[ref].terms["service"]
                        capacity = self.probes[ref][i].y[TPS]
                        needed = math.ceil(
                            p.max_chains
                            * service["sizing_tps"]
                            * (p.rank_traffic_share or 0)
                            / capacity
                        )
                        counts = [max(1, needed), max(1, needed - 1), *counts]
                        if job["kind"] == "online" and p.max_chains > 1:
                            peak = service["offered_tps"] * (job.get("peak_to_mean_ratio") or 1)
                            initially = math.ceil(
                                peak * (p.rank_traffic_share or 0) * p.max_chains / capacity
                            )
                            initially = min(p.max_chains, max(1, initially))
                            if initially != p.min_chains:
                                specs = [geometry(r, draft.engine_edits) for r in draft.placements]
                                specs[i]["min_chains"] = initially
                                yield specs
                    for n in dict.fromkeys(counts):
                        specs = [geometry(r, draft.engine_edits) for r in draft.placements]
                        specs[i]["max_chains"] = n
                        if job["kind"] == "batch":
                            specs[i]["min_chains"] = n
                        yield specs
                    if (
                        p.engine_name == "vllm"
                        and p.max_num_batched_tokens
                        and p.max_num_seq
                        and (self.direct or "max_num_batched_tokens" in self.engine_support)
                    ):
                        for factor in (0.5, 2):
                            specs = [geometry(r, draft.engine_edits) for r in draft.placements]
                            specs[i]["max_num_batched_tokens"] = max(
                                1, int(factor * p.max_num_batched_tokens)
                            )
                            if "max_num_seq" in self.engine_support:
                                specs[i]["max_num_seq"] = max(1, int(factor * p.max_num_seq))
                            yield specs
            return
        if strategy == "evolution":
            # Re-evaluate both legs at assigned load, even if both parents were cached.
            for i, left in enumerate(refs):
                for right in refs[i + 1 :]:
                    a, b = self.drafts[left].placements[0], self.drafts[right].placements[0]
                    if a.target == b.target:
                        continue
                    shares = [0.5]
                    if left in self.solver.options and right in self.solver.options:
                        rates = [
                            (self.solver.options[r].action.predicted_y or {})[TPS]
                            for r in (left, right)
                        ]
                        shares.insert(0, rates[0] / sum(rates))
                    for share in shares:
                        yield [
                            {**geometry(a, self.drafts[left].engine_edits), "share": share},
                            {**geometry(b, self.drafts[right].engine_edits), "share": 1 - share},
                        ]
            return
        if strategy == "resource":
            targets = sorted(
                targets,
                key=lambda t: (
                    self.scarcity.get(target_key(t), {}).get("lost_value", 0),
                    -sum(self.transitions.free[target_key(t)]),
                ),
            )
            tensor, _ = self._parallel_axes(jid)
            for target in targets:
                free = self.transitions.free[target_key(target)]
                for tp in tensor:
                    count = sum(width // tp for width in free)
                    if count:
                        yield [{"target": target, "tp": tp, "max_chains": min(2, count)}]
            return
        if strategy in {"mechanism", "uncertainty"}:
            context = {
                **self.snapshot.model_catalogs.get(job["model_id"], {}),
                **job,
                "workload_type": job["kind"],
            }
            matches = self.inputs.mechanisms(context, concrete=False)
            if strategy == "uncertainty":
                for option in options[:3]:
                    for rank in option.action.ladder or []:
                        lineage = rank.planning.prediction_lineage or {}
                        band = lineage.get("decision_dro_band", {}).get(TPS, {})
                        if (
                            band.get("lower", math.inf)
                            <= option.action.target_tps
                            <= band.get("upper", -math.inf)
                        ):
                            p = rank.placement
                            yield [
                                {
                                    **geometry(p),
                                    "share": 1.0,
                                    "max_chains": p.max_chains + 1,
                                    "min_chains": p.max_chains + 1
                                    if job["kind"] == "batch"
                                    else p.min_chains,
                                }
                            ]
                matches.sort(key=lambda m: sum(m["beta"]))
            else:
                matches.sort(key=lambda m: -m["c"])
            for match in matches[:4]:
                for field in match["scope"].get("x", []):
                    axis = {"tp": "tp", "pp": "pp", "dp": "max_chains"}.get(field)
                    if axis:
                        for target in targets:
                            for value in (1, 2, 4):
                                yield [{"target": target, axis: value}]
            return
        # Rotate targets within a shape, rather than spending the whole budget on target zero.
        default_tp, default_pp = self._parallel_axes(jid)
        knobs = sorted(ENGINE_FIELDS.intersection(domains))
        keep = []
        if view.replacement_reason_by_rank:
            keep = [
                {"retain": r.placement.rank_id, "share": r.placement.rank_traffic_share}
                for r in current
                if r.placement.rank_id not in view.replacement_reason_by_rank
            ]
        for count, pp, tp, engine, minimum, target, *values in product(
            domains.get("max_chains", [1, 2, 4, 8]),
            domains.get("pp", default_pp),
            domains.get("tp", default_tp),
            domains.get("engine", [None]),
            domains.get("min_chains", [None]),
            targets,
            *(domains[k] for k in knobs),
        ):
            spec = {"target": target, "tp": tp, "pp": pp, "max_chains": count, "engine": engine}
            spec.update(zip(knobs, values, strict=True))
            if minimum is not None:
                spec["min_chains"] = minimum
            if keep:
                spec["share"] = 1.0 - math.fsum(r["share"] for r in keep)
            yield [*keep, spec]

    def generate(self, jobs, strategies, limit, *, domains=None, parents=(), bundles=()):
        domains = domains or {}
        if set(domains) - {
            "targets",
            "tp",
            "pp",
            "min_chains",
            "max_chains",
            "engine",
            *ENGINE_FIELDS,
        }:
            raise ValueError("unknown domain")
        if not all(isinstance(v, list) and 1 <= len(v) <= 256 for v in domains.values()):
            raise ValueError("each domain must be a list of 1..256 values")
        if set(strategies) - set(STRATEGIES):
            raise ValueError(f"valid strategies: {STRATEGIES}")
        refs = []
        linked = []
        duplicates = 0
        rejects: Counter = Counter()
        resolved: list[Draft] = []
        for bundle in bundles:
            if not bundle or not set(bundle) <= set(jobs) or len(bundle) + len(resolved) > limit:
                raise ValueError("a complete bundle must fit the job scope and variant limit")
            for jid, specs in bundle.items():
                resolved.append(resolve_draft(self.transitions, jid, specs, "agent"))
        prepared = iter(resolved)
        for bundle in bundles:
            paired = {}
            for jid in bundle:
                ref, new = self._archive(next(prepared))
                paired[jid] = ref
                duplicates += int(not new)
                refs.append(ref)
            linked.append(paired)
            if len(paired) > 1:
                self.bundles.append(paired)
        streams = deque(
            (jid, strategy, self._variants(jid, strategy, domains, parents))
            for jid in jobs
            for strategy in strategies
        )
        attempts = 0
        while streams and len(refs) < limit and attempts < 32 * limit:
            if time.monotonic() >= self.search_deadline:
                break
            attempts += 1
            jid, strategy, stream = streams.popleft()
            try:
                ref, new = self.propose(jid, next(stream), strategy)
                if parents:
                    self.parents[ref] = [p for p in parents if p != ref]
                if new or (strategy == "agent" and ref not in refs):
                    refs.append(ref)
                duplicates += int(not new)
            except StopIteration:
                continue
            except (KeyError, TypeError, ValueError) as exc:
                rejects[str(exc)[:180]] += 1
                self.rejections[jid][str(exc)[:180]] += 1
            streams.append((jid, strategy, stream))
        return {
            "refs": refs,
            "bundles": linked,
            "duplicates": duplicates,
            "rejects": dict(rejects.most_common(8)),
        }

    def score_probe(self, ref, scheduled):
        """Order probes by unmet demand, substitutions, scarcity and marginal misses."""
        draft = self.drafts[ref]
        if ref in self.blocked:
            return -math.inf
        unseen = self.probe_keys(draft).difference(scheduled, self.pool.pending)
        incumbent = self.solver.incumbent or self.solver.baseline
        jid = draft.job_id
        current = self.solver.options[incumbent.choices[jid]].action
        residual = 1.0 - (current.served_fraction or 0.0)
        if current.type == ActionType.KEEP:
            health = self.snapshot.job_intents[jid].job.get("health") or {}
            residual = 1.0 if health.get("rehabilitation_eligible") else 0.0
        pods = self.draft_pods[ref]
        pressure = 0.0
        for key, widths in pods.items():
            free = self.transitions.free[key]
            pressure += sum(widths) / max(1, sum(free))
            pressure += 1 / max(1, sum(n // max(widths) for n in free))
        represented = {
            p.target
            for r in self.solver.menu[jid]
            if r in self.drafts
            for p in self.drafts[r].placements
        }
        substitute = any(p.target not in represented for p in draft.placements)
        exploration = (1 + int(substitute)) / len(self.solver.menu[jid])
        freed_value = 0.0
        if current.type in {ActionType.SWAP, ActionType.PLACE}:
            old = self.solver.options[incumbent.choices[jid]]
            if sum(map(sum, old.change.pods.values())) > sum(map(sum, pods.values())):
                exploration += 1
            for key, widths in old.change.pods.items():
                if sum(widths) > sum(pods.get(key, ())):
                    freed_value += self.scarcity.get(key, {}).get("lost_value", 0)
        cost = len(unseen) + (len(draft.placements) if draft.automatic_shares else 0)
        if cost == 0:
            return math.inf
        return (self.inputs.penalty(jid) * (residual + exploration) + freed_value) / (
            (1 + pressure) * cost
        )

    def probe_keys(self, draft):
        if not draft.automatic_shares:
            return draft.request_keys
        return draft.with_shares(self.snapshot, [1.0] * len(draft.placements)).request_keys

    def _resolve_shares(self, drafts, deadline):
        """Probe each leg in isolation. Never promote a capacity probe as a routed prediction."""
        probes = {}
        errors = {}
        remaining = self.pool.status()["search_remaining"]
        reserved: set[str] = set()
        for ref, draft in drafts.items():
            if not draft.automatic_shares:
                continue
            probe = draft.with_shares(self.snapshot, [1.0] * len(draft.placements))
            extra = probe.request_keys.difference(self.pool.pending, reserved)
            cost = len(extra) + len(draft.placements)
            if remaining < cost:
                errors[ref] = "prediction budget: final assigned-load evaluation not funded"
                continue
            reserved.update(extra)
            remaining -= cost
            probes[ref] = probe
        if not probes:
            return errors
        for ref, rates in self.pool.batch(probes, deadline).items():
            if isinstance(rates, str):
                errors[ref] = rates
                continue
            capacities = [float(f.y[TPS]) for f in rates]
            total = math.fsum(capacities)
            shares = [cap / total for cap in capacities]
            resolved = drafts[ref].with_shares(self.snapshot, shares)
            self.drafts[ref] = drafts[ref] = resolved
            self.keys.setdefault((resolved.job_id, resolved.identity), ref)
            self.trace.add("shares_resolved", ref=ref, capacities=capacities, shares=shares)
        return errors

    def evaluate(self, refs, *, predict_only=False):
        batch, errors = self._assigned_batch(refs)
        results = {**errors, **self.pool.batch(batch, self.search_deadline)}
        return self._record_results(batch, results, predict_only)

    def _assigned_batch(self, refs):
        # Finish the mixed ladders whose final forecasts were reserved before
        # admitting unrelated requests in the same call.
        drafts = {
            r: self.drafts[r]
            for r in sorted(refs, key=lambda r: not self.drafts[r].automatic_shares)
        }
        errors = self._resolve_shares(drafts, self.search_deadline)
        return {r: d for r, d in drafts.items() if r not in errors}, errors

    def request_batch(
        self, refs, predict_only, scenarios=None, fidelity="assigned", background=False
    ):
        """Alternative scenarios are diagnostics. Only assigned, policy-defined points enter the menu."""
        if fidelity not in {"assigned", "capacity"}:
            raise ValueError("fidelity must be assigned or capacity")
        if fidelity == "capacity" or scenarios:
            if not predict_only and fidelity != "assigned":
                raise ValueError("preliminary capacity probes cannot be scored")
            if not isinstance(scenarios or ["policy"], list) or set(scenarios or ()) - {
                "mean",
                "peak",
                "minimum",
            }:
                raise ValueError("search scenarios are mean, peak and minimum")
            result = {}
            if not predict_only:
                result["policy"] = self.evaluate(refs)
            for name in dict.fromkeys(scenarios or ["policy"]):
                drafts = {r: self.drafts[r] for r in refs}
                if fidelity == "capacity":
                    drafts = {
                        r: d.with_shares(self.snapshot, [1.0] * len(d.placements))
                        for r, d in drafts.items()
                    }
                elif any(d.automatic_shares for d in drafts.values()):
                    issues = self._resolve_shares(drafts, self.search_deadline)
                    if issues:
                        raise ValueError(f"unresolved shares: {issues}")
                if name == "minimum":
                    drafts = {r: d.at_minimum() for r, d in drafts.items()}
                replies = self.pool.batch(
                    drafts,
                    self.search_deadline,
                    scenario=name if name in {"mean", "peak"} else None,
                )
                result[name] = {
                    r: {"error": f}
                    if isinstance(f, str)
                    else {"rank_y": [v.y for v in f], "rank_v": [v.v for v in f]}
                    for r, f in replies.items()
                }
            return {"fidelity": fidelity, "scenarios": result}
        if not background and len(refs) <= 32:
            return self.evaluate(refs, predict_only=predict_only)
        drafts, errors = self._assigned_batch(refs)
        pending, rejected = self.pool.submit(drafts, self.search_deadline)
        handle = f"{self.snapshot.tick}:batch{len(self.batches)}"
        self.batches[handle] = {
            "pending": pending,
            "refs": list(dict.fromkeys(refs)),
            "predict_only": predict_only,
            "results": {r: {"error": error} for r, error in {**errors, **rejected}.items()},
        }
        return {"ref": handle, "requested": len(drafts) + len(errors), "queued": len(pending)}

    def collect(self, *, drain=False):
        """Publish successful portions before slower siblings finish."""
        if self.pool.closed:
            return
        while True:
            unfinished: set = set()
            for batch in self.batches.values():
                pending = batch["pending"]
                ready = {}
                for ref, tasks in list(pending.items()):
                    if all(f.done() for f in tasks) or time.monotonic() >= self.search_deadline:
                        ready[ref] = self.pool.resolve(pending.pop(ref))
                    else:
                        unfinished.update(f for f in tasks if not f.done())
                if ready:
                    batch["results"].update(
                        self._record_results(self.drafts, ready, batch["predict_only"])
                    )
            if not drain or not unfinished or time.monotonic() >= self.search_deadline:
                break
            wait(
                unfinished,
                timeout=max(0, self.search_deadline - time.monotonic()),
                return_when=FIRST_COMPLETED,
            )

    def inspect_batch(self, handle, scope):
        self.collect()
        batch = self.batches[handle]
        if any(self.drafts[r].job_id not in scope for r in batch["refs"]):
            raise ValueError("batch outside this investigation")
        return {"ref": handle, "remaining": len(batch["pending"]), "results": batch["results"]}

    def completed_batches(self, scope):
        return [
            r
            for r, b in self.batches.items()
            if not b["pending"] and all(self.drafts[j].job_id in scope for j in b["refs"])
        ]

    def residual_demand(self):
        best = self.solver.incumbent or self.solver.baseline
        report = {}
        for jid, ref in best.choices.items():
            option = self.solver.options[ref]
            job = self.snapshot.job_intents[jid].job
            service = option.terms.get("service")
            if service:
                deficit = service["unmet_work_tps"]
                reserve = service["reserve_shortfall_tps"]
                reason = "shortfall" if deficit else "reserve" if reserve else "covered"
                if not option.action.base_latency_within_target:
                    reason = "latency"
                if option.action.queue_state == "unstable":
                    reason = "unstable"
            elif option.action.type == ActionType.KEEP:
                observed = (job.get("health") or {}).get("observed", {})
                rate = observed.get(TPS)
                if job["kind"] == "online" and not observed.get("depth_req_q"):
                    rate = None
                try:
                    req = demand(job)
                    deficit = max(0, req.offered - rate) if rate is not None else None
                    reserve = max(0, req.sizing - rate - deficit) if rate is not None else None
                except ValueError:
                    deficit = reserve = None
                reason = (job.get("health") or {}).get("status", "unknown")
            else:
                try:
                    deficit = demand(job).offered
                except ValueError:
                    deficit = None
                reserve = None
                reason = self._defer_reason(jid)
            report[jid] = {
                "unmet_work_tps": deficit,
                "reserve_shortfall_tps": reserve,
                "reason": reason,
            }
        return dict(
            sorted(
                report.items(),
                key=lambda item: (
                    -(item[1]["unmet_work_tps"] or 0) * self.inputs.penalty(item[0]),
                    item[0],
                ),
            )
        )

    def neighborhood(self):
        """Reopen a deficit, holders of its constrained widths and their alternatives."""
        demands = self.residual_demand()
        seeds = [
            j
            for j, r in demands.items()
            if r["unmet_work_tps"]
            or r["reserve_shortfall_tps"]
            or r["reason"] in {"critical", "degraded", "latency", "unstable"}
        ][:8]
        if not seeds:
            return []
        targets = {
            p.target for d in self.drafts.values() if d.job_id in seeds for p in d.placements
        }
        best = self.solver.incumbent or self.solver.baseline
        neighbors = []
        for jid, ref in best.choices.items():
            if jid in seeds:
                continue
            current = self.solver.options[ref].action.ladder or current_ranks(
                self.snapshot.job_intents[jid]
            )
            if any(r.placement.target in targets for r in current):
                neighbors.append(jid)
        return seeds + neighbors[:32]

    def measure_scarcity(self):
        """Price a tight slot by re-solving the competing menu with the slot withheld."""
        leader = self.solver.incumbent
        if not leader or time.monotonic() >= self.search_deadline:
            return
        totals: Counter = Counter()
        for ref in leader.choices.values():
            for key, widths in self.solver.options[ref].change.pods.items():
                totals[key] += sum(widths)
        tight = [k for k, n in totals.items() if n and n == sum(self.transitions.free[k])]
        if not tight:
            return
        key = sorted(tight)[self.round % len(tight)]
        result = self.optimize(reserves={key: 1}, finalists=1, seconds=0.25)
        if result["plans"]:
            rival = self.solver.plans[result["plans"][0]]
            self.scarcity[key] = {
                "lost_value": max(0, leader.score - rival.score),
                "leader": leader.ref,
                "alternative": rival.ref,
                "changed": [j for j, r in rival.choices.items() if r != leader.choices[j]],
                "basis": "restricted_menu",
            }
            self.trace.add("slot_counterfactual", target=key, **self.scarcity[key])

    def fund_contrasts(self):
        """Fund an intervention together with its baseline before unrelated refinements."""
        for bundle in [*self.contrasts, *(list(b.values()) for b in self.bundles)]:
            refs = [ref for ref in bundle if ref in self.unfunded]
            if not refs or time.monotonic() >= self.search_deadline:
                continue
            keys = set().union(*(self.probe_keys(self.drafts[r]) for r in refs))
            extra = sum(
                len(self.drafts[r].placements) for r in refs if self.drafts[r].automatic_shares
            )
            if (
                len(keys.difference(self.pool.pending)) + extra
                <= self.pool.status()["search_remaining"]
            ):
                self.evaluate(refs)

    def recombine(self):
        """Cross linked choices from multiple verified parents; repair conflicting groups."""
        elites = select_finalists(self.solver)
        if not elites or time.monotonic() >= self.search_deadline:
            return
        proposals = [b for b in self.bundles if all(r in self.solver.options for r in b.values())]
        for rival in elites[1:]:
            groups: dict[str, dict] = {}
            for j, ref in rival.choices.items():
                if ref == elites[0].choices[j]:
                    continue
                keys = self.solver.options[ref].change.pods
                group = min(keys, default="retained")
                groups.setdefault(group, {})[j] = ref
            proposals.extend(groups.values())
        if not proposals:
            return
        checked, _ = self.solver.score_batch(proposals, elites[0].ref, self.search_deadline, top=8)
        self.trace.add(
            "crossover", parents=[p.ref for p in elites], children=[p.ref for p in checked]
        )
        for child in checked:
            if child.violations:
                changed = {j for j, r in child.choices.items() if r != elites[0].choices[j]}
                focus = changed.union(self.neighborhood())
                fixed = {j: r for j, r in elites[0].choices.items() if j not in focus}
                self.optimize(force=fixed, seconds=0.25)
                break

    def repair(self, violations):
        self.repaired = True
        failed = self.solver.incumbent
        if not failed:
            return
        self.solver.reject(failed.ref)
        affected = {j for j in self.solver.jobs if any(j in v.split() for v in violations)}
        if not affected:
            affected = {j for j, r in failed.choices.items() if r != self.solver.base[j]}
        fixed = {j: r for j, r in failed.choices.items() if j not in affected}
        self.trace.add(
            "repair",
            failed=failed.ref,
            affected=sorted(affected),
            violations=violations,
            budget=self.pool.status(),
        )
        deadline = min(self.deadline, time.monotonic() + 2)
        if time.monotonic() >= deadline:
            self.shadow = {"mode": "shadow", "status": "deadline", "winner": None, "plans": {}}
            return
        self.solver.solve(deadline, force=fixed)
        if time.monotonic() < deadline:
            self.solver.solve(deadline)
        self._rank_finalists(select_finalists(self.solver))

    def _reconcile_releases(self, previous):
        checks = []
        for case in previous:
            if case["tick"] != self.snapshot.tick - 1:
                continue
            for leg in case["donors"]:
                view = self.snapshot.job_intents.get(leg["job"])
                rank = view.ranks.get(leg["rank"]) if view else None
                state = rank.resource_state if rank else None
                observed = bool(state is not None and state.max_chains <= leg["after"])
                checks.append(
                    {
                        **leg,
                        "observed": observed,
                        "free_now": sum(self.transitions.free.get(leg["target"], ())),
                    }
                )
        return checks

    def evaluate_releases(self):
        """Price a contingent second tick without selling the same slot to two jobs."""
        best = self.solver.incumbent
        if not best or time.monotonic() >= self.search_deadline:
            return
        waiting = [
            j
            for j, r in best.choices.items()
            if self.solver.options[r].action.type == ActionType.DEFER
            or self.solver.options[r].action.service_class in {"partial", "idle_capacity_fallback"}
        ]
        if not waiting or not self.snapshot.active_jobs():
            return
        receivers = sorted(
            (r for r in self.blocked if self.drafts[r].job_id in waiting),
            key=lambda r: (
                -self.inputs.penalty(self.drafts[r].job_id),
                sum(p.total_gpus() for p in self.drafts[r].placements),
            ),
        )
        if not receivers:
            return
        targets = {p.target for r in receivers for p in self.drafts[r].placements}
        donors = {}
        for view in self.snapshot.active_jobs():
            jid = view.job["job_id"]
            health = view.job.get("health") or {}
            if (
                health.get("status") != "healthy"
                or view.job.get("deployment_status") == "deployment_pending"
            ):
                continue
            ranks = current_ranks(view)
            for i, rank in enumerate(ranks):
                p = rank.placement
                if (
                    p.target not in targets
                    or p.max_chains <= p.min_chains
                    or rank.resource_state is None
                ):
                    continue
                if (
                    len(rank.resource_state.chains) >= p.max_chains
                    or (view.job.get("peak_to_mean_ratio") or 1) >= 3
                ):
                    continue
                specs: list[dict] = [{"retain": r.placement.rank_id} for r in ranks]
                specs[i]["max_chains"] = p.max_chains - 1
                try:
                    ref, _ = self.propose(jid, specs, "resource")
                except (ValueError, KeyError, TypeError):
                    continue
                donors[ref] = {
                    "job": jid,
                    "rank": p.rank_id,
                    "before": p.max_chains,
                    "after": p.max_chains - 1,
                    "target": target_key(p),
                }
        ledger = self.pool.status()["search_remaining"]
        for r in receivers[:16]:
            if not ledger or time.monotonic() >= self.search_deadline:
                break
            for d, donor in donors.items():
                if donor["target"] not in {target_key(p) for p in self.drafts[r].placements}:
                    continue
                pair = [self.drafts[d], self.drafts[r]]
                probe = Plan(
                    self.snapshot.tick,
                    [
                        PlanAction(
                            draft.job_id, act, [RankPlanningView(p) for p in draft.placements]
                        )
                        for draft, act in zip(
                            pair, (ActionType.SWAP, ActionType.PLACE), strict=True
                        )
                    ],
                )
                if not self.resource_map.simulate_plan_resources(probe, self.snapshot).feasible:
                    continue
                if (
                    len(set().union(*(p.request_keys for p in pair)).difference(self.pool.pending))
                    <= ledger
                ):
                    self.evaluate([d, r])
                    ledger = self.pool.status()["search_remaining"]
                    break
        if not donors or not any(r in self.solver.options for r in receivers):
            return
        self.optimize(seconds=0.5, finalists=1)
        best = self.solver.incumbent
        if not best:
            return
        # Price only the proposed release and its receivers. Unrelated repackings
        # in the destination would otherwise be attributed to this donor.
        allowed = set(best.choices.values()).union(donors, receivers)
        forecast = self.optimize(
            destination=True,
            seconds=0.5,
            finalists=1,
            forbid=sorted(self.solver.options.keys() - allowed),
        )
        if not forecast["plans"]:
            return
        target = self.solver.destinations[forecast["plans"][0]]
        releases = {j: r for j, r in target.choices.items() if r in donors and best.choices[j] != r}
        beneficiaries = [
            j
            for j, r in target.choices.items()
            if r in receivers
            and self.solver.options[r].gain > self.solver.options[best.choices[j]].gain
        ]
        if not releases or not beneficiaries:
            return
        first = self.solver.verify({**best.choices, **releases})
        if first.violations or target.score <= best.score:
            return
        now = first.score - best.score
        later = target.score - first.score
        self.release_cases.append(
            {
                "tick": self.snapshot.tick,
                "donors": [donors[r] for r in releases.values()],
                "beneficiaries": beneficiaries,
                "first_step": first.ref,
                "destination": target.ref,
                "current_gain": now,
                "conditional_next_gain": later,
                "two_tick_bounds": [now + min(0, later), now + max(0, later)],
                "status": "contingent_on_observed_release",
            }
        )
        self.trace.add("release_comparison", cases=self.release_cases)

    def _record_results(self, drafts, results, predict_only):
        summary: dict[str, dict] = {}
        for ref, result in results.items():
            if isinstance(result, str):
                self.failures[ref] = result
                self.unfunded.pop(ref, None)
                summary[ref] = {"error": result}
                continue
            self.probes[ref] = result
            if predict_only:
                summary[ref] = {
                    "rank_y": [f.y for f in result],
                    "rank_v": [f.v for f in result],
                    "lineage": [f.lineage for f in result],
                }
                continue
            self.unfunded.pop(ref, None)
            if ref not in self.solver.options:
                try:
                    check_engine_support(
                        self.snapshot, drafts[ref], result, self.engine_support, self.direct
                    )
                    action, terms = score_option(self.inputs, drafts[ref], result)
                    self.evidence_refs.setdefault(ref, []).extend(
                        {"key": r.key, "role": "related_evidence"}
                        for r in self.knowledge.cases(
                            self.snapshot.job_intents[drafts[ref].job_id].job,
                            drafts[ref].features[0],
                        )[:4]
                    )
                    self.solver.add(ref, action, terms)
                    canonical = self.solver.options[ref].ref
                    if canonical != ref:
                        self.sources[canonical].update(self.sources[ref])
                        self.sources[ref] = self.sources[canonical]
                        self.keys[(drafts[ref].job_id, drafts[ref].identity)] = canonical
                        self.trace.add("option_alias", ref=ref, canonical=canonical)
                    self.trace.add(
                        "option_scored",
                        ref=ref,
                        terms=terms,
                        placements=[p.to_dict() for p in drafts[ref].placements],
                        forecasts=[asdict(f) for f in result],
                    )
                    self.failures.pop(ref, None)
                except (ValueError, KeyError, TypeError, ArithmeticError) as exc:
                    self.failures[ref] = str(exc)
                    summary[ref] = {"error": str(exc)}
                    continue
            option = self.solver.options[ref]
            summary[ref] = {
                "job": option.action.job_id,
                "gain": option.gain,
                "served": option.action.served_fraction,
                "queue": option.action.queue_state,
                "errors": option.change.violations,
            }
        self.trace.add("batch_evaluated", results=summary, budget=self.pool.status())
        return summary

    def _seed_layouts(self, jid, targets, required):
        """Try nearby measured layouts first. Only an assigned-load prediction can score one."""
        history = [row for row in self.measured_profiles(jid)["rows"] if TPS in row["y"]]
        objective = thresholds(self.snapshot.job_intents[jid].job)

        def priority(row):
            latency_ok = all(row["y"].get(k, math.inf) <= v for k, v in objective.items())
            sized = row["y"][TPS] >= required.sizing
            x = row["features"]
            return (
                row["identity"] == "same_job_only",
                not latency_ok,
                not sized,
                row["workload_distance"],
                x["tp"] * x["pp"] * x["dp"],
                -row["support"][TPS]["episodes"],
            )

        seen = set()
        adverse = {}
        for row in sorted(history, key=priority):
            x = row["features"]
            for key in targets:
                info = self.transitions.resources[key]
                if row["gpu"] != canonicalize_gpu(info["accelerator_model"]):
                    continue
                layout = (key, x["tp"], x["pp"], x["dp"])
                if layout in seen:
                    continue
                seen.add(layout)
                source = {"key": row["support"][TPS]["keys"][0], "role": "perfdb_seed"}
                if row["y"][TPS] < required.offered:
                    adverse[layout] = source
                else:
                    yield *layout, source
        tensor, pipeline = self._parallel_axes(jid)
        for tp, pp in sorted(
            product(tensor, pipeline), key=lambda pair: (pair[0] * pair[1], pair[1])
        ):
            for key in targets:
                if (key, tp, pp, 1) not in seen:
                    yield key, tp, pp, 1, None
        for layout, source in adverse.items():
            yield *layout, source

    def _coverage_seed(self, jid):
        """Find a cheap reachable witness, using a tentative packing only for diversification."""
        job = self.snapshot.job_intents[jid].job
        try:
            required = demand(job)
        except ValueError as exc:
            self.rejections[jid][str(exc)] += 1
            return None
        resources = self.transitions.resources
        targets = sorted(
            resources,
            key=lambda k: (
                not sum(self.seed_free[k]),
                -sum(self.seed_free[k]),
                -sum(self.transitions.free[k]),
                k,
            ),
        )
        fallback = None
        for key, tp, pp, chains, measurement in self._seed_layouts(jid, targets, required):
            if time.monotonic() >= self.search_deadline:
                return fallback
            pods = pp * chains
            if tp < 1 or pp < 1 or sum(n // tp for n in self.transitions.free[key]) < pods:
                continue
            if fallback is not None and sum(n // tp for n in self.seed_free[key]) < pods:
                continue
            try:
                ref, _ = self.propose(
                    jid,
                    [{"target": json.loads(key), "tp": tp, "pp": pp, "max_chains": chains}],
                    "evidence" if measurement else "resource",
                )
                if ref in self.failures:
                    continue
                if measurement:
                    self.evidence_refs.setdefault(ref, []).append(measurement)
                if fallback is None:
                    fallback = ref
                witness = self.resource_map.pack_pods(self.draft_pods[ref], self.seed_free)
                self.seed_free.update(witness)
                return ref
            except (KeyError, ValueError, TypeError) as exc:
                self.rejections[jid][str(exc)[:180]] += 1
        if not fallback:
            self.rejections[jid]["no reachable pod layout"] += 1
        return fallback

    def _coverage(self, jobs, allowance):
        selected = []
        keys: set[str] = set()
        for jid in jobs:
            if time.monotonic() >= self.search_deadline:
                break
            if (
                not self.snapshot.job_intents[jid].waiting
                or jid in self.covered
                or len(self.solver.menu[jid]) > 1
            ):
                continue
            if jid not in self.seed_options:
                self.seed_options[jid] = self._coverage_seed(jid)
            ref = self.seed_options[jid]
            if (
                ref
                and len(keys) >= allowance
                and self.drafts[ref].request_keys.difference(keys, self.pool.pending)
            ):
                continue
            self.covered.add(jid)
            if ref:
                selected.append(ref)
                keys.update(self.drafts[ref].request_keys.difference(self.pool.pending))
        return selected, keys

    def _allocate(self, jobs, strategies, allowance, selected, scheduled):
        scope = set(jobs)
        pending = [
            r
            for r in self.unfunded
            if self.drafts[r].job_id in scope
            and r not in self.blocked
            and r not in selected
            and self.sources[r].intersection(strategies)
        ]
        counts: Counter = Counter()
        allocation: Counter = Counter()

        def share(name):
            actual = self.strategy_outcomes.get(name, {})
            error = actual.get("median_relative_error", 0) if actual.get("episodes", 0) >= 5 else 0
            return (
                (INITIAL_ALLOCATION[name] + self.strategy_credit[name])
                * (1 - 0.5 * error)
                / (1 + self.funded[name] + allocation[name])
            )

        def lane(ref):
            return max(
                sorted(self.sources[ref].intersection(strategies)),
                key=share,
            )

        def rank(ref):
            name = lane(ref)
            weight = share(name)
            return (-counts[self.drafts[ref].job_id], weight * self.score_probe(ref, scheduled))

        outstanding = 0
        while pending and time.monotonic() < self.search_deadline:
            ref = max(pending, key=rank)
            pending.remove(ref)
            draft = self.drafts[ref]
            requests = self.probe_keys(draft).difference(self.pool.pending, scheduled)
            if (
                len(scheduled)
                + len(requests)
                + outstanding
                + (len(draft.placements) if draft.automatic_shares else 0)
                > allowance
            ):
                continue
            scheduled.update(requests)
            if draft.automatic_shares:
                outstanding += len(draft.placements)
            selected.append(ref)
            counts[draft.job_id] += 1
            allocation[lane(ref)] += 1
            if len(scheduled) >= allowance or len(selected) >= 256:
                break

    def advance(self, jobs, allowance, *, strategies=STRATEGIES, fixed=None):
        """Keep a verified fallback after each batch, including before the first model call."""
        if not jobs or allowance < 1 or time.monotonic() >= self.search_deadline:
            return
        self.round += 1
        eligible = []
        for jid in jobs:
            if blocker := self.transitions.change_blocker(jid):
                self.rejections[jid][blocker] += 1
                if self.snapshot.job_intents[jid].waiting:
                    self.covered.add(jid)
            else:
                eligible.append(jid)
        jobs = sorted(eligible, key=lambda j: len(self.solver.menu[j]))
        allowance = min(allowance, self.pool.status()["search_remaining"])
        if not allowance:
            return
        selected = []
        scheduled = set()
        if "resource" in strategies or "global" in strategies:
            selected, scheduled = self._coverage(jobs, allowance)
        generated = {}
        if len(scheduled) < allowance:
            generated = self.generate(
                jobs, [n for n in strategies if n != "agent"], min(512, 3 * allowance)
            )
            self._allocate(jobs, strategies, allowance, selected, scheduled)
        if selected:
            before = self.solver.incumbent
            misses = self.pool.status()["misses"]
            self.evaluate(selected)
            self.solver.extend_incumbent(selected, fixed)
            self.optimize(force=fixed)
            if fixed is None and self.round % 2 == 0 and self.pool.status()["search_remaining"]:
                self.measure_scarcity()
            after = self.solver.incumbent
            spent = self.pool.status()["misses"] - misses
            for ref in selected:
                self.funded[self.drafts[ref].source] += 1
            if before and after and after.score > before.score:
                contributors = {
                    n for r in after.choices.values() if r in selected for n in self.sources[r]
                }
                rate = (after.score - before.score) / max(1, spent)
                for name in contributors:
                    self.strategy_credit[name] = 0.8 * self.strategy_credit[name] + 0.2 * (
                        rate / (1 + rate)
                    ) / len(contributors)
                self.trace.add(
                    "strategy_credit",
                    streams=sorted(contributors),
                    gain=after.score - before.score,
                    misses=spent,
                    basis="verified_forecast",
                )
        self.trace.add("search_batch", generated=generated, selected=selected)

    def optimize(self, *, seconds=2.0, **restrictions):
        started = time.monotonic()
        result = self.solver.solve(min(self.search_deadline, started + seconds), **restrictions)
        self.trace.add(
            "restricted_solve",
            **result,
            restrictions=restrictions,
            elapsed_ms=round(1000 * (time.monotonic() - started), 3),
        )
        return result

    def inputs_match(self, snapshot, settings):
        return (
            settings == self.inputs.slow_state
            and fingerprint(snapshot) == self.revision["snapshot"]
            and self.inputs.revision(self.policy()) == self.revision
            and getattr(self.validator, "partial_online_admission_mode", "advisory")
            == self.admission_mode
            and predictor_identity(self.pool.surrogate) == self.predictor
        )

    def verify_option(self, ref, action):
        """Recompute from the exact final forecasts, without another surrogate call."""
        check_engine_support(
            self.snapshot, self.drafts[ref], self.probes[ref], self.engine_support, self.direct
        )
        rescored, terms = score_option(self.inputs, self.drafts[ref], self.probes[ref])
        return rescored == action and terms == self.solver.options[ref].terms

    def _defer_reason(self, jid):
        refs = [r for r, d in self.drafts.items() if d.job_id == jid]
        options = [self.solver.options[r] for r in self.solver.menu[jid] if r in self.drafts]
        if any(not o.change.violations and o.ref not in self.blocked for o in options):
            return "No higher-value feasible admission after shared capacity and policy checks"
        if options and options[0].change.violations:
            return "; ".join(options[0].change.violations)
        if any(r in self.failures for r in refs):
            return next(self.failures[r] for r in refs if r in self.failures)
        if refs and all(r in self.blocked for r in refs):
            return "blocked by current pod commitments"
        if any(r in self.unfunded and r not in self.blocked for r in refs):
            return "search budget or deadline limited"
        if self.rejections[jid]:
            return self.rejections[jid].most_common(1)[0][0]
        return "search budget or deadline limited"

    def challenge(self):
        """Freeze contenders. Compare held-out scenarios on one common, traceable basis."""
        if time.monotonic() >= self.challenge_deadline:
            self.shadow = {"mode": "shadow", "status": "deadline", "winner": None, "plans": {}}
            self.trace.add("challenge_skipped", reason="deadline")
            return
        contenders = select_finalists(self.solver)
        refs = dict.fromkeys(
            r
            for p in contenders
            for r in p.choices.values()
            if r in self.drafts and r not in self.challenges
        )
        drafts = {r: self.drafts[r] for r in refs if self.drafts[r].scenario == "peak"}
        floors = {
            r: draft.at_minimum()
            for r, draft in drafts.items()
            if any(p.min_chains < p.max_chains for p in draft.placements)
        }
        multiturn = {
            r: d for r, d in drafts.items() if d.features[0].get("multi_turn_ratio", 0) > 0
        }
        minimum, forecasts, normal = self._challenge_batch(floors, multiturn, drafts)
        for ref in refs:
            if time.monotonic() >= self.challenge_deadline:
                self.challenges[ref] = {"unverified": "deadline"}
                continue
            draft = self.drafts[ref]
            item: dict = {"perfdb": self.measured_profiles(draft.job_id, draft=ref, limit=4)}
            item["contrary_cases"] = self.knowledge.disconfirm(
                self.snapshot.job_intents[draft.job_id].job, draft, self.probes[ref]
            )
            for name, results in (("min_chains", minimum), ("stress", forecasts), ("mean", normal)):
                value = results.get(ref)
                if isinstance(value, list):
                    item[name + "_y"] = [f.y for f in value]
                    if all(f.y == g.y for f, g in zip(value, self.probes[ref], strict=True)):
                        item.setdefault("unchanged_outputs", []).append(name)
                elif value:
                    item[name + "_unverified"] = value
            if ref in drafts and ref not in multiturn:
                item["stress_status"] = "not_applicable: no multi-turn demand"
            self.challenges[ref] = item
        self._rank_finalists(contenders)

    def _challenge_batch(self, floors, multiturn, drafts):
        """Prefer complete paired tests over a single scenario for every job."""
        cases = ((floors, None), (multiturn, STRESS), (drafts, "mean"))
        grouped: dict[str, list[str]] = {}
        costs: dict[str, set[str]] = {}
        for ref, draft in drafts.items():
            grouped.setdefault(draft.job_id, []).append(ref)
            costs[ref] = {
                key
                for batch, scenario in cases
                if ref in batch
                for key, _, _ in batch[ref].requests(scenario)
            }

        def rank(jid):
            refs = grouped[jid]
            loss = any(self.solver.options[r].change.lost for r in refs)
            return (not loss, len(refs) == 1, -self.inputs.penalty(jid), jid)

        keys = set(self.pool.pending)
        ordered = sorted(grouped, key=rank)
        chosen: set[str] = set()
        for jid in ordered:
            group = grouped[jid]
            union = keys.union(*(costs[r] for r in group))
            if len(union) <= self.pool.limit:
                keys = union
                chosen.update(group)
        for jid in ordered:
            for ref in grouped[jid]:
                if len(keys | costs[ref]) <= self.pool.limit:
                    keys.update(costs[ref])
                    chosen.add(ref)
        # Admit all complete groups before spending any spare misses on diagnostics.
        results: list[dict] = [{} for _ in cases]
        for fund_complete in (True, False):
            for i, (batch, scenario) in enumerate(cases):
                subset = {r: d for r, d in batch.items() if (r in chosen) == fund_complete}
                results[i].update(
                    self.pool.batch(
                        subset, self.challenge_deadline, challenge=True, scenario=scenario
                    )
                )
        return results

    def _rank_finalists(self, contenders):
        self.shadow, rejected, winner = rank_finalists(self, contenders)
        self.uncertainty.update(rejected)
        self.solver.excluded.update(rejected)
        self.solver.incumbent = winner
        self.trace.add(
            "finalist_challenge",
            plans=[p.ref for p in contenders],
            checks=self.challenges,
            fleet_v1=self.shadow,
            rejected=rejected,
        )

    def _alternatives(self, winner):
        """Explain the best challenger, an ineligible higher score and the no-change option."""
        ordered = sorted(
            (p for p in self.solver.plans.values() if p != winner), key=lambda p: p.order
        )
        result = []
        seen = set()
        for p in ordered:
            rejected = p.ref in self.solver.excluded
            group = "rejected" if rejected or p.violations else "verified"
            if group in seen and p is not self.solver.baseline:
                continue
            seen.add(group)
            reason = self.uncertainty.get(p.ref, {}).get("reason")
            if not reason:
                if p.violations:
                    reason = p.violations[0]
                elif rejected:
                    reason = "S5 rejection"
                elif p.score == winner.score:
                    reason = "tie break on exposure, changes, footprint and stable identity"
                elif p.score < winner.score:
                    reason = "lower fleet score"
                else:
                    reason = "outside the challenged shortlist"
            result.append(
                {
                    "ref": p.ref,
                    "reason": reason,
                    "score": p.score,
                    "winner_minus_alternative": winner.score - p.score,
                    "changes": {j: r for j, r in p.choices.items() if winner.choices[j] != r},
                    "swaps": p.swaps,
                    "added_gpus": p.added_gpus,
                    "exposure": p.exposure,
                }
            )
        return result

    def decision(self):
        winner = self.solver.incumbent
        if winner is None:
            return None
        proposal = self.solver.proposal(winner.choices)
        proposal = deepcopy(proposal)
        for a in proposal.actions:
            if a.type == ActionType.DEFER:
                a.rationale = self._defer_reason(a.job_id)
        proposal.tick_rationale = (
            f"{winner.ref}: verified gain {winner.score - self.solver.base_score:.6f} over KEEP/DEFER; "
            f"{winner.swaps} swaps; {winner.added_gpus} GPUs of additional overlap."
        )
        if winner.ref in self.notes:
            proposal.tick_rationale += " Search note: " + self.notes[winner.ref]
        score = {
            "policy": "sigma_routed_v2",
            "ref": winner.ref,
            "choices": winner.choices,
            "aggregate_sigma": winner.score,
            "baseline": self.solver.base_score,
            "fleet_v1": self.shadow,
            "per_job": {j: self.solver.options[r].terms for j, r in winner.choices.items()},
            "challenge": {
                r: self.challenges[r] for r in winner.choices.values() if r in self.challenges
            },
        }
        self.trace.add(
            "verified_winner",
            score=score,
            exposure=winner.exposure,
            hypotheses=self.hypotheses,
            strategies=dict(self.strategy_counts),
        )
        decision = materialize(
            proposal,
            self.snapshot,
            score=score,
            exposure=winner.exposure,
            budget=self.pool.status(),
            revision=self.revision,
            diagnostics={
                "sources": {
                    r: sorted(self.sources[r]) for r in winner.choices.values() if r in self.sources
                },
                "evidence": {
                    r: self.evidence_refs.get(r, [])
                    for r in winner.choices.values()
                    if r in self.sources
                },
                "transition": {
                    j: self.solver.options[r].change.readiness for j, r in winner.choices.items()
                },
                "launch_recovery": {
                    j: dict(view.replacement_reason_by_rank)
                    for j, view in self.snapshot.job_intents.items()
                    if view.replacement_reason_by_rank
                },
                "uncertain_clusters": dict(self.snapshot.uncertain_clusters),
                "dead_clusters": sorted(self.snapshot.dead_clusters),
                "retained": {
                    action.job_id: {
                        rank.placement.rank_id: {
                            "mechanism_id": rank.planning.mechanism_id,
                            "rationale": rank.planning.rationale or action.rationale,
                            "proposal_source": rank.planning.proposal_source,
                            "deployment_id": (rank.planning.prediction_lineage or {}).get(
                                "deployment_id"
                            ),
                        }
                        for rank in current_ranks(self.snapshot.job_intents[action.job_id])
                    }
                    for action in proposal.actions
                    if action.type == ActionType.KEEP
                },
                "alternatives": self._alternatives(winner),
                "baseline_conflicts": self.solver.baseline.violations,
                "residual_demand": self.residual_demand(),
                "prediction_work": self.pool.work_summary(),
                "limits": {
                    "swap_count": winner.swaps,
                    "swap_limit": self.inputs.slow_state.B_t,
                    "exposure": asdict(self.transitions.limits),
                },
                "releases": self.release_cases,
                "previous_release_observations": self.release_feedback,
                "strategy_credit": dict(self.strategy_credit),
                "observed_strategy_outcomes": self.strategy_outcomes,
                "scarcity": self.scarcity,
                "failed_assumptions": self.uncertainty,
            },
        )
        self.seal = fingerprint(decision)
        self.trace.add(
            "selection_sealed",
            ref=winner.ref,
            revision=self.revision,
            assignments={ref: p.choices for ref, p in self.solver.plans.items()},
            excluded=sorted(self.solver.excluded),
            score=winner.score,
            target=fingerprint(decision.target),
            projection=fingerprint(decision.projection),
        )
        return decision

"""S4 planner capabilities. Only the host owns scores, admission and final selection."""

import math
import statistics
import time
from collections import defaultdict
from collections.abc import Callable
from copy import deepcopy
from dataclasses import asdict
from inspect import signature

from src.agent.planning.evaluation import DIRECT_CONTROLS, ENGINE_FIELDS
from src.agent.planning.knowledge import contrast_report, eligible, episode
from src.agent.planning.search import STRATEGIES, SearchSession
from src.agent.planning.session import fingerprint
from src.agent.tools.workspace import Workspace
from src.core.models import Mechanism

ROOT_TOOLS = (
    "discover",
    "describe",
    "inspect",
    "query_perfdb",
    "query_evidence",
    "query_metrics",
    "query_mechanisms",
    "propose_mechanism",
    "create_tool",
    "invoke",
    "generate_variants",
    "predict_many",
    "score_ladders",
    "score_cluster_plans",
    "optimize_cluster",
    "explore_neighborhood",
    "compare_plans",
    "investigate",
    "finish",
)
SPECIALIST_TOOLS = ROOT_TOOLS[:-2]


def _limit(n, maximum=64):
    if type(n) is not int or not 1 <= n <= maximum:
        raise ValueError(f"expected an integer in 1..{maximum}")
    return n


def _page(rows, cursor, limit):
    if type(cursor) is not int or cursor < 0:
        raise ValueError("cursor must be a nonnegative offset")
    stop = cursor + _limit(limit)
    return {
        "items": rows[cursor:stop],
        "total": len(rows),
        "cursor": stop if stop < len(rows) else None,
    }


def _metric_summary(row, series):
    return {
        name: {
            "mean": statistics.fmean(m.values),
            "samples": len(m.values),
            "partial": m.partial,
            "compared": m.compared,
            "eligible_residual": eligible(row, name, m, "residual") is None,
            "residual_exclusion": eligible(row, name, m, "residual"),
            "eligible_demand": eligible(row, name, m, "demand") is None,
        }
        for name, m in series.items()
    }


def _aggregate(rows, definition):
    """A small data-only analysis language over numeric observations."""
    grouped = defaultdict(list)
    missing = 0
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("expected rows of objects")
        if any(row.get(k) != v for k, v in definition.get("where", {}).items()):
            continue
        value = row.get(definition["value"])
        if (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or not math.isfinite(value)
        ):
            missing += 1
            continue
        grouped[tuple(row.get(k) for k in definition["group_by"])].append(value)
    functions: dict[str, Callable] = {
        "mean": statistics.fmean,
        "median": statistics.median,
        "min": min,
        "max": max,
        "sum": sum,
    }
    return {
        "groups": [
            {"key": key, "n": len(values), "value": functions[definition["op"]](values)}
            for key, values in grouped.items()
        ],
        "missing": missing,
        "authority": "analysis_only",
    }


class ToolRegistry:
    """An allowlist for one reasoning branch. The coordinator serializes all mutations."""

    def __init__(self, session: SearchSession, *, jobs=None, delegate=None):
        self.session = session
        self.root = jobs is None
        self.scope = frozenset(session.solver.jobs if jobs is None else jobs)
        self.delegate = delegate
        self.finished = False
        self.names = ROOT_TOOLS if self.root else SPECIALIST_TOOLS

    def _jobs(self, jobs):
        if not isinstance(jobs, list) or not jobs or not set(jobs) <= self.scope:
            raise ValueError("expected a nonempty list of in-scope job IDs")
        return list(dict.fromkeys(jobs))

    def _drafts(self, refs):
        if not isinstance(refs, list) or not 1 <= len(refs) <= 256:
            raise ValueError("expected 1..256 draft handles")
        for ref in refs:
            draft = self.session.drafts[ref]
            self._jobs([draft.job_id])
        return refs

    def _edit(self, edit):
        if not isinstance(edit, dict):
            raise ValueError("expected a job -> option handle mapping")
        if edit:
            self._jobs(list(edit))
        return edit

    def _plan(self, ref):
        solver = self.session.solver
        if ref == "best":
            return solver.incumbent or solver.baseline
        if ref == "baseline":
            return solver.baseline
        if ref in solver.destinations:
            return solver.destinations[ref]
        return solver.plans[ref]

    def _summary(self, plan):
        return {
            "ref": plan.ref,
            "score": plan.score,
            "swaps": plan.swaps,
            "added_gpus": plan.added_gpus,
            "choices": {j: r for j, r in plan.choices.items() if j in self.scope},
            "exposure": plan.exposure,
            "violations": plan.violations,
            "view": "destination" if plan.ref in self.session.solver.destinations else "reachable",
            "eligible": not plan.violations
            and plan.ref not in self.session.solver.excluded
            and plan.ref not in self.session.solver.destinations,
        }

    def dispatch(self, name, arguments):
        """Run a registered capability and return a detached result with the actual budget delta."""
        s = self.session
        before = s.pool.status()["misses"]
        s.calls += 1
        try:
            if name not in self.names or not isinstance(arguments, dict):
                raise ValueError("unknown capability or invalid arguments")
            if self.finished or s.pool.closed or time.monotonic() >= s.search_deadline:
                raise ValueError("search window closed")
            if s.calls > 256:
                raise ValueError("tick tool-call allowance exhausted")
            value = getattr(self, name)(**deepcopy(arguments))
            output = {"status": "ok", "data": deepcopy(value)}
        except (
            KeyError,
            IndexError,
            TypeError,
            ValueError,
            ArithmeticError,
            AttributeError,
            SyntaxError,
        ) as exc:
            output = {"status": "error", "error": f"{type(exc).__name__}: {exc}"[:400]}
        output.update(
            tick=s.snapshot.tick,
            budget=s.pool.status(),
            cost=s.pool.status()["misses"] - before,
            revision=s.revision["policy"],
            warnings=[],
        )
        s.trace.add(
            "tool_call",
            name=name,
            root=self.root,
            status=output["status"],
            cost=output["cost"],
            request=fingerprint(arguments),
            error=output.get("error"),
        )
        return output

    def discover(self, topic=""):
        """Search the built-in catalog and this tick's named statistical analyses."""
        items = [{"name": n, "purpose": getattr(self, n).__doc__} for n in self.names]
        items.extend(
            {"name": k, "purpose": v["description"]} for k, v in self.session.analyses.items()
        )
        return [i for i in items if topic.lower() in str(i).lower()]

    def describe(self, name):
        """Show a tool's live signature and usage contract."""
        if name in self.session.analyses:
            return self.session.analyses[name]
        if name not in self.names:
            raise ValueError("unknown tool")
        fn = getattr(self, name)
        return {
            "name": name,
            "arguments": str(signature(fn)),
            "purpose": fn.__doc__,
            "cost": "distinct forecasts"
            if name
            in {"score_ladders", "predict_many", "explore_neighborhood", "score_cluster_plans"}
            else "no direct forecast charge",
            "authority": "proposal"
            if name in {"generate_variants", "propose_mechanism", "finish"}
            else "diagnostic or host-verified",
        }

    def inspect(self, subject="best", filters=None, fields=None, cursor=0, limit=12):
        """Page jobs, resources, policy, budget, drafts, plans, hypotheses, best or a plan/draft ID."""
        s = self.session
        if subject == "budget":
            return {
                **s.pool.status(),
                "tool_calls_remaining": max(0, 256 - s.calls),
                "search_seconds": max(0, s.search_deadline - time.monotonic()),
            }
        if subject == "policy":
            policy = s.policy()
            return {
                **policy,
                "priorities": {j: v for j, v in policy["priorities"].items() if j in self.scope},
            }
        if subject == "domains":
            return {
                "strategies": STRATEGIES,
                "engine_edits": sorted(ENGINE_FIELDS),
                "backend_controls": sorted(
                    s.engine_support.union(DIRECT_CONTROLS if s.direct else ())
                ),
                "share": "positive, sums to one, omit all to auto-size",
            }
        if subject == "portfolio":
            return {
                "proposed": dict(s.strategy_counts),
                "funded": dict(s.funded),
                "credit": dict(s.strategy_credit),
                "observed": s.strategy_outcomes,
            }
        if subject == "residual":
            return {j: v for j, v in s.residual_demand().items() if j in self.scope}
        if subject in s.batches:
            return s.inspect_batch(subject, self.scope)
        if subject == "jobs":
            rows = []
            for jid in sorted(self.scope, key=lambda j: (-s.inputs.priorities[j], j)):
                view = s.snapshot.job_intents[jid]
                rows.append(
                    {
                        **view.job,
                        "priority_score": s.inputs.priorities[jid],
                        "current": [r.placement.to_dict() for r in view.ranks.values()],
                        "options": s.solver.menu[jid],
                    }
                )
        elif subject == "resources":
            rows = [
                {**r, "key": key, "overlap_free_per_node": s.transitions.free[key]}
                for key, r in s.transitions.resources.items()
            ]
        elif subject == "drafts" or subject in s.drafts:
            refs = s.drafts if subject == "drafts" else self._drafts([subject])
            rows = []
            for ref in refs:
                d = s.drafts[ref]
                if d.job_id not in self.scope:
                    continue
                option = s.solver.options.get(ref)
                rows.append(
                    {
                        "ref": ref,
                        "job_id": d.job_id,
                        "source": d.source,
                        "sources": sorted(s.sources[ref]),
                        "parents": s.parents.get(ref, []),
                        "blocker": s.blocked.get(ref),
                        "hypotheses": sorted(s.claims.get(ref, ())),
                        "evidence": [
                            e
                            for e in s.evidence_refs.get(ref, [])
                            if self.root or "key" not in e or e["key"][1] in self.scope
                        ],
                        "new_misses": len(s.probe_keys(d).difference(s.pool.pending)),
                        "ranks": [p.to_dict() for p in d.placements],
                        "score": option.terms if option else None,
                        "error": s.failures.get(ref),
                        "predicted_y": option.action.predicted_y if option else None,
                    }
                )
        elif subject == "plans":
            rows = [
                self._summary(p) for p in sorted(s.solver.plans.values(), key=lambda p: p.order)
            ]
        elif subject == "destinations":
            rows = [self._summary(p) for p in s.solver.destinations.values()]
        elif subject == "releases" and self.root:
            rows = list(s.release_cases)
        elif subject == "hypotheses":
            rows = [h for h in s.hypotheses.values() if h["job_id"] in self.scope]
        else:
            return self._summary(self._plan(subject))
        if filters:
            rows = [r for r in rows if all(r.get(k) == v for k, v in filters.items())]
        if fields:
            rows = [{k: r.get(k) for k in fields} for r in rows]
        return _page(rows, cursor, limit)

    def query_perfdb(self, job_id, draft=None, limit=8):
        """Group pinned EvidenceRows by measured X. A draft requests exact per-rank observations."""
        self._jobs([job_id])
        if draft is not None:
            self._drafts([draft])
            if self.session.drafts[draft].job_id != job_id:
                raise ValueError("draft belongs to another job")
        return self.session.measured_profiles(
            job_id, draft=draft, scope=None if self.root else self.scope, limit=_limit(limit)
        )

    def query_evidence(self, job_id, outcome=None, contrast=None, limit=10, draft=None, pair=None):
        """Read recent measured and status-only cases. Contrast filters exact resolved X fields."""
        self._jobs([job_id])
        s = self.session
        context = None
        if draft is not None:
            self._drafts([draft])
            if s.drafts[draft].job_id != job_id:
                raise ValueError("draft belongs to another job")
            context = s.drafts[draft].features[0]
        cases = s.knowledge.cases(
            s.snapshot.job_intents[job_id].job, context, outcome=outcome, contrast=contrast
        )
        if not self.root:
            cases = [row for row in cases if row.job_id in self.scope]
        if pair is not None:
            if not outcome:
                raise ValueError("matched contrasts require an outcome")
            return contrast_report(cases, pair["field"], pair["left"], pair["right"], outcome)
        rows = []
        for row in cases:
            rows.append(
                {
                    "key": row.key,
                    "x": row.x_snapshot,
                    "env": row.evidence_env_label,
                    "rank_status": row.rank_status,
                    "y": _metric_summary(row, row.y_observed),
                    "v": _metric_summary(row, row.v_observed),
                    "predicted_y": row.y_predicted,
                    "mechanisms": row.mechanism_ids,
                    "episode": episode(row),
                    "quadrants": {
                        k: getattr(v, "value", v) for k, v in row.q_label_per_mechanism.items()
                    },
                    "available_at": row.evidence_available_timestamp_utc,
                }
            )
            if len(rows) >= _limit(limit):
                break
        return rows

    def query_metrics(self, rank_refs, signals, window=None, step=1, limit=16, aggregate=None):
        """Read S2 samples for [[job,rank]] within inclusive Unix seconds; step is a sample stride."""
        _limit(step, 10000)
        self._jobs([jid for jid, _ in rank_refs])
        keys = {tuple(key) for key in rank_refs}
        reduce: dict[str, Callable] = {
            "mean": statistics.fmean,
            "median": statistics.median,
            "min": min,
            "max": max,
        }
        if aggregate is not None and aggregate not in reduce:
            raise ValueError("invalid metric reduction")
        start, end = window if window else (-math.inf, self.session.inputs.evidence_store.cutoff)
        items = []
        for row in reversed(self.session.inputs.evidence_store.rows):
            if (row.job_id, row.rank_id) not in keys:
                continue
            for signal in signals:
                metric = row.y_observed.get(signal) or row.v_observed.get(signal)
                if metric is None:
                    continue
                samples = [
                    [ts, v]
                    for ts, v in zip(metric.timestamps, metric.values, strict=True)
                    if start <= ts <= end
                ][::step]
                if samples:
                    node = self.session.inputs.candidate_graph.node_table.get(signal)
                    items.append(
                        {
                            "key": row.key,
                            "signal": signal,
                            "samples": samples[:256],
                            "truncated": len(samples) > 256,
                            "compared": metric.compared,
                            "partial": metric.partial,
                            "unit": node.unit if node else None,
                            "source": row.x_snapshot.get("engine_name"),
                            "summary": reduce[aggregate]([v for _, v in samples])
                            if aggregate
                            else None,
                        }
                    )
                if len(items) >= _limit(limit):
                    return items
        return items

    def query_mechanisms(self, job_id, draft=None, outcome=None, limit=8):
        """Match scoped mechanisms and Beta support; trace graph edges backward from an outcome."""
        self._jobs([job_id])
        s = self.session
        view = s.snapshot.job_intents[job_id]
        contexts = [{**s.snapshot.model_catalogs.get(view.job["model_id"], {}), **view.job}]
        if draft:
            self._drafts([draft])
            if s.drafts[draft].job_id != job_id:
                raise ValueError("draft belongs to another job")
            contexts = list(s.drafts[draft].features)
        graph = s.inputs.candidate_graph
        upstream = set(graph.edges_by_dst.get(outcome, ()))
        for eid in list(upstream):
            upstream.update(graph.edges_by_dst.get(graph.edge_table[eid].src, ()))

        def matches(x):
            observed = s.observability.get((x.get("engine_name"), view.job["kind"]), set())
            result = []
            for m in s.inputs.mechanisms(x, concrete=bool(draft)):
                if outcome and not upstream.intersection(m["edge_ids"]):
                    continue
                required = {graph.edge_table[e].dst for e in m["edge_ids"]}
                result.append({**m, "unobserved": sorted(required - observed)})
                if len(result) == _limit(limit):
                    break
            return result

        return {
            "edges": [asdict(graph.edge_table[e]) for e in sorted(upstream)[:64]],
            "matches": [matches(x) for x in contexts],
        }

    def propose_mechanism(self, edges, scope, contrast, expected_change, falsifier, evidence_refs):
        """Stage [left_draft,right_draft]. For admission supply expected_change={input,mediator,outcome,v_direction,y_direction}; directions are increase or decrease."""
        s = self.session
        left, right = self._drafts(contrast)
        jid = s.drafts[left].job_id
        if (
            jid != s.drafts[right].job_id
            or left == right
            or not expected_change
            or not isinstance(falsifier, str)
            or not falsifier.strip()
        ):
            raise ValueError("provide distinct same-job drafts, direction and falsifier")
        if not isinstance(evidence_refs, list) or len(evidence_refs) > 128:
            raise ValueError("expected up to 128 evidence keys")
        known = {r.key for r in s.inputs.evidence_store.rows if self.root or r.job_id in self.scope}
        if any(tuple(key) not in known for key in evidence_refs):
            raise ValueError("unknown evidence key")

        def canonical(raw):
            normalized = s.proposal_validator._canonical_scope(raw)
            normalized["conditions"].sort(key=fingerprint)
            return normalized

        scope = canonical(scope)
        if isinstance(expected_change, dict):
            if (
                set(expected_change)
                != {"input", "mediator", "outcome", "v_direction", "y_direction"}
                or expected_change["input"] not in scope["x"]
                or expected_change["mediator"] not in scope["v"]
                or any(
                    expected_change[k] not in {"increase", "decrease"}
                    for k in ("v_direction", "y_direction")
                )
            ):
                raise ValueError("specify a scoped input, mediator, outcome and both directions")
        elif not isinstance(expected_change, str) or not expected_change.strip():
            raise ValueError("expected a direction or a testable path")
        proposal = Mechanism(sorted(set(edges)), scope, str(expected_change))
        registry = s.inputs.mechanism_registry
        for mid, known_mechanism in registry.mechanism_table.items():
            if (
                sorted(known_mechanism.edge_ids) == proposal.edge_ids
                and canonical(known_mechanism.scope) == scope
            ):
                return {"status": "known", "mechanism_id": mid}
        ok, errors = s.proposal_validator.val_mechanism_proposal(proposal)
        if not ok:
            raise ValueError("; ".join(errors))
        graph = s.inputs.candidate_graph
        if isinstance(expected_change, dict):
            effect = expected_change
            pairs = {(graph.edge_table[e].src, graph.edge_table[e].dst) for e in proposal.edge_ids}
            if (
                not {(effect["input"], effect["mediator"]), (effect["mediator"], effect["outcome"])}
                <= pairs
            ):
                raise ValueError("expected change must traverse the proposed edges")
        if any(
            registry.match_scope(proposal, x)["quality"] == "reject"
            for ref in (left, right)
            for x in s.drafts[ref].features
        ):
            raise ValueError("contrast is outside mechanism scope")
        if not any(
            {x.get(field) for x in s.drafts[left].features}
            != {x.get(field) for x in s.drafts[right].features}
            for field in scope["x"]
        ):
            raise ValueError("the two drafts do not contrast a scoped input")
        ref = f"{s.snapshot.tick}:hypothesis:{proposal.mechanism_id}"
        new = ref not in s.hypotheses
        record = s.hypotheses.setdefault(
            ref,
            {
                "ref": ref,
                "job_id": jid,
                "edges": proposal.edge_ids,
                "scope": scope,
                "contrast": contrast,
                "expected_change": expected_change,
                "falsifier": falsifier,
                "evidence_refs": sorted(set(map(tuple, evidence_refs))),
            },
        )
        if new:
            s.stage_contrast(record)
        elif record["contrast"] == contrast and record["expected_change"] == expected_change:
            record["evidence_refs"] = sorted(
                set(record["evidence_refs"]).union(map(tuple, evidence_refs))
            )[:128]
        return {
            "status": "staged",
            "ref": ref,
            "contrast": contrast,
            "negative_control": record.get("negative_control"),
        }

    def create_tool(self, name, description, definition, examples):
        """Register a grouped reduction or {program,kind,units?} over rows. Examples are mandatory."""
        s = self.session
        if name in ROOT_TOOLS or not name.isidentifier() or len(s.analyses) >= 16:
            raise ValueError("expected a fresh analysis name within the tick allowance")
        if not isinstance(examples, list) or not examples:
            raise ValueError("expected example rows")
        if "program" in definition:
            if set(definition) - {"program", "kind", "units"} or definition.get("kind") not in {
                "analysis",
                "proposal",
                "acquisition",
                "shadow_score",
            }:
                raise ValueError("expected analysis, proposal, acquisition or shadow_score")
            check = self._program(definition, examples[:32])
            self._program(definition, list(reversed(examples[:32])))
            self._program(definition, [])
        else:
            if set(definition) - {"group_by", "value", "op", "where"}:
                raise ValueError("expected a grouped numeric analysis")
            if not isinstance(definition["group_by"], list) or len(definition["group_by"]) > 4:
                raise ValueError("group_by requires up to four field names")
            check = _aggregate([*examples[:32], {}], definition)
            if not check["groups"]:
                raise ValueError("no finite values in examples")
        spec = {
            "description": description,
            "definition": definition,
            "version": fingerprint(definition),
        }
        if name in s.analyses and s.analyses[name] != spec:
            raise ValueError("analysis already registered")
        s.analyses[name] = spec
        s.trace.add("analysis_created", name=name, definition=definition, version=spec["version"])
        return {"name": name, "example": check, "version": spec["version"]}

    def _program(self, definition, rows):
        output = Workspace({"rows": rows}, self.session.search_deadline).run(definition["program"])
        if definition["kind"] == "proposal":
            if not isinstance(output, list) or len(output) > 256:
                raise ValueError("a proposal program must return at most 256 bundles")
            for bundle in output:
                self._edit(bundle)
        return output

    def invoke(self, name, rows):
        """Run a named read-only analysis on up to 1024 rows from tool results."""
        _limit(len(rows), 1024)
        spec = self.session.analyses[name]
        definition = spec["definition"]
        self.session.trace.add(
            "analysis_invoked", version=spec["version"], inputs=fingerprint(rows), rows=len(rows)
        )
        if "program" in definition:
            return {
                "output": self._program(definition, rows),
                "authority": "analysis_only",
                "version": spec["version"],
            }
        return _aggregate(rows, definition)

    def generate_variants(self, jobs, domains=None, parents=None, bundles=None, limit=24):
        """Draft exact ladders via bundles=[{job:[{target:[c,p,n],tp,pp,min_chains,max_chains,share}]}] or domains."""
        jobs = self._jobs(jobs)
        if parents:
            self._drafts(parents)
        strategies = ["agent"]
        if bundles and not domains:
            strategies = []
        elif parents and not domains:
            strategies = ["local", "evolution"]
        return self.session.generate(
            jobs,
            strategies,
            _limit(limit, 256),
            domains=domains,
            parents=parents or [],
            bundles=bundles or [],
        )

    def predict_many(self, drafts, scenarios=None, fidelity="assigned", background=False):
        """Forecast resolved ranks under their assigned shares; charges only new scenario misses."""
        return self.session.request_batch(
            self._drafts(drafts), True, scenarios, fidelity, background
        )

    def score_ladders(self, drafts, scenarios=None, fidelity="assigned", background=False):
        """Forecast and add complete job options to the common optimizer menu."""
        return self.session.request_batch(
            self._drafts(drafts), False, scenarios, fidelity, background
        )

    def score_cluster_plans(self, assignments, base_plan="best", top=16):
        """Score [{job:draft_or_option}] edits. Buy only the missing forecasts, then verify leaders."""
        _limit(len(assignments), 100_000)
        _limit(top)
        s = self.session
        base = self._plan(base_plan)
        if base.ref in s.solver.destinations:
            raise ValueError("a destination is not a reachable base")
        missing: dict[str, None] = {}
        for edit in assignments:
            for job, ref in self._edit(edit).items():
                if ref in s.solver.options and s.solver.options[ref].action.job_id == job:
                    continue
                if ref not in s.drafts or s.drafts[ref].job_id != job:
                    raise ValueError(
                        "assignment requires an in-scope option or draft for each edit"
                    )
                missing[ref] = None
        failures = {}
        if missing:
            _limit(len(missing), 256)
            results = s.evaluate(missing)
            failures = {r: result["error"] for r, result in results.items() if "error" in result}
        eligible = (
            [edit for edit in assignments if not failures.keys() & edit.values()]
            if failures
            else assignments
        )
        checked, total = self.session.solver.score_batch(
            eligible,
            base.ref,
            self.session.search_deadline,
            top,
        )
        return {
            "scored": total,
            "checked": [self._summary(p) for p in checked],
            "unscored": len(assignments) - total,
            "failed_options": failures,
        }

    def optimize_cluster(self, force=None, forbid=None, reserves=None, seconds=2, view="reachable"):
        """Solve a restricted menu. Force maps jobs to options; forbid lists options; reserves maps target keys to GPUs."""
        force = dict(self._edit(force or {}))
        if not self.root:
            fixed = self._plan("best").choices
            force.update({j: r for j, r in fixed.items() if j not in self.scope})
            for ref in forbid or ():
                self._jobs([self.session.solver.options[ref].action.job_id])
        if not 0 < seconds <= 10:
            raise ValueError("seconds must be in (0, 10]")
        if view not in {"reachable", "destination"}:
            raise ValueError("view must be reachable or destination")
        return self.session.optimize(
            seconds=seconds,
            force=force,
            forbid=forbid or [],
            reserves=reserves,
            destination=view == "destination",
        )

    def explore_neighborhood(self, jobs, base_plan="best", strategies=None, allowance=12):
        """Reopen jobs around a complete plan using evidence/global/local/resource/mechanism/uncertainty/evolution."""
        jobs = self._jobs(jobs)
        base = self._plan(base_plan)
        s = self.session
        fixed = {j: r for j, r in base.choices.items() if j not in jobs}
        s.advance(jobs, _limit(allowance), strategies=strategies or STRATEGIES, fixed=fixed)
        return s.optimize(force=fixed)

    def compare_plans(self, left, right):
        """Compare complete plan handles and show changed jobs, risk, cost and service deltas."""
        a, b = self._plan(left), self._plan(right)
        options = self.session.solver.options
        return {
            "delta": b.score - a.score,
            "left": self._summary(a),
            "right": self._summary(b),
            "changes": {
                j: [
                    {"terms": options[ref].terms, "served": options[ref].action.served_fraction}
                    for ref in (a.choices[j], b.choices[j])
                ]
                for j in sorted(self.scope)
                if a.choices[j] != b.choices[j]
            },
        }

    def investigate(self, question, jobs, allowance=2):
        """Launch a child for a scoped question over several jobs. Allowance counts model turns."""
        if not self.delegate or not question:
            raise ValueError("a specialist and a question are required")
        return self.delegate(question, self._jobs(jobs), _limit(allowance, 4))

    def finish(self, preferred_plan=None, explanation=""):
        """End this root's search. A preferred result is advisory; verification determines the winner."""
        preferred = self._plan(preferred_plan or "best")
        if preferred is None:
            raise ValueError("no candidate available")
        incumbent = self.session.solver.incumbent
        if explanation and incumbent and preferred.ref == incumbent.ref:
            self.session.notes[preferred.ref] = str(explanation)[:500]
        self.finished = True
        return {"preferred": preferred.ref, "incumbent": self._summary(self._plan("best"))}

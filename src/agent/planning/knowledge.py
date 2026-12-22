"""Point-in-time deployment cohorts, metric eligibility and mechanism intake."""

import math
from collections import Counter, defaultdict
from dataclasses import replace
from itertools import chain
from statistics import fmean, median

from src.agent.exploration.eig import find_eligible_paths
from src.agent.planning.scoring import LATENCY, TPS
from src.agent.prediction.compatibility import canonicalize_dtype, canonicalize_gpu
from src.core.models import Mechanism


def episode(row):
    return row.prediction_lineage.get("deployment_id") or (row.job_id, row.rank_id)


def eligible(row, name, metric, purpose):
    if metric.partial:
        return "partial"
    if row.rank_status not in {"running", "degraded"}:
        return "not_serving"
    if row.prediction_lineage.get("warmup"):
        return "warmup"
    if purpose == "demand":
        return None
    if purpose == "residual" and not metric.compared:
        return "not_compared"
    if row.x_snapshot.get("workload_type") == "online":
        queue = row.v_observed.get("depth_req_q")
        if name in (TPS, *LATENCY) and (not queue or queue.partial):
            return "unknown_queue"
        if queue and not queue.partial and name in (TPS, *LATENCY):
            if not set(metric.timestamps).issubset(queue.timestamps):
                return "unaligned_queue"
            if name == TPS and max(queue.values) <= 0:
                return "idle_arrival_limited"
            if name == TPS and min(queue.values) <= 0:
                return "intermittent_backlog"
            if name in LATENCY and max(queue.values) > 0:
                return "queue_in_latency"
    return None


def _workload_distance(left, right):
    return math.fsum(
        abs(math.log(float(left[k]) / float(right[k])))
        for k in (
            "isl_token_avg",
            "osl_token_avg",
            "request_arrival_rate",
            "max_concurrent_streaming",
        )
        if (left.get(k) or 0) > 0 and (right.get(k) or 0) > 0
    )


_CONTROL_FIELDS = (
    "model_id",
    "workload_type",
    "gpu_type",
    "weight_dtype",
    "engine_name",
    "engine_version",
    "interconnect_type",
    "tp",
    "pp",
    "dp",
    "isl_token_avg",
    "osl_token_avg",
    "request_arrival_rate",
    "max_concurrent_streaming",
    "peak_to_mean_ratio",
    "multi_turn_ratio",
    "workload_prefix_concentration",
    "shared_prefix_length_avg",
    "is_session_affinity",
    "inference_framework",
    "gpu_per_node",
    "num_nodes_per_chain",
    "max_model_len",
    "activation_dtype",
    "attn_backend",
    "max_num_seq",
    "max_num_batched_tokens",
    "chunked_prefill_enabled",
    "prefix_cache_enabled",
    "gpu_mem_util",
    "block_size",
    "kv_cache_dtype",
)


def _performance_facts(x):
    facts = {k: x.get(k) for k in _CONTROL_FIELDS}
    facts["gpu_type"] = canonicalize_gpu(x.get("gpu_type"))
    facts["weight_dtype"] = canonicalize_dtype(x.get("weight_dtype"))
    if x.get("_assigned_concurrency") is not None:
        facts["max_concurrent_streaming"] = x["_assigned_concurrency"]
    return facts


def _with_deployment_identity(row):
    # S2 stores graph X columns. Model ID and framework are not graph nodes;
    # recover them only from this deployment's own saved forecast.
    lineage = row.prediction_lineage
    exported = lineage.get("x_features") or {}
    hard = (lineage.get("context") or {}).get("hard") or {}
    x = dict(row.x_snapshot)
    for field in ("model_id", "inference_framework", "workload_type"):
        value = exported.get(field) or hard.get(field)
        if value and not x.get(field):
            x[field] = value
    return replace(row, x_snapshot=x)


def _profile(group, reference):
    """Report medians and ranges of episode means, not merged fleet percentiles."""
    facts = group["features"]
    profile: dict = {
        "gpu": facts["gpu_type"],
        "features": facts,
        "workload_distance": _workload_distance(facts, reference),
        "identity": "recorded_model" if facts["model_id"] else "same_job_only",
        "y": {},
        "v": {},
        "support": {},
    }
    for axis in ("y", "v"):
        for name, samples in group[axis].items():
            values = [v for _, v in samples.values()]
            profile[axis][name] = median(values)
            profile["support"][name] = {
                "episodes": len(samples),
                "range": [min(values), max(values)],
                "keys": [key for key, _ in list(samples.values())[:8]],
            }
    return profile


class EvidenceIndex:
    """Index a bounded read set once. A repeated window does not add a deployment."""

    def __init__(self, rows):
        self.by_job = defaultdict(list)
        self.by_model = defaultdict(list)
        self.by_key = {}
        self.observable: dict[tuple, set[str]] = defaultdict(set)
        for original in reversed(rows):
            row = _with_deployment_identity(original)
            x = row.x_snapshot
            self.by_job[row.job_id].append(row)
            self.by_model[x.get("model_id"), x.get("workload_type")].append(row)
            self.by_key[row.key] = row
            self.observable[x.get("engine_name"), x.get("workload_type")].update(
                k for k, m in {**row.y_observed, **row.v_observed}.items() if not m.partial
            )

    def cases(self, job, x=None, *, outcome=None, contrast=None, independent=True):
        x = x or job
        rows = [*self.by_job[job["job_id"]], *self.by_model[job["model_id"], job["kind"]]]
        chosen: dict = {}
        for row in rows:
            facts = row.x_snapshot
            if any(
                facts.get(k) not in (None, v)
                for k, v in (
                    ("model_id", job["model_id"]),
                    ("workload_type", job["kind"]),
                    ("engine_name", x.get("engine_name")),
                    ("engine_version", x.get("engine_version")),
                )
                if v is not None
            ):
                continue
            if outcome and outcome not in row.y_observed and outcome not in row.v_observed:
                continue
            if contrast and any(facts.get(k) != v for k, v in contrast.items()):
                continue
            different = sum(
                facts.get(k) != x.get(k)
                for k in ("tp", "pp", "gpu_type", "weight_dtype", "interconnect_type")
                if k in x
            )
            distance = _workload_distance(facts, x)
            key = episode(row) if independent else row.key
            order = (different, distance, -row.tick, row.key)
            if key not in chosen or order < chosen[key][0]:
                chosen[key] = order, row
        return [row for _, row in sorted(chosen.values(), key=lambda item: item[0])]

    def performance(self, job, context, *, scope=None, limit=32, exact=False):
        """PerfDB is a view of pinned EvidenceRows, grouped by measured operating point.

        Each deployment contributes its newest usable window per metric. A rank
        can supply a useful observation without a previous prediction to subtract.
        Shape discovery never turns that observation into a forecast.
        """
        reference = _performance_facts(context)
        groups: dict[tuple, dict] = {}
        excluded: Counter = Counter()
        failures: dict = {}
        unidentified = (
            r
            for r in self.by_job[job["job_id"]]
            if not r.x_snapshot.get("model_id") and r.x_snapshot.get("workload_type") == job["kind"]
        )
        for row in chain(self.by_model[job["model_id"], job["kind"]], unidentified):
            if scope is not None and row.job_id not in scope:
                continue
            x = _performance_facts(row.x_snapshot)
            if row.prediction_lineage.get("assigned_concurrency") is not None:
                x["max_concurrent_streaming"] = row.prediction_lineage["assigned_concurrency"]
            if not x["gpu_type"] or not all(
                type(x[k]) is int and x[k] > 0 for k in ("tp", "pp", "dp")
            ):
                excluded["missing_layout"] += 1
                continue
            if any(
                reference[k] is not None and x[k] != reference[k]
                for k in ("engine_name", "engine_version", "weight_dtype")
            ):
                excluded["incompatible_runtime"] += 1
                continue
            if job["kind"] == "online" and bool(x["request_arrival_rate"]) != bool(
                reference["request_arrival_rate"]
            ):
                excluded["different_traffic_mode"] += 1
                continue
            if exact and x != reference:
                excluded["different_operating_point"] += 1
                continue
            deployment = episode(row)
            if row.rank_status == "failed":
                failures.setdefault(deployment, row.key)
                continue
            if deployment in failures:
                continue
            signature = tuple(x.values())
            for axis, series in (("y", row.y_observed), ("v", row.v_observed)):
                for name, metric in series.items():
                    reason = eligible(row, name, metric, "measurement")
                    if reason:
                        excluded[reason] += 1
                        continue
                    group = groups.setdefault(signature, {"features": x, "y": {}, "v": {}})
                    samples = group[axis].setdefault(name, {})
                    samples.setdefault(deployment, (row.key, fmean(metric.values)))

        profiles = [_profile(group, reference) for group in groups.values() if group["y"]]
        profiles.sort(
            key=lambda p: (
                p["identity"] != "recorded_model",
                p["workload_distance"],
                -p["support"].get(TPS, {}).get("episodes", 0),
            )
        )
        return {
            "source": "EvidenceRow",
            "table": "master_table",
            "basis": "observed_rank_metrics",
            "dp_basis": "committed_maximum",
            "status": "measured" if profiles else "no_coverage",
            "match": "exact" if exact else "nearby",
            "rows": profiles[:limit],
            "total_profiles": len(profiles),
            "failed_episodes": len(failures),
            "failure_keys": list(failures.values())[:limit],
            "excluded": dict(excluded),
        }

    def disconfirm(self, job, draft, forecasts):
        issues = []
        for x, forecast in zip(draft.features, forecasts, strict=True):
            for row in self.cases(job, x)[:12]:
                if canonicalize_gpu(row.evidence_env_label[-1]) != canonicalize_gpu(
                    x.get("gpu_type")
                ):
                    continue
                if any(
                    row.x_snapshot.get(k) != x.get(k)
                    for k in ("tp", "pp", "dp", "engine_name", "engine_version")
                ):
                    continue
                if row.rank_status == "failed":
                    issues.append({"case": row.key, "reason": "failed_same_shape"})
                    continue
                for key in (TPS, *LATENCY):
                    metric = row.y_observed.get(key)
                    if (
                        not metric
                        or key not in forecast.y
                        or eligible(row, key, metric, "measurement")
                    ):
                        continue
                    actual, expected = fmean(metric.values), forecast.y[key]
                    if expected is None or expected <= 0:
                        continue
                    adverse = actual < 0.8 * expected if key == TPS else actual > 1.2 * expected
                    if adverse:
                        issues.append(
                            {
                                "case": row.key,
                                "metric": key,
                                "observed": actual,
                                "forecast": expected,
                            }
                        )
        return issues[:8]

    def strategy_outcomes(self):
        """Score the reliability of forecasts only after comparable service was observed."""
        samples: dict[str, dict] = defaultdict(dict)
        for row in self.by_key.values():
            source = row.prediction_lineage.get("proposal_source")
            predicted = row.prediction_lineage.get("decision_y", {}).get(TPS)
            measured = row.y_observed.get(TPS)
            if (
                not source
                or not predicted
                or not measured
                or eligible(row, TPS, measured, "residual")
                or predicted <= 0
            ):
                continue
            actual = fmean(measured.values)
            relative = abs(predicted - actual) / max(predicted, actual)
            samples[source].setdefault(episode(row), relative)
        return {
            name: {"episodes": len(rows), "median_relative_error": median(rows.values())}
            for name, rows in samples.items()
        }


def _controls(x, field):
    return tuple((name, x.get(name)) for name in _CONTROL_FIELDS if name != field)


def contrast_report(rows, field, left, right, metric):
    """Keep source, topology and workload fixed; summarize only supported episode pairs."""
    if left == right:
        raise ValueError("a contrast requires two different values")
    strata: dict[tuple, dict] = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        measurement = row.y_observed.get(metric) or row.v_observed.get(metric)
        if measurement is None or eligible(row, metric, measurement, "residual"):
            continue
        x = row.x_snapshot
        level = x.get(field)
        if level not in (left, right):
            continue
        key = _controls(x, field)
        strata[key][level].setdefault(episode(row), fmean(measurement.values))
    effects = []
    for group in strata.values():
        if left in group and right in group and not group[left].keys() & group[right].keys():
            effects.append(median(group[right].values()) - median(group[left].values()))
    return {
        "field": field,
        "metric": metric,
        "strata": len(effects),
        "median_difference": median(effects) if effects else None,
        "range": [min(effects), max(effects)] if effects else None,
        "status": "matched_observations" if effects else "unsupported",
    }


def qualify(hypothesis, drafts, index, graph, registry):
    """Require matched deployment episodes supporting both directions of the staged path."""
    effect = hypothesis["expected_change"]
    if not isinstance(effect, dict):
        return None
    left, right = (drafts[ref] for ref in hypothesis["contrast"])
    if len(left.features) != 1 or len(right.features) != 1:
        return None
    a, b = left.features[0], right.features[0]
    field, mediator, outcome = effect["input"], effect["mediator"], effect["outcome"]
    if _controls(a, field) != _controls(b, field) or a.get(field) == b.get(field):
        return None
    levels = [a.get(field), b.get(field)]
    if None in levels:
        return None
    claim = Mechanism(
        hypothesis["edges"],
        hypothesis["scope"],
        f"{field}: {levels[0]} -> {levels[1]}; {mediator} {effect['v_direction']}, "
        f"{outcome} {effect['y_direction']}. Falsifier: {hypothesis['falsifier']}",
    )
    if not any(
        (first.src, first.dst, second.dst) == (field, mediator, outcome)
        and first.status == second.status == "active"
        for first, second in find_eligible_paths(claim, graph)
    ):
        return None
    samples: dict = {level: {} for level in levels}
    for key in sorted(hypothesis["evidence_refs"], reverse=True):
        row = index.by_key[tuple(key)]
        x = row.x_snapshot
        if x.get(field) not in samples or _controls(x, field) != _controls(a, field):
            continue
        if registry.match_scope(claim, x)["quality"] != "exact":
            continue
        v = row.v_observed.get(mediator)
        y = row.y_observed.get(outcome)
        if (
            not v
            or not y
            or eligible(row, mediator, v, "residual")
            or eligible(row, outcome, y, "residual")
        ):
            continue
        start = max(min(v.timestamps), min(y.timestamps))
        end = min(max(v.timestamps), max(y.timestamps))
        observed = [
            [value for ts, value in zip(m.timestamps, m.values, strict=True) if start <= ts <= end]
            for m in (v, y)
        ]
        if all(observed):
            samples[x[field]].setdefault(episode(row), tuple(map(fmean, observed)))
    before, after = (samples[level] for level in levels)
    if not before or not after or before.keys() & after.keys():
        return None
    for i, name in enumerate(("v_direction", "y_direction")):
        difference = median(v[i] for v in after.values()) - median(v[i] for v in before.values())
        if difference == 0 or (difference > 0) != (effect[name] == "increase"):
            return None
    return claim

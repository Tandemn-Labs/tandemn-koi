"""Collect rank observations for the saved window and frozen planning snapshot."""

from collections import defaultdict
from collections.abc import Mapping
from datetime import datetime
from math import isfinite

from src.system.infra.metrics.base import MetricAdapter, MetricQueryError, RankKey, RankObservations
from src.system.infra.resource_map import GlobalPlanningSnapshot
from tdcp import resource_map_pb2

_SERVING_PHASES = {
    resource_map_pb2.WORKLOAD_PHASE_RUNNING,
    resource_map_pb2.WORKLOAD_PHASE_DEGRADED,
}

# Historical note: RM owns replica counts; the collector does not verify them.
# TODO - A part of the telemetry bundle should also include
# expected replica count, given that we have that in the existing
# implementation. have to make it still\
# to get how many number of chains are beneath it,
# I have to group the database by ANOTHER key which is more granular than rank id

# MAJOR TODO (hetarth)
# TODO: Decide how to split a shared node's hourly cost among ranks.
# Until then, leave observed cost_per_token absent.


class FederatedTelemetry:
    def __init__(
        self,
        *,
        plugins: Mapping[tuple[str, str], MetricAdapter],
        sample_bucket_sec: int = 10,
    ) -> None:
        if (
            isinstance(sample_bucket_sec, bool)
            or not isinstance(sample_bucket_sec, int)
            or sample_bucket_sec <= 0
        ):
            raise ValueError("sample_bucket_sec must be a positive integer")
        self.plugins = plugins
        self.sample_bucket_sec = sample_bucket_sec

    # TODO (hetarth) : code smells - put in different sub functions
    def collect_telemetry(
        self, *, snapshot: GlobalPlanningSnapshot, start: datetime, end: datetime
    ) -> dict[RankKey, RankObservations]:
        """Return observations for serving ranks, including empty entries for missing data."""
        if start.utcoffset() is None or end.utcoffset() is None or start >= end:
            raise ValueError("telemetry requires a positive, timezone-aware window")

        observations: dict[RankKey, RankObservations] = {}

        groups: dict[tuple[str, tuple[str, str]], list[RankKey]] = defaultdict(list)
        for job_id, job in snapshot.job_intents.items():
            for rank_id, view in job.ranks.items():
                rank = view.resource_state
                if rank is None or not any(
                    chain.status.phase in _SERVING_PHASES for chain in rank.chains
                ):
                    continue
                key = (job_id, rank_id)
                output = observations[key] = RankObservations()
                # TODO (hetarth): Select a GPU adapter by device source instead of defaulting to DCGM.
                for source in (("engine", rank.runtime.engine), ("device", "dcgm")):
                    if source in self.plugins:
                        groups[(view.placement.cluster_id, source)].append(key)
                    else:
                        output.warnings += (f"No {source[0]} adapter for {source[1]!r}",)
        # TODO (hetarth): Parallelize this as it is blocking call.
        for (cluster_id, source), ranks in groups.items():
            results = self.plugins[source].collect(
                ranks,
                cluster_id=cluster_id,
                start=start,
                end=end,
                step_seconds=self.sample_bucket_sec,
            )
            unexpected = results.keys() - set(ranks)
            if unexpected:
                raise MetricQueryError(f"{source}: unexpected job/rank keys {unexpected!r}")
            for key, result in results.items():
                output = observations[key]
                for category in ("v", "y"):
                    target = getattr(output, category)
                    for name, values in getattr(result, category).items():
                        if name in output.timestamps:
                            raise MetricQueryError(f"duplicate observation {name!r} for {key!r}")
                        times = result.timestamps[name]
                        keep = (times > start.timestamp()) & (times <= end.timestamp())
                        if keep.any():
                            target[name] = values[keep]
                            output.timestamps[name] = times[keep]
                output.warnings += result.warnings
                output.infos += result.infos
                output.partial_fields.update(result.partial_fields)

        for (job_id, _), output in observations.items():
            target_ms = snapshot.job_intents[job_id].job.get("target_p99_ttft_ms")
            if (
                not isinstance(target_ms, bool)
                and isinstance(target_ms, int | float)
                and isfinite(target_ms)
                and target_ms > 0
                and "p99_ttft_ms" in output.y
            ):
                # TODO - Change SLO Margin for Online/Offline Inference  - have a discussion
                output.y["slo_margin"] = (target_ms - output.y["p99_ttft_ms"]) / target_ms
                output.timestamps["slo_margin"] = output.timestamps["p99_ttft_ms"]
                if "p99_ttft_ms" in output.partial_fields:
                    output.partial_fields.add("slo_margin")
        return observations

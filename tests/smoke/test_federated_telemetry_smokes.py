from copy import deepcopy
from datetime import UTC, datetime, timedelta
from unittest.mock import Mock

import numpy as np
import pytest
from resource_fixtures import observe, rank, resource_map, snapshot
from src.system.infra.federated_telemetry import FederatedTelemetry
from src.system.infra.metrics.adapters.dcgm import DCGMAdapter
from src.system.infra.metrics.adapters.sglang import SGLangAdapter
from src.system.infra.metrics.adapters.vllm import VLLMAdapter
from src.system.infra.metrics.base import MetricQueryError, QueryResult, TimeSeries, load_plugins
from tandemn.resourcemap.v1alpha1 import resource_map_pb2

START = datetime(2026, 11, 19, 10, tzinfo=UTC)
END = START + timedelta(seconds=30)


def test_collector_routes_frozen_serving_ranks_and_keeps_only_window_samples():
    rm = resource_map(clusters=("west", "east"))
    observe(rm, "job_a", rank(cluster="west", rank_id="same"))
    observe(rm, "job_b", rank(cluster="west", rank_id="same"))
    observe(rm, "job_a", rank(cluster="east", rank_id="empty"))
    observe(rm, "job_a", rank(cluster="east", rank_id="sgl")).runtime.engine = "sglang"
    pending = observe(rm, "job_a", rank(cluster="east", rank_id="pending"))
    pending.chains[0].status.phase = resource_map_pb2.WORKLOAD_PHASE_UNBOUND
    draining = observe(rm, "job_a", rank(cluster="east", rank_id="draining"))
    draining.ClearField("chains")
    frozen = snapshot({"job_a": {"target_p99_ttft_ms": 200}, "job_b": {}}, rm=rm)
    frozen.job_intents["job_a"].ranks["placement_only"] = rank(rank_id="placement_only")
    before = deepcopy(frozen)

    def query_range(query, *, start, end, step_seconds):
        assert (start, end, step_seconds) == (START, END, 15)
        for rank_id in ("pending", "placement_only", "draining"):
            assert f'tandemn_rank_id="{rank_id}"' not in query
        times = np.array([start.timestamp(), end.timestamp()])
        if "vllm:generation_tokens_total" in query and 'tandemn_cluster_id="west"' in query:
            return QueryResult(
                tuple(
                    TimeSeries(
                        {"tandemn_job_id": job_id, "tandemn_rank_id": "same"},
                        times,
                        np.array([99.0, value]),
                    )
                    for job_id, value in (("job_a", 0.0), ("job_b", 17.0))
                )
            )
        if "sglang:time_to_first_token_seconds_bucket" in query:
            return QueryResult(
                (
                    TimeSeries(
                        {"tandemn_job_id": "job_a", "tandemn_rank_id": "sgl"},
                        times,
                        np.array([0.1, 0.3]),
                    ),
                ),
                warnings=("partial response",),
                infos=("notice",),
            )
        if "DCGM_FI_PROF_SM_ACTIVE" in query and 'tandemn_cluster_id="east"' in query:
            return QueryResult(
                (
                    TimeSeries(
                        {"tandemn_job_id": "job_a", "tandemn_rank_id": "sgl"},
                        times,
                        np.array([0.2, 0.5]),
                    ),
                    TimeSeries(
                        {"tandemn_job_id": "job_a", "tandemn_rank_id": "empty"},
                        times[:1],
                        np.array([0.2]),
                    ),
                )
            )
        return QueryResult(())

    reader = Mock(query_range=query_range)
    vllm, sglang, dcgm = (adapter(reader) for adapter in (VLLMAdapter, SGLangAdapter, DCGMAdapter))
    for adapter in (vllm, sglang, dcgm):
        adapter.collect = Mock(wraps=adapter.collect)
    telemetry = FederatedTelemetry(plugins=load_plugins([vllm, sglang, dcgm]), sample_bucket_sec=15)
    for _ in range(2):  # Reusing a window never consults a clock or advances an internal cursor.
        output = telemetry.collect_telemetry(snapshot=frozen, start=START, end=END)
        assert set(output) == {
            ("job_a", "same"),
            ("job_b", "same"),
            ("job_a", "sgl"),
            ("job_a", "empty"),
        }
        for job_id, value in (("job_a", 0), ("job_b", 17)):
            observed = output[job_id, "same"]
            assert observed.y["throughput_token_per_sec"].tolist() == [value]
            assert observed.timestamps["throughput_token_per_sec"].tolist() == [END.timestamp()]
            assert "cost_per_token" not in observed.y
        assert output["job_a", "empty"].timestamps == {}
        observed = output["job_a", "sgl"]
        assert observed.v["sm_utilization"].tolist() == [0.5]
        assert observed.timestamps["sm_utilization"].tolist() == [END.timestamp()]
        assert observed.y["slo_margin"].tolist() == [-0.5]
        assert observed.timestamps["slo_margin"].tolist() == [END.timestamp()]
        assert observed.warnings == ("ttft_p99_seconds: partial response",)
        assert observed.infos == ("ttft_p99_seconds: notice",)
        assert observed.partial_fields == {"p99_ttft_ms", "slo_margin"}

    assert frozen == before
    for adapter, expected in (
        (vllm, {"west": {("job_a", "same"), ("job_b", "same")}, "east": {("job_a", "empty")}}),
        (sglang, {"east": {("job_a", "sgl")}}),
        (
            dcgm,
            {
                "west": {("job_a", "same"), ("job_b", "same")},
                "east": {("job_a", "empty"), ("job_a", "sgl")},
            },
        ),
    ):
        assert adapter.collect.call_count == 2 * len(expected)
        for call in adapter.collect.call_args_list:
            assert set(call.args[0]) == expected[call.kwargs["cluster_id"]]


def test_missing_device_adapter_does_not_discard_engine_metrics():
    rm = resource_map()
    observe(rm, "job", rank(rank_id="r"))
    frozen = snapshot(rm=rm)
    reader = Mock()
    state = TimeSeries(
        {"tandemn_job_id": "job", "tandemn_rank_id": "r"},
        np.array([END.timestamp()]),
        np.array([0.0]),
    )
    reader.query_range.side_effect = lambda query, **_: QueryResult(
        (state,) if "vllm:generation_tokens_total" in query else ()
    )
    telemetry = FederatedTelemetry(plugins=load_plugins([VLLMAdapter(reader)]))
    observed = telemetry.collect_telemetry(snapshot=frozen, start=START, end=END)["job", "r"]
    assert observed.y["throughput_token_per_sec"].tolist() == [0]
    assert observed.warnings == ("No device adapter for 'dcgm'",)

    reader.query_range.side_effect = MetricQueryError("unavailable")
    with pytest.raises(MetricQueryError, match="unavailable"):
        telemetry.collect_telemetry(snapshot=frozen, start=START, end=END)


@pytest.mark.parametrize(
    "start,end", [(START, START), (END, START), (START.replace(tzinfo=None), END)]
)
def test_collection_rejects_invalid_windows(start, end):
    with pytest.raises(ValueError, match="positive, timezone-aware window"):
        FederatedTelemetry(plugins={}).collect_telemetry(snapshot=snapshot(), start=start, end=end)

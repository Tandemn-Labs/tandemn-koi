"""Translate vLLM Prometheus measurements into Koi's observed engine fields."""

import json
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path
from typing import ClassVar, cast

from src.core.telemetry_models import ObservedV, ObservedY
from src.system.infra.metrics.backends.prometheus import collect_measurements
from src.system.infra.metrics.base import MetricReader, RankKey, RankObservations


class VLLMAdapter:
    """Query and translate compatible vLLM ranks in one collection pass."""

    kind = "engine"
    name = "vllm"

    V_FIELDS: ClassVar[dict[str, str]] = {
        "running_requests": "live_batch_size",
        "waiting_requests": "depth_req_q",
        "kv_cache_usage_fraction": "kv_cache_util",
        "prefix_cache_hit_fraction": "kvcache_hit_rate",
        "prompt_tokens_per_request": "input_length_observed",
        "generated_tokens_per_request": "output_length_observed",
        # TODO (hetarth): check whether request observations per second are a good proxy for engine iterations per second
        "prefill_observations_per_second": "prefill_iteration_counts_per_second",
        "decode_observations_per_second": "decode_itr_counts_per_second",
        "prefill_decode_time_ratio": "pd_inbalance",
    }
    Y_FIELDS: ClassVar[dict[str, tuple[str, float]]] = {
        "ttft_p99_seconds": ("p99_ttft_ms", 1000.0),
        "tpot_p99_seconds": ("p99_tpot_ms", 1000.0),
        "generated_output_tokens_per_second": ("throughput_token_per_sec", 1.0),
    }

    def __init__(self, reader: MetricReader) -> None:
        self.reader = reader
        # TODO: Generate PromQL/OTel queries here instead of loading a static profile.
        profile = json.loads(
            (Path(__file__).resolve().parents[1] / "profiles/vllm_promql.json").read_text()
        )
        # TODO (hetarth): num_kv_blocks_mean was a legacy field that we tracked -
        # not a part of the DAG, not sure if needed ahead or not
        self.queries = {
            name: profile["queries"][name]["expression"]
            for name in (*self.V_FIELDS, *self.Y_FIELDS)
        }

    def collect(
        self,
        ranks: Iterable[RankKey],
        *,
        cluster_id: str,
        start: datetime,
        end: datetime,
        step_seconds: int = 10,
    ) -> dict[tuple[str, str], RankObservations]:
        """Fill observed V/Y, preserving sample times, missing fields, and zeros."""
        measurements, warnings, infos, partial_queries = collect_measurements(
            self.reader,
            ranks,
            self.queries,
            cluster_id=cluster_id,
            start=start,
            end=end,
            step_seconds=step_seconds,
        )
        outputs = {}
        field_names = {
            **self.V_FIELDS,
            **{name: field for name, (field, _) in self.Y_FIELDS.items()},
        }
        for key, samples in measurements.items():
            output = RankObservations(
                warnings=warnings,
                infos=infos,
                partial_fields={field_names[name] for name in partial_queries},
            )
            output.v = cast(
                ObservedV,
                {
                    field: samples[name].values
                    for name, field in self.V_FIELDS.items()
                    if name in samples
                },
            )
            output.y = cast(
                ObservedY,
                {
                    field: samples[name].values * scale
                    for name, (field, scale) in self.Y_FIELDS.items()
                    if name in samples
                },
            )
            for name, field in self.V_FIELDS.items():
                if name in samples:
                    output.timestamps[field] = samples[name].timestamps
            for name, (field, _) in self.Y_FIELDS.items():
                if name in samples:
                    output.timestamps[field] = samples[name].timestamps

            outputs[key] = output
        return outputs

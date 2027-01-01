"""Read numeric time series and run cluster-scoped rank queries in Prometheus.

``PrometheusReader`` handles HTTP and validates range-query responses.
``collect_measurements`` builds the rank-scoped queries used by metric adapters.
Adapters remain responsible for translating the results into Koi observations.
"""

import json
import re
import urllib.parse
import urllib.request
from collections import defaultdict
from collections.abc import Iterable, Mapping
from datetime import datetime
from math import isfinite
from typing import Any

import numpy as np
from src.system.infra.metrics.base import (
    MetricQueryError,
    MetricReader,
    QueryResult,
    RankKey,
    TimeSeries,
)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Reject redirects so bearer credentials stay at the configured endpoint."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        """Tell urllib not to issue a follow-up request."""
        return None


class PrometheusReader:
    """Fetch numeric time series through Prometheus's range-query API.

    The reader executes the PromQL it receives without adding label filters or
    interpreting metric names. It handles authentication and transport, then
    returns validated samples, labels, and server messages as a ``QueryResult``.
    """

    def __init__(
        self,
        base_url: str,
        *,
        timeout_seconds: float = 10.0,
        bearer_token: str | None = None,
        opener=None,
    ) -> None:
        """Configure the reader without making a network request.

        Args:
            base_url: Prometheus HTTP(S) base URL, optionally with a path prefix.
                Do not include credentials, query parameters, or a fragment.
            timeout_seconds: Positive, finite timeout passed to the HTTP opener.
            bearer_token: Optional nonempty, single-line token sent in the
                Authorization header.
            opener: Optional callable that accepts a request and a timeout and
                returns a response context manager. The default rejects redirects.

        Raises:
            ValueError: If the URL, timeout, or token is invalid.
        """
        url = urllib.parse.urlsplit(base_url)
        if url.scheme not in {"http", "https"} or not url.netloc:
            raise ValueError("metrics URL must be an HTTP or HTTPS URL")
        if url.username is not None or url.password is not None:
            raise ValueError("metrics URL must not contain credentials; use bearer_token")
        if url.query or url.fragment:
            raise ValueError("metrics URL must not contain query parameters or a fragment")
        if (
            isinstance(timeout_seconds, bool)
            or not isfinite(timeout_seconds)
            or timeout_seconds <= 0
        ):
            raise ValueError("timeout_seconds must be a positive finite number")
        if bearer_token is not None and (
            not isinstance(bearer_token, str)
            or not bearer_token
            or "\r" in bearer_token
            or "\n" in bearer_token
        ):
            raise ValueError("bearer_token must be a nonempty single-line string")
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.bearer_token = bearer_token
        self.opener = opener or urllib.request.build_opener(_NoRedirect()).open

    def query_range(
        self,
        query: str,
        *,
        start: datetime,
        end: datetime,
        step_seconds: int = 10,
    ) -> QueryResult:
        """Evaluate PromQL at regular intervals via ``POST /api/v1/query_range``.

        Both bounds are floored to milliseconds before sending the request so
        Prometheus cannot round a bound forward. The query can include the start
        evaluation; callers needing ``(start, end]`` must filter against the
        original bounds. The step controls evaluation spacing, not scrape cadence.

        Args:
            query: PromQL expression expected to return numeric samples.
            start: Timezone-aware start of the query range.
            end: Timezone-aware end of the range, at or after ``start``.
            step_seconds: Positive integer number of seconds between evaluations.

        Returns:
            A ``QueryResult`` with aligned Unix timestamps and numeric values,
            plus warnings and informational messages. A successful query can
            return no series; a failed query raises instead.

        Raises:
            ValueError: If the query is blank, the bounds are naive or reversed,
                or the step is not a positive integer.
            MetricQueryError: If the request fails or the response is invalid or
                unsupported.
        """

        if not query.strip():
            raise ValueError("query must not be empty")
        if start.utcoffset() is None or end.utcoffset() is None:
            raise ValueError("query times must include a time zone")
        if end < start:
            raise ValueError("query end must not precede start")
        if isinstance(step_seconds, bool) or not isinstance(step_seconds, int) or step_seconds <= 0:
            raise ValueError("step_seconds must be a positive integer")
        # Prometheus rounds to milliseconds. Floor first so it cannot round a boundary forward.
        start_ts = start.replace(microsecond=start.microsecond // 1000 * 1000).timestamp()
        end_ts = end.replace(microsecond=end.microsecond // 1000 * 1000).timestamp()
        data = urllib.parse.urlencode(
            {
                "query": query,
                "start": start_ts,
                "end": end_ts,
                "step": step_seconds,
            }
        ).encode()
        headers = {"Content-Type": "application/x-www-form-urlencoded"}
        if self.bearer_token is not None:
            headers["Authorization"] = f"Bearer {self.bearer_token}"
        request = urllib.request.Request(
            f"{self.base_url}/api/v1/query_range", data=data, headers=headers, method="POST"
        )
        # the url above is coming from the prometheus documentation
        # https://prometheus.io/docs/prometheus/latest/querying/api/#range-queries
        try:
            with self.opener(request, timeout=self.timeout_seconds) as response:
                payload = json.load(response)
        except (OSError, ValueError) as error:
            raise MetricQueryError(f"Prometheus request failed: {error}") from error
        return _parse_matrix(payload, start_ts, end_ts)


# TODO (hetarth): Properly Document this
def collect_measurements(
    reader: MetricReader,
    ranks: Iterable[RankKey],
    queries: Mapping[str, str],
    *,
    cluster_id: str,
    start: datetime,
    end: datetime,
    step_seconds: int,
) -> tuple[dict[RankKey, dict[str, TimeSeries]], tuple[str, ...], tuple[str, ...], set[str]]:
    """Run one range query per measurement for a batch of ranks in one cluster.

    Each expression is scoped to the requested cluster and one job at a time.
    Multiple ranks within that job use an escaped regex that matches only the
    requested IDs. The per-job expressions are joined with PromQL ``or``. This
    preserves exact job/rank pairs and filters out stale series from other
    clusters before aggregation, even though the result drops the cluster label.

    Args:
        reader: Backend used to execute the rendered PromQL expressions.
        ranks: Requested ``(job_id, rank_id)`` pairs from the frozen Resource Map.
        queries: Measurement names mapped to PromQL templates. Include
            ``__KOI_RANK_FILTER__`` inside every raw metric selector that feeds
            the rank aggregate. Those series must carry ``tandemn_cluster_id``,
            ``tandemn_job_id``, and ``tandemn_rank_id`` matching the Resource Map.
        cluster_id: Cluster shared by all requested ranks.
        start: Timezone-aware range start passed to the reader.
        end: Timezone-aware range end passed to the reader.
        step_seconds: Evaluation interval in seconds passed to the reader.

    Returns:
        Measurements, warnings, infos, and names of potentially partial queries.
        Measurements map each requested rank to its available named series. Missing series leave the
        measurement absent; a rank with no samples has an empty mapping. Samples
        with a value of zero are retained. Messages are prefixed with
        the measurement name. Query warnings mark a whole measurement as
        potentially partial; dropped non-finite points are reported separately
        and do not mark other samples as partial. An empty rank batch returns
        empty results without querying the reader.

    Raises:
        ValueError: If an ID is empty, a rank is duplicated, a template lacks the
            filter marker, or the reader rejects the query arguments.
        MetricQueryError: If a query fails or returns an unexpected job/rank
            pair, invalid result labels, or duplicate measurements for a rank.
    """
    # TODO (hetarth): code smells, ensure the labels are programattic
    # so tandemn_job_id can be changed to something else
    measurements: dict[tuple[str, str], dict[str, TimeSeries]] = {}
    ranks_by_job: dict[str, list[str]] = defaultdict(list)
    for key in ranks:
        job_id, rank_id = key
        if not all((cluster_id, job_id, rank_id)):
            raise ValueError("cluster, job, and rank IDs must not be empty")
        if key in measurements:
            raise ValueError(f"duplicate job/rank {key!r}")
        measurements[key] = {}
        ranks_by_job[job_id].append(rank_id)
    if not measurements:
        return {}, (), (), set()

    selectors = []
    cluster_selector = "tandemn_cluster_id=" + json.dumps(cluster_id, ensure_ascii=False)
    for job_id, rank_ids in ranks_by_job.items():
        if len(rank_ids) == 1:
            rank_selector = "tandemn_rank_id=" + json.dumps(rank_ids[0], ensure_ascii=False)
        else:
            escaped = [re.sub(r"([\\.^$|?*+(){}\[\]])", r"\\\1", rank) for rank in rank_ids]
            rank_selector = "tandemn_rank_id=~" + json.dumps("|".join(escaped), ensure_ascii=False)
        job_selector = "tandemn_job_id=" + json.dumps(job_id, ensure_ascii=False)
        selectors.append(f"{cluster_selector},{job_selector},{rank_selector}")

    warnings: list[str] = []
    infos: list[str] = []
    partial_queries: set[str] = set()
    for name, expression in queries.items():
        if "__KOI_RANK_FILTER__" not in expression:
            raise ValueError(f"{name}: expression is missing __KOI_RANK_FILTER__")
        scoped = [expression.replace("__KOI_RANK_FILTER__", selector) for selector in selectors]
        query = scoped[0] if len(scoped) == 1 else " or ".join(f"({item})" for item in scoped)
        result = reader.query_range(query, start=start, end=end, step_seconds=step_seconds)
        if result.warnings:
            partial_queries.add(name)
        warnings.extend(
            f"{name}: {message}" for message in (*result.warnings, *result.sample_warnings)
        )
        infos.extend(f"{name}: {message}" for message in result.infos)
        for series in result.series:
            if set(series.labels) != {"tandemn_job_id", "tandemn_rank_id"}:
                raise MetricQueryError(
                    f"{name}: expected only tandemn_job_id and tandemn_rank_id labels"
                )
            key = (series.labels["tandemn_job_id"], series.labels["tandemn_rank_id"])
            if key not in measurements:
                raise MetricQueryError(f"{name}: unexpected job/rank {key!r}")
            if name in measurements[key]:
                raise MetricQueryError(f"{name}: duplicate series for job/rank {key!r}")
            if len(series.values):
                measurements[key][name] = series
    return measurements, tuple(warnings), tuple(infos), partial_queries


def _parse_matrix(payload: Any, start: float, end: float) -> QueryResult:
    """Decode a successful Prometheus matrix response into aligned sample arrays.

    Preserve the original series labels and server messages. Drop non-finite
    samples with a warning, and omit series with no remaining samples. The
    remaining timestamps must be strictly increasing within the query bounds.

    Args:
        payload: Decoded JSON response.
        start: Inclusive lower query bound in Unix seconds.
        end: Inclusive upper query bound in Unix seconds.

    Returns:
        Numeric series, warnings, and informational messages.

    Raises:
        MetricQueryError: If the response signals failure, is malformed, contains
            raw histogram samples, or contains unordered or out-of-range times.
    """
    if not isinstance(payload, dict) or payload.get("status") != "success":
        reason = (
            payload.get("error", "invalid response")
            if isinstance(payload, dict)
            else "invalid response"
        )
        raise MetricQueryError(f"Prometheus query failed: {reason}")
    data = payload.get("data")
    if (
        not isinstance(data, dict)
        or data.get("resultType") != "matrix"
        or not isinstance(data.get("result"), list)
    ):
        raise MetricQueryError("Prometheus returned an invalid matrix")
    warnings = _messages(payload, "warnings")
    infos = _messages(payload, "infos")
    sample_warnings = []
    series = []
    for result in data["result"]:
        if not isinstance(result, dict):
            raise MetricQueryError("Prometheus returned an invalid series")
        if result.get("histograms"):
            raise MetricQueryError("raw histogram samples are unsupported; query a numeric result")
        labels = result.get("metric")
        values = result.get("values")
        if (
            not isinstance(labels, dict)
            or any(
                not isinstance(key, str) or not isinstance(value, str)
                for key, value in labels.items()
            )
            or not isinstance(values, list)
        ):
            raise MetricQueryError("Prometheus returned an invalid series")
        if not values:
            continue
        try:
            if any(
                not isinstance(point, list | tuple)
                or len(point) != 2
                or any(isinstance(value, bool) for value in point)
                for point in values
            ):
                raise ValueError
            samples = np.asarray([[float(value) for value in point] for point in values])
        except (TypeError, ValueError, OverflowError) as error:
            raise MetricQueryError("Prometheus returned invalid numeric samples") from error
        finite = np.isfinite(samples).all(axis=1)
        dropped = int((~finite).sum())
        if dropped:
            sample_warnings.append(f"Dropped {dropped} non-finite samples from a series")
            samples = samples[finite]
        if not len(samples):
            continue
        timestamps = samples[:, 0]
        if (
            np.any(timestamps < start)
            or np.any(timestamps > end)
            or np.any(np.diff(timestamps) <= 0)
        ):
            raise MetricQueryError(
                "Prometheus sample times must be ordered within the query window"
            )
        series.append(TimeSeries(dict(labels), timestamps, samples[:, 1]))
    return QueryResult(tuple(series), warnings, infos, tuple(sample_warnings))


def _messages(payload: dict[str, Any], name: str) -> tuple[str, ...]:
    """Read an optional warning or info list, rejecting non-string entries."""
    values = payload.get(name, [])
    if not isinstance(values, list) or any(not isinstance(value, str) for value in values):
        raise MetricQueryError("Prometheus warnings and infos must be lists of strings")
    return tuple(values)

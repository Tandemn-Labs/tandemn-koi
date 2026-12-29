"""Append-only rank evidence in Koi's PostgreSQL database."""

from collections.abc import Iterator, Sequence
from dataclasses import asdict
from datetime import UTC, datetime

import numpy as np
from psycopg import Connection, sql
from psycopg.rows import DictRow
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool
from src.agent.learning.slow_loop import SlowState
from src.agent.validation.cusum import CusumResult
from src.agent.validation.icp import ICPResult
from src.agent.validation.quadrants import Quadrant
from src.core.models import EnvLabel, EvidenceMetric, EvidenceRow


def inclusive_lookback_bounds(upper_tick: int, prior_ticks: int) -> tuple[int, int]:
    """Return the current tick plus the requested number of prior ticks."""
    return max(0, upper_tick - prior_ticks), upper_tick


def _encode(row: EvidenceRow) -> tuple:
    def observations(series: dict[str, EvidenceMetric]) -> Jsonb | None:
        return Jsonb({name: asdict(metric) for name, metric in series.items()}) if series else None

    return (
        *row.key,
        list(row.evidence_env_label),
        row.job_status,
        row.rank_status,
        Jsonb(row.x_snapshot),
        Jsonb(row.v_predicted),
        Jsonb(row.y_predicted),
        observations(row.v_observed),
        observations(row.y_observed),
        Jsonb(row.prediction_lineage),
        row.mechanism_ids,
        row.mechanism_id,
        Jsonb(
            {
                mid: [value.value if value is not None else None for value in pair]
                for mid, pair in row.cusum_per_mechanism.items()
            }
        ),
        Jsonb(
            {
                mid: q.value if q is not None else None
                for mid, q in row.q_label_per_mechanism.items()
            }
        ),
        Jsonb({edge: result.value for edge, result in row.icp_result_per_edge.items()}),
        row.reasoning,
        row.j_realized,
    )


def _decode(record: dict) -> EvidenceRow:
    record["evidence_env_label"] = tuple(record["evidence_env_label"])
    for field in ("v_observed", "y_observed"):
        record[field] = {
            name: EvidenceMetric(**series) for name, series in (record[field] or {}).items()
        }
    record["cusum_per_mechanism"] = {
        mid: tuple(CusumResult(value) if value is not None else None for value in pair)
        for mid, pair in record["cusum_per_mechanism"].items()
    }
    record["q_label_per_mechanism"] = {
        mid: Quadrant(q) if q is not None else None
        for mid, q in record["q_label_per_mechanism"].items()
    }
    record["icp_result_per_edge"] = {
        edge: ICPResult(result) for edge, result in record["icp_result_per_edge"].items()
    }
    return EvidenceRow(**record)


class EvidenceService:
    def __init__(self, pool: ConnectionPool[Connection[DictRow]]):
        self._pool = pool

    def get_fleet_settings(self, tick: int | None = None) -> SlowState | None:
        """Read one exact tick, or the latest completed tick at startup."""
        with self._pool.connection() as conn:
            row = conn.execute(
                """
                SELECT tick, lambda_t AS lambda_swit, beta_t, b_t AS "B_t",
                       epsilon_dro, z_star AS z_star_t
                FROM slow_state_fleet WHERE (%s::integer IS NULL OR tick = %s::integer)
                ORDER BY tick DESC LIMIT 1
                """,
                (tick, tick),
            ).fetchone()
        return SlowState(**row) if row is not None else None

    def save_fleet_settings(self, conn: Connection, state: SlowState) -> None:
        """Insert the S3 completion row on the confidence transaction."""
        conn.execute(
            "INSERT INTO slow_state_fleet (tick, lambda_t, beta_t, b_t, epsilon_dro, z_star) "
            "VALUES (%s, %s, %s, %s, %s, %s)",
            (
                state.tick,
                state.lambda_swit,
                state.beta_t,
                state.B_t,
                state.epsilon_dro,
                Jsonb(state.z_star_t),
            ),
        )

    def last_fit_tick(self, cadence: int) -> int | None:
        """A completed S3 on the fixed fit schedule also completed the fit."""
        if cadence <= 0:
            return None
        with self._pool.connection() as conn:
            row = conn.execute(
                "SELECT max(tick) AS tick FROM slow_state_fleet WHERE tick > 0 AND mod(tick, %s) = 0",
                (cadence,),
            ).fetchone()
        assert row is not None
        return row["tick"]

    def write_tick(self, rows: Sequence[EvidenceRow]) -> None:
        """Commit the whole S2 batch or raise without saving any of it."""
        if not rows:
            return
        if any(row.tick != rows[0].tick for row in rows):
            raise ValueError("an evidence batch must belong to one tick")
        with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cursor:
            cursor.executemany(
                """INSERT INTO master_table (
                    tick, job_id, rank_id, evidence_env_label, job_status, rank_status,
                    x_snapshot, v_predicted, y_predicted, v_observed, y_observed,
                    prediction_lineage, mechanisms, mechanism_id, cusum_per_mechanism,
                    q_label_per_mechanism, icp_result_per_edge, reasoning, j_realized
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
                map(_encode, rows),
            )

    def _rows(
        self,
        where: sql.Composable,
        params: tuple,
        *,
        limit: int | None = None,
        by_time: bool = False,
    ) -> list[EvidenceRow]:
        # Select the latest matching rows, then hand them back in chronological order.
        order = sql.SQL("created_at DESC, ") if by_time else sql.SQL("")
        query = sql.SQL("""
            SELECT tick, job_id, rank_id, evidence_env_label, job_status, rank_status,
                   x_snapshot, v_predicted, y_predicted, v_observed, y_observed,
                   prediction_lineage, mechanisms AS mechanism_ids, mechanism_id,
                   cusum_per_mechanism, q_label_per_mechanism, icp_result_per_edge,
                   reasoning, j_realized, created_at
            FROM master_table WHERE {}
            ORDER BY {}tick DESC, job_id DESC, rank_id DESC LIMIT %s
        """).format(where, order)
        with self._pool.connection() as conn:
            records = conn.execute(
                query, (*params, None if limit is None else max(0, limit))
            ).fetchall()
        return [_decode(record) for record in reversed(records)]

    def current_tick(self) -> int:
        with self._pool.connection() as conn:
            row = conn.execute("SELECT COALESCE(MAX(tick), 0) AS tick FROM plans").fetchone()
        assert row is not None
        return row["tick"]

    def get_rows_in_window(self, window: tuple[int, int]) -> list[EvidenceRow]:
        return self._rows(sql.SQL("tick BETWEEN %s AND %s"), window)

    def get_rows_for_job(
        self, job_id: str, *, limit: int | None = None, measured_only: bool = False
    ) -> list[EvidenceRow]:
        where: sql.Composable = sql.SQL("job_id = %s")
        if measured_only:
            where += sql.SQL(" AND (v_observed IS NOT NULL OR y_observed IS NOT NULL)")
        return self._rows(where, (job_id,), limit=limit)

    def get_rows_for_job_at_tick(self, job_id: str, tick: int) -> list[EvidenceRow]:
        return self._rows(sql.SQL("job_id = %s AND tick = %s"), (job_id, tick))

    def get_recent_outcome_rows(self, limit: int) -> list[EvidenceRow]:
        return self._rows(sql.SQL("y_observed IS NOT NULL"), (), limit=limit)

    def retrieve_similar_rows(self, job_features: dict, top_k: int = 200) -> list[EvidenceRow]:
        workload_type = (
            job_features.get("workload_type")
            or job_features.get("type")
            or job_features.get("kind")
        )
        if workload_type is None:
            return self.get_recent_outcome_rows(top_k)
        return self._rows(
            sql.SQL(
                "y_observed IS NOT NULL AND lower(COALESCE(x_snapshot->>'workload_type', x_snapshot->>'type')) = %s"
            ),
            (str(workload_type).lower(),),
            limit=top_k,
        )

    def get_rows_available_before(
        self, timestamp_utc: float, limit: int = 1000
    ) -> list[EvidenceRow]:
        return self._rows(
            sql.SQL("created_at < %s AND (v_observed IS NOT NULL OR y_observed IS NOT NULL)"),
            (datetime.fromtimestamp(timestamp_utc, UTC),),
            limit=limit,
            by_time=True,
        )

    def get_planning_rows(self, tick: int, cutoff: float, limit: int) -> list[EvidenceRow]:
        """Pin one bounded S4 view including failures and status-only observations."""
        return self._rows(
            sql.SQL("tick <= %s AND created_at < %s"),
            (tick, datetime.fromtimestamp(cutoff, UTC)),
            limit=limit,
            by_time=True,
        )

    def get_rows_for_edge(
        self, edge_id: str, *, before_tick: int | None = None
    ) -> list[EvidenceRow]:
        where = sql.SQL("icp_result_per_edge ? %s")
        if before_tick is not None:
            return self._rows(where + sql.SQL(" AND tick < %s"), (edge_id, before_tick))
        return self._rows(where, (edge_id,))

    def envs_for_edge(self, edge_id: str) -> set[EnvLabel]:
        with self._pool.connection() as conn:
            return {
                tuple(row["evidence_env_label"])
                for row in conn.execute(
                    "SELECT DISTINCT evidence_env_label FROM master_table WHERE icp_result_per_edge ? %s",
                    (edge_id,),
                )
            }

    def count_mechanism_failures(self, mechanism_id: str, env: EnvLabel, after_tick: int) -> int:
        with self._pool.connection() as conn:
            row = conn.execute(
                """SELECT count(*) AS count FROM (
                       SELECT 1 FROM master_table
                       WHERE tick > %s AND evidence_env_label = %s
                         AND q_label_per_mechanism ->> %s IN ('Q3', 'Q4')
                       LIMIT 200
                   ) AS failures""",
                (after_tick, list(env), mechanism_id),
            ).fetchone()
        assert row is not None
        return row["count"]

    def iter_decided_per_mechanism(
        self, window: int, tick: int | None = None
    ) -> Iterator[tuple[EvidenceRow, str, Quadrant]]:
        bounds = inclusive_lookback_bounds(self.current_tick() if tick is None else tick, window)
        for row in self._rows(
            sql.SQL("tick BETWEEN %s AND %s AND q_label_per_mechanism <> '{}'"), bounds
        ):
            for mid, q in row.q_label_per_mechanism.items():
                if q is not None:
                    yield row, mid, q

    def get_residual_history_per_v(self, v_name: str, window: int, *, tick: int) -> np.ndarray:
        rows = self._rows(
            sql.SQL("tick BETWEEN %s AND %s AND v_observed -> %s @> '{\"compared\": true}'"),
            (*inclusive_lookback_bounds(tick, window), v_name),
        )
        chunks = [row.residuals_per_v[v_name] for row in rows]
        return np.concatenate(chunks) if chunks else np.array([], dtype=float)

    # TODO (hetarth): used for restart protection - revisit after migration is done
    def completed_y_history(self, tick: int, limit: int) -> dict[str, list[float]]:
        """Return the latest eligible rank-average errors per metric, oldest first."""
        history: dict[str, list[float]] = {}
        with self._pool.connection() as conn:
            rows = conn.execute(
                """
                SELECT metric, values, prediction FROM (
                    SELECT metric, series->'values' AS values, m.y_predicted->metric AS prediction,
                           row_number() OVER (PARTITION BY metric ORDER BY m.tick DESC,
                               m.job_id COLLATE "C" DESC, m.rank_id COLLATE "C" DESC) AS recency
                    FROM master_table AS m JOIN slow_state_fleet AS s USING (tick)
                    CROSS JOIN LATERAL jsonb_each(m.y_observed) AS observation(metric, series)
                    WHERE m.tick <= %s AND series @> '{"compared": true}'
                ) AS residuals WHERE recency <= %s ORDER BY metric, recency DESC
                """,
                (tick, limit),
            )
            for row in rows:
                error = float(np.mean(row["values"])) - float(np.mean(row["prediction"]))
                history.setdefault(row["metric"], []).append(error)
        return history

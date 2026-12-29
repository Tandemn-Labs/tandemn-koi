"""Install Koi's bundled example catalogs into a migrated database."""

import csv
import json
import logging
from pathlib import Path

import psycopg
from psycopg import sql
from psycopg.types.json import Jsonb

log = logging.getLogger("koi.seed_catalogs")
CATALOG_DIR = Path(__file__).resolve().parents[3] / "examples" / "catalogs"


def seed_catalogs(database_url: str) -> None:
    """Insert missing rows in one transaction, preserving existing entries."""
    counts = {}
    with psycopg.connect(database_url) as conn, conn.cursor() as cur:
        for table in ("model_architecture", "job_engine_defaults"):
            with (CATALOG_DIR / f"{table}.csv").open(encoding="utf-8", newline="") as stream:
                rows = csv.reader(stream, strict=True)
                columns = next(rows)
                insert = sql.SQL("INSERT INTO {} ({}) VALUES ({}) ON CONFLICT DO NOTHING").format(
                    sql.Identifier(table),
                    sql.SQL(", ").join(map(sql.Identifier, columns)),
                    sql.SQL(", ").join([sql.Placeholder()] * len(columns)),
                )
                cur.executemany(insert, (tuple(value or None for value in row) for row in rows))
                counts[table] = cur.rowcount

        counts["hardware_catalog"] = 0
        for cloud in ("aws", "gcp"):
            path = CATALOG_DIR / "hardware" / f"{cloud}.json"
            cur.execute(
                "INSERT INTO hardware_catalog (cloud_name, catalog) VALUES (%s, %s) "
                "ON CONFLICT DO NOTHING",
                (cloud, Jsonb(json.loads(path.read_text(encoding="utf-8")))),
            )
            counts["hardware_catalog"] += cur.rowcount

    log.info("Inserted example catalog rows: %s", counts)

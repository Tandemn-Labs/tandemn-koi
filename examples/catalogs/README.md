# Default catalogs

These models and hardware catalogs are adapted from our paper's benchmark CSVs
(https://arxiv.org/abs/2610.24355). Koi's database migration installs the defaults
once. Koi does not read these files at runtime.

- `model_architecture.csv`: 14 benchmark models. Blank CSV values become SQL
  `NULL`.
- `job_engine_defaults.csv`: vLLM `0.33.0` defaults for the 14 text-generation
  models, matching the default NVIDIA Dynamo operator profile's version.
  Sequence and batch token limits retain the source's per-GPU overrides for
  included GPU types. `block_size` and `kv_cache_dtype` are uniform JSON scalars.
- `hardware/`: GPU metadata for selected AWS and GCP regions and instance types.
  Join them using the resource map's provider, region, instance type, and GPU
  name. Use the SKU-specific GPU name (e.g. `A100-80GB`) for per-GPU overrides.
  The catalog does not supply live capacity, prices, or fabric topology.

Set `DATABASE_URL` to a dedicated test database. From a Koi checkout with
`dbmate` on `PATH`:

```bash
.venv/bin/python -m src.service --migrate
```

From the image, using a Docker network that can reach PostgreSQL:

```bash
docker build -t koi:local .
docker run --rm --network "$KOI_NETWORK" -e DATABASE_URL koi:local --migrate
```

## Changing the defaults

Right now the changing defaults function is still a dev-facing tool.
In the following released we would support TDCP users to update the catalog
as TDCP is running directly on K8s, so there is no downtime.

Edit the CSV or JSON sources in this directory, then render SQL for review:

```bash
python scripts/render_catalog_migration.py > /tmp/koi-catalog-seed.sql
```

Put release changes in a **new** timestamped file under `db/migrations/`; do not
regenerate an applied migration. The renderer only inserts missing rows. To ship
a changed value for an existing key, include an explicit update in the new
migration and review how it should treat operator edits.

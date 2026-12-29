# Example catalogs

For quickly getting started we have added some example models and hardware catalogs
adapted from our paper's benchmark CSVs - https://arxiv.org/abs/2610.24355.
These files are bundled in the Koi image so you can directly seed them in TDCP's Postgres

- `model_architecture.csv`: 16 benchmark models. Blank CSV values become SQL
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
.venv/bin/python -m src.service --seed-catalogs
```

From the image, using a Docker network that can reach PostgreSQL:

```bash
docker build -t koi:local .
docker run --rm --network "$KOI_NETWORK" -e DATABASE_URL koi:local --migrate
docker run --rm --network "$KOI_NETWORK" -e DATABASE_URL koi:local --seed-catalogs
```

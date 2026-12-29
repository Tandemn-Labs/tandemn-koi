# Example catalogs

For local trials and integration tests, adapted from the benchmark CSVs and
AWS/GCP hardware snapshots in `tandemn-sim/benchmarks` at revision
`cf1b0c0ef8454387ea0167f87d0caadf75fe9436`. These files are bundled in the Koi
image; seeding does not require another checkout or any cloud credentials.

- `model_architecture.csv`: 16 benchmark models. Blank CSV values become SQL
  `NULL`.
- `job_engine_defaults.csv`: vLLM `0.33.0` defaults for the 14 text-generation
  models, matching the default NVIDIA Dynamo operator profile's version.
  The embedding and reranker models are architecture records only. Sequence and
  batch token limits retain the source's per-GPU overrides for included GPU
  types. `block_size` and `kv_cache_dtype` are uniform JSON scalars. Legacy
  engine flags that cannot be exported to a ClusterPlan were omitted.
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

Seeding is opt-in and transactional. It only inserts missing rows; existing
rows are preserved, including the entire hardware record for an existing
provider. The fixtures are not a complete hardware inventory or a guarantee of
predictor coverage, GPU fit, or runtime compatibility. Start with an online
`Qwen/Qwen2.5-7B-Instruct` job and a matching H100 SKU.

# Live resource-map integration follow-ups

## Current planning contract

- S0 explicitly acquires one TDCP `GlobalResourceMap` and one repeatable-read
  PostgreSQL input snapshot. Repeated acquisition in the same tick reuses them.
  RPC errors propagate; stale maps are used as supplied. No other planning path
  fetches resource data or mutates observed allocations.
- One planner covers all clusters and jobs. Physical targets are
  `(cluster_id, pool_id, node_type_id)`; tool dictionary keys JSON-encode that
  tuple. Evidence environment labels are derived facts, not resource addresses.
- Each rank commits `max_chains × pipeline_parallelism` pods requesting
  `tensor_parallelism` accelerators each. Bound allocations stay fixed;
  outstanding commitments precede proposals. Packing is largest-first,
  fullest-fitting-node, with deterministic ties.
- SWAP replaces only its job's commitment. Joint selection charges positive
  per-target deltas and verifies pod fitting; another job cannot spend released
  capacity until a later tick. Existing primary scores and selection tiers remain;
  ties prefer more simulated schedulable GPUs remaining, not fewer occupied nodes.
- Budgets are overlapping per-job proposal limits. The shared envelope keeps
  the historical `allowed_envs`, `denied_envs`, `env_budget`, and `hard_quota`
  names, whose keys now identify explicit targets. There is no user lookup.
- `RankPlanningView` owns `placement`, RM `resource_state`, and separate
  `planning` metadata. Placement has named launch and routing fields; its SQL
  loader accepts matching Placement fields, with `min_chains` / `max_chains`
  named identically in SQL. Proposed ranks serialize as
  `{"placement": {...}, "planning": {...}}`; observation is never accepted in a plan.

## Resource-map service and process wiring

- Implement/operate the TDCP resource-map service separately. Koi imports the
  generated TDCP protobuf messages and RPC stubs.
- Inject a configured RPC client through `build_runner(..., resource_map_stub=...)`.
  Client construction, endpoint configuration, and transport lifecycle remain a
  follow-up; `runner.py` does not construct a channel.

## Partial cluster loss

- Deferred by agreement: assume a job's clusters are not missing from its RM
  job view. Define missing-cluster semantics before introducing partial maps or
  inferring job completion from incomplete observations.

## Telemetry / metric adapters

- The snapshot now exposes `active_jobs()` / `pending_jobs()` as `JobPlanningView`
  objects and `JobPlanningView.active_ranks()` as `RankPlanningView` objects.
  `_job_summary()`, summary dictionaries, and serialized `current_ladder()` were
  removed. `StoreTelemetry` and the metrics context builder still consume their
  legacy summary API and must migrate before end-to-end observation works with
  this snapshot. No production compatibility projection is retained.
- Replace legacy Store metric queries and user-scoped wiring with the global
  schema. No planning or capacity calculation depends on telemetry liveness.
- Resolve actual RM chain IDs. `StoreTelemetry` still derives IDs from metric
  indexes using `chain_id_for_rank`; arbitrary operator chain IDs need a new
  adapter contract. Read explicitly reported chains from
  `rank_view.resource_state.chains`; never invent chains up to the maximum.
- Align observed-chain coverage and metric sample completeness with RM lifecycle
  phases. Missing samples cannot release allocations or autoscaling commitments.

## Evidence and status persistence (next PR)

- S2 currently reconciles Jobs statuses from the frozen map. Add one
  `master_table` row per reported rank, including pending/failed ranks with no
  telemetry. S3 must learn only from rows containing actual evidence.
- Migrate `EvidenceRow`/`EvidenceService` to the new schema. In-memory planning
  metadata already lives in `RankPlanningMetadata`; matching prediction records
  restore it at S0. `rank_traffic_share` remains deployment intent, with its current
  in-memory restoration until routing persistence is addressed separately.
- Persist RM failure reasons, not only `rank_status`, for cross-process failure
  history. Current deterministic dead-shape annotations use the captured RM
  reason; older database status rows cannot reconstruct it.

## Executor integration

- Replace the legacy Store plan adapter and its user-scoped bootstrap with the
  global plan/placement persistence and TDCP deployment contract. The current
  adapter carries canonical nested Placement payloads, but the external executor
  must understand them before end-to-end rollout.
- Keep executor acknowledgements distinct from observed deployment completion.
  Reconciliation uses rank IDs and Placement identity, never live chain counts.

## Prediction and cost inputs

- Preserve `dp=max_chains` and per-chain `gpu_count=TP×PP`; never multiply both
  inputs by the maximum. Engine-internal RM data parallelism is a separate fact.
- Define billing attribution for shared nodes. The adapters currently pass the
  frozen `price_per_node_hour` into the existing instance-price cost interfaces;
  this PR does not reinterpret billing or change the cost model.
- Keep environment labels used by learning/EIG separate from physical target IDs.
  Catalog capture retains all engine-default rows; the planner keeps its vLLM
  preference, otherwise selects a sole engine or requires an explicit choice.

## Verification boundary

- New-schema database checks use a disposable local PostgreSQL container.
- The old Evidence Store database tests require their separate schema migration.
- Three prediction smoke failures reproduce on the pre-cutover commit:
  MI300 cross-vendor proxy expectations (two tests), and whether AIC capacity
  fallback returns base latency (one test). They are outside this resource PR.

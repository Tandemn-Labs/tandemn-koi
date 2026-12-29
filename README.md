# Tandemn Intelligence (Koi)

**Get more from the GPUs you already have.** Koi learns how models behave across GPU types and configurations, then plans the fleet as a whole across cloud providers and regions—putting fragmented and underused compute to work.

> **Tandemn Intelligence (Koi)** — a causal, self-calibrating planner for LLM inference fleets.
> *It places online and batch jobs on suitable available capacity, balancing throughput, cost, latency targets, and deadlines to serve more demand without expanding infrastructure.*
>
> **Tandemn sits above your inference stack; it complements rather than replaces it.** Koi plans fleet-wide placement and configuration; Tandemn-System applies validated plans while your existing serving/runtime stack continues to execute workloads. Examples of that stack include NVIDIA Dynamo, AIBrix, Ray Serve, and Kubernetes-based systems.

![Research paper](https://img.shields.io/badge/research-arXiv--2610.24355-1f6feb)
![Status](https://img.shields.io/badge/status-v0%20·%20moving%20fast-2ea043)
![Positioning](https://img.shields.io/badge/planning%20layer-above%20serving%20stacks-informational)
![Runs on](https://img.shields.io/badge/executes%20on-Ray%20%7C%20Dynamo%20%7C%20Kubernetes-028CF0)

### Published results


| SLO-honoring goodput | Effective capacity | Cost per token      |
| -------------------- | ------------------ | ------------------- |
| Up to **45% higher** | **2.4×**           | Up to **92% lower** |


---

> 📄 Read the [Koi research paper](https://arxiv.org/abs/2610.24355) for the design and evaluation, or Tandemn's [Koi overview](https://www.tandemn.com/blog/koi) for the broader product story.

---



## What is Tandemn?

Modern inference fleets span many clouds, regions, and GPU types across **reserved, on-demand, and spot** capacity. Yet the way each job actually runs — hardware, engine, parallelism, quantization — is still chosen **by hand**.

**Tandemn places those jobs into one logical cluster and adds the missing piece: the optimizer.**

Koi is that optimizer — a self-learning planner that, for every job:

1. **predicts** how each candidate configuration will behave,
2. **scores** it against per-job SLOs and cost,
3. **explores** its own uncertainty where it matters, and
4. **continually improves** with every single deployment.

**Koi plans; Tandemn-System executes.** Koi emits a validated, fleet-wide plan. **Tandemn-System** carries it out using execution environments such as **Ray, NVIDIA Dynamo, or Kubernetes**, while the selected serving stack continues to run the models across your available infrastructure.

---



## The problem we're solving

A real inference fleet looks like this:

- dozens to thousands of concurrent jobs, some online (latency SLOs), some batch (deadline SLOs);
- many tenants with different quotas, priorities, budgets, and data-isolation rules;
- heterogeneous hardware across clouds, regions, markets, GPU types, instance types, engines, and network topologies;
- volatile spot capacity, launch failures, chain deaths, and degraded replicas;
- and a constant pressure to hit SLOs at the lowest possible cost.

The hard part isn't picking a GPU for one model. It's **simultaneous cluster control under constraints** — moving tenant A's low-priority batch job off scarce H100s so tenant B's latency-critical job can meet its SLO, without thrashing the fleet.

Doing that by hand doesn't scale. Koi makes it a continuous, learned, auditable decision.

---



## How Koi thinks

Koi runs as a **deterministic control loop with a reasoning planner at its core**. The principle is strict:

> **The planner proposes. Deterministic code validates and executes.** The model never performs a side effect directly.

Every tick (default ~5 minutes, or on demand) walks a fixed spine, `S0 → S7`:

```
events / telemetry / scheduler signals
                │  (recorded as facts, never as reflex prompts)
        ┌───────▼─────────┐
        │  Runtime State  │   clusters · tenants · jobs · resource map · evidence
        └───────┬─────────┘
                │
 ┌──────────────▼──────────────────────────────────────────────┐
 │            S0 → S7  ·  Deterministic Tick Spine             │
 │                                                             │
 │  S1 OBSERVE  →  S2 VALIDATE  →  S3 LEARN (slow loop)        │
 │      →  S4 PLAN  (Koi reasoning planner, budget-first)      │
 │          →  S5 CHECK (C0–C7 validators)                     │
 │              →  S6 DEPLOY  →  S7 EXIT                       │
 └──────────────┬──────────────────────────────────────────────┘
                │  one validated, typed Plan
        ┌───────▼──────────┐
        │  Tandemn-System  │   applies the plan
        └───────┬──────────┘
                │ through
        ┌───────▼──────────┐
        │ Existing serving │   e.g. Dynamo · AIBrix
        │ and runtime stack│       Ray Serve · Kubernetes
        └──────────────────┘
```



### The planning loop: predict → score → explore → validate → learn

Koi is **causal** and **self-calibrating** by construction:

- **Predict.** A surrogate model predicts each candidate config's outcomes — TTFT, TPOT, throughput, cost — *before* anything is deployed.
- **Score.** A **Tchebycheff scalarization** collapses multi-objective trade-offs (per-job SLOs + cost) into a single, comparable score. A **distributionally-robust (DRO)** check keeps SLO promises honest under prediction uncertainty, and a **switch-cost** term discourages needless churn.
- **Explore.** **Expected Information Gain (EIG)** steers limited canary/exploration capacity toward the configs that will teach the planner the most — so uncertainty shrinks where it actually matters.
- **Validate.** A deterministic constraint hierarchy (`C0–C7`: tenant policy → resource capacity → physical feasibility → SLO chance → swap budget → admission → repair → side-effect gating) gates every plan.
- **Learn (self-calibrate).** After deployment, observed-vs-predicted trajectories flow through **CUSUM** (drift detection), **ICP** (per-edge conformal invariance), and a **four-quadrant** classifier. These update **Beta confidence** over a causal **mechanism graph** (decision variables → mediators → outcomes) and the slow-loop knobs — exploration weight, swap budget, DRO radius, objective weights. **Koi gets measurably better with every deployment.**

The reasoning core is a **budget-first** planner: it allocates tenant envelopes and per-job budgets *first*, then runs bounded per-job specialists *inside* those budgets. This is the deliberate anti-"split-brain" design — parallel reasoning without sub-agents fighting over scarce GPUs.

---



## Repository layout

This repo — **Tandemn Intelligence (Koi)** — is the fleet-wide planning layer above serving runtimes. **Tandemn-System** applies Koi's validated plans using execution environments such as **Ray, NVIDIA Dynamo, or Kubernetes**; the serving stack continues to run the models.

```
src/
  core/          data model · causal candidate graph · confidence · evidence · mechanism registry
  prediction/    production Direct AIC surrogate · Tchebycheff scalarization
  cost/          DRO chance constraints · switch cost
  exploration/   EIG (expected information gain)
  validation/    CUSUM · ICP · four-quadrant classifier · C0–C7 plan validator
  learning/      slow loop (self-calibration) · regret
  orchestrator/  S0–S7 deterministic tick spine
  agent/         root reasoning planner · bounded per-job specialists · tool registry
  infra/         resource map (clouds/regions/markets/GPUs) · telemetry
  bootstrap/     seed tables · initialization
```



## Running Koi

For a demo or test database, migrate and then optionally load the bundled
[example catalogs](examples/catalogs/README.md). Koi does not seed them on startup.

```bash
# Set DATABASE_URL to the target PostgreSQL database first.
.venv/bin/python -m src.service --migrate
.venv/bin/python -m src.service --seed-catalogs
```

Run the planning loop from this repo root:

```bash
DATABASE_URL='postgresql://...' \
KOI_RESOURCE_MAP_ADDRESS='resource-map:50051' \
KOI_PROMETHEUS_URL='https://metrics.example' \
OPENAI_API_KEY='...' \
.venv/bin/python -m src.orchestrator.runner \
  --ticks 0 \
  --tick-interval-sec 300 \
  --telemetry-step-sec 10 \
  --trace all \
  --rust-log warn
```

Use `--ticks 1` for one tick. `--tick-interval-sec` also sets the length of
the UTC telemetry window saved in `plans`. `--telemetry-step-sec` only sets
Prometheus evaluation spacing. Without `--tick`, numbering starts after the
last assigned window, even if that tick wrote no evidence. Explicitly selecting
an old tick reuses its saved bounds but does not make replay restart-safe.

The CLI connects to the TDCP gRPC Resource Map service over plaintext on a
trusted internal network. The metrics endpoint must already include vLLM,
SGLang, and DCGM series with `cluster_id`, `job_id`, and `rank_id` labels
matching the Resource Map. Set `KOI_PROMETHEUS_BEARER_TOKEN` if the endpoint
requires authentication. Koi writes fleet-wide rank evidence to `master_table`
using the same `DATABASE_URL` as its planning inputs.

The Resource Map Python bindings come from PyPI (`tandemn-resource-map`); no
local TDCP checkout is needed. Build the container with `docker build .`.
Running planning ticks requires a TDCP release that includes `NodeType.zone`;
the `0.0.1` wheel does not include that field yet.

Koi does not submit plans or update committed placements. GitOps delivery is
not wired yet.

Runner logs are written under `logs/koi/<run-id>/`:

- `runner.log`: process log and compact tick summaries.
- `events.jsonl`: structured tick, state, LLM, and agent debug events.

`--trace no-llm` keeps logs compact. `--trace all` also records full LLM calls
and agent REPL/tool traces before the runner clears per-tick memory buffers.

### Azure Foundry Models

Koi uses Azure Foundry's OpenAI-compatible `/openai/v1` endpoint. Set the
endpoint and key once for each deployed provider, then select only the model:

```bash
export KOI_FOUNDRY_DEEPSEEK_BASE_URL='https://deepseek-models.openai.azure.com/openai/v1'
export KOI_FOUNDRY_DEEPSEEK_API_KEY='...'

.venv/bin/python -m src.orchestrator.runner \
  --model DeepSeek-V4-Pro \
  --ticks 1 \
  --tick-interval-sec 1
```

The supported model routes are `gpt-5.6-sol`, `DeepSeek-V4-Pro`, and
`Cohere-command-a`. Deploy each under that exact name. Koi omits
`temperature` for GPT-5.6 Sol and DeepSeek V4 Pro, and applies Command A's
safe 8,000-token completion cap. It does not read OpenCode configuration or
keys; use the corresponding `KOI_FOUNDRY_OPENAI_*`,
`KOI_FOUNDRY_DEEPSEEK_*`, or `KOI_FOUNDRY_COHERE_*` environment variables.

Koi's production surrogate uses `AIC_Direct` and requires `aiconfigurator>=0.10.0`.
The low-level DynoSim implementation remains available only for isolated legacy tests.

### Optional peer predictors

Peer prediction uses the separate `tandemn-predictors` package from
`Tandemn-Labs/LLM_placement_solver`; it is not bundled with Koi. For a sibling
checkout, install it into Koi's environment:

```bash
uv pip install --python .venv/bin/python -e ../LLM_placement_solver
.venv/bin/python -c "import predictor_compare"
```

The package requires Gurobi and a working license. Configure the runner with
`KOI_SURROGATE_PEER_MODE` or `--surrogate-peer-mode`: `off` disables peers,
`shadow` records peer output without applying it, and `enabled` permits learned
fusion. If the optional package is missing, Koi logs one warning and continues
with non-peer estimates.

---



## Next steps

The v0 planner core is in the repo. Planned work includes:

- [x] Self-calibrating planner loop: **predict → score → explore → validate → learn**
- [x] Surrogate prediction, **Tchebycheff** scoring, **EIG** exploration, **DRO**-robust SLO checks, **switch-cost**-aware swaps
- [x] Causal **mechanism graph** with Beta confidence; **CUSUM / ICP / four-quadrant** self-calibration
- [x] Deterministic **S0–S7** tick spine with **C0–C7** validation — *Koi plans, Tandemn-System runs*
- [x] Multi-cloud / multi-region / spot-aware resource model with **TP / PP / DP / EP** parallelism
- [ ] **Prefill/Decode (PD) disaggregation** in the planner — separate prefill and decode deployments, with Koi choosing the optimal **P:D ratio** per job
- [ ] First-class **SP / PP / CP** planning — sequence, pipeline, and **context parallelism** as native search dimensions
- [ ] **Upgraded performance database + sharper surrogate stack** for higher-fidelity prediction
- [ ] **Adaptive objective weights via mirror descent** — automatically walking the Pareto front per fleet and per tenant, instead of fixed weights
- [ ] **Pause & preempt jobs** — checkpoint and resume so lower-priority or spot-backed work yields gracefully and finishes later (deadline- and preemption-aware)
- [ ] **Faster, richer performance-database search** — similarity retrieval over every past deployment, so the planner reasons from the closest real evidence
- [ ] **Deeper cloud coverage + smarter on-demand & spot scheduling** — more cloud integrations, preemption-aware placement, spot-reclaim resilience
- [ ] **Multi-engine support beyond vLLM** — SGLang, TensorRT-LLM, and more inference engines as first-class, modeled targets (Tandemn-System already runs on **Ray, Dynamo, or Kubernetes** underneath)

---



## Why now

Inference is eating compute budgets, and the gap between "we have GPUs everywhere" and "every job runs optimally" is widening — because the optimization is still manual. We think the right answer is a planner that **learns the physics of your fleet from your own deployments** and keeps getting better.

We're building Koi in the open:

- Every piece is designed to be **auditable and replayable** — the planner proposes, deterministic code decides.
- The hard math (causal mechanisms, DRO, conformal calibration, Tchebycheff fronts) is real and already in the tree.

If turning a sprawling, heterogeneous GPU fleet into one self-optimizing cluster sounds like your kind of problem — **come build with us.**

- ⭐ **Star the repo** to follow the momentum.
- 🐛 **Open issues / discussions** — tell us about your fleet, your engines, your SLOs.
- 🔧 **Send PRs** — new clouds, new engines, better surrogates, and the parallelism frontiers above are all fair game.

---



## Research



### Koi: Evidence-Guided, Self-Calibrating Planning for Multi-Cloud, Heterogeneous LLM Inference Fleets

Read the [arXiv preprint](https://arxiv.org/abs/2610.24355) for the methodology and detailed results, alongside Tandemn's [Koi overview](https://www.tandemn.com/blog/koi).

The paper's real 104-GPU heterogeneous cluster evaluation reports **1.18× the goodput at 20% lower cost per token** than the strongest baseline. The overview's headline figures summarize its broader evaluation suite; see each source for benchmark-specific methodology and comparisons.

---



**Get more from the GPUs you already have. Koi plans the fleet; Tandemn-System applies validated plans above your serving stack.**
*One logical cluster across every cloud, region, and GPU you have.*



## Cite Koi

If you use this work, please cite:

```bibtex
@misc{sidhu2026koievidenceguidedselfcalibratingplanning,
  title = {Koi: Evidence-Guided, Self-Calibrating Planning for Multi-Cloud, Heterogeneous LLM Inference Fleets},
  author = {Mankeerat Sidhu and Gangmuk Lim and Hetarth Chopra and Maximillian Eisenberg and Quan Hao Ng and Aryan Gosaliya and Shu Liu and Luka Govedič and Jiaxin Shan and Hongkuan Zhou and Vikram Sharma Mailthody and P. Brighten Godfrey and Ion Stoica},
  year = {2026},
  eprint = {2610.24355},
  archivePrefix = {arXiv},
  primaryClass = {cs.DC},
  url = {https://arxiv.org/abs/2610.24355}
}
```

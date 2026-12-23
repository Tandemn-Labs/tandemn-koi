# Tchebycheff
RHO_AUG = 1e-3  # rho_aug, range [1e-4, 1e-2]

# EIG
KAPPA = 1.0  # kappa, EIG mix, range [0.5, 2.0]
RHO_AUG_RARE = 0.5  # rho_aug_rare, rarity exponent, range [0.3, 0.7]

# Agent sigma
GAMMA_SLO = 1.0  # gamma, SLO penalty, range [0.5, 2.0]

# ICP
ALPHA_ICP = 0.05  # alpha_ICP, range [0.01, 0.1]
N_ENV_MIN = 3  # n_env_min, range [3, 5]
N_B = 15  # n_b, range [10, 30]

# CUSUM (multiples of sigma; sigma is per-V and computed at runtime)
DELTA_CUSUM_SIGMA = 0.5  # delta_CUSUM multiplier, range [0.3 sigma, 0.7 sigma]
H_CUSUM_SIGMA = 4.0  # h_CUSUM multiplier, range [3 sigma, 6 sigma]

# FourQuadrant
SLO_TOLERANCE = 0.15  # slo_tolerance, range [0.10, 0.20]

# ConfidenceService - hand-set lookup tables
# DELTA_C_EDGE_LOOKUP = None  # delta_c_edge_lookup, see confidence table
# DELTA_C_MECH_LOOKUP = None  # delta_c_mech_lookup, see confidence table
EDGE_BETA_UPDATE = {
    "accept": {
        "Q1": (1.00, 0.00),
        "Q2": (0.50, 0.00),
        "Q3": (0.25, 0.00),
        "Q4": (0.10, 0.00),
    },
    "reject": {
        "Q1": (0.00, 0.50),
        "Q2": (0.00, 0.75),
        "Q3": (0.00, 1.00),
        "Q4": (0.00, 1.50),
    },
    "undecided": {
        "Q1": (0.10, 0.00),
        "Q2": (0.00, 0.00),
        "Q3": (0.00, 0.25),
        "Q4": (0.00, 0.50),
    },
}

MECHANISM_BETA_UPDATE = {
    "Q1": (1.00, 0.00),
    "Q2": (0.50, 0.00),
    "Q3": (0.00, 1.00),
    "Q4": (0.00, 1.50),
}
PARTIAL_DIVERGENCE_BETA = 0.5

# DRO
EPSILON_DRO_INIT = 0.15  # epsilon_DRO^(0), range [0.05, 0.30]
DRO_TARGET_COVERAGE = 0.90  # dro_target_coverage, range [0.85, 0.95]
ETA_EPSILON_DRO = 0.05  # eta_epsilon_DRO, range [0.02, 0.10]

# SwitchCost
TAU_AB_HOURS = 1 / 12  # tau_ab, canary test duration = 5 min, range [3 min, 15 min]
KILL_COST_DEFAULT = 0.02  # kill_cost_default ($), range [$0.01, $0.10]
LAMBDA_RISK = 50.0  # lambda_risk ($), range [$10, $200]

# SlowLoop
ETA_W = 0.10  # eta_w, Tchebycheff weights EMA, range [0.05, 0.20]
ETA_LAMBDA = 0.05  # eta_lambda
ETA_BETA = 0.10  # eta_beta
RHO_STAR_SWIT_INIT = 0.20  # rho*_swit initial (annealed to 0.05)
RHO_STAR_SWIT_FINAL = 0.05  # rho*_swit final
RHO_STAR_SLOPE_INIT = 0.20  # rho*_slope initial (annealed to 0.02)
RHO_STAR_SLOPE_FINAL = 0.02  # rho*_slope final
B_MIN = 1  # B_min
B_MAX = 10  # B_max

# Regret
W_REGRET = 20  # Prior ticks plus the current tick (21 total after warmup).
W_Q1 = 20  # Prior ticks plus the current tick (21 total after warmup).
DEFAULT_Q1_STAR: float = 1.0  # default Q1 star value


# Agent
K_P = 1  # K_p, plan samples per tick (v0=1, v2=>1)
K_MAX = 64  # K_max, tool calls per ReAct trajectory, range [32, 128]
TEMPERATURE_PER_PHASE = (0.1, 0.5, 0.7, 0.2, 0.4)  # temperature per FSM phase

# Ladder sizing
FOOTPRINT_FLEET_FRACTION = 0.35
# TODO: allow per-job headroom_factor once submission and Store carry a sizing policy.
SIZING_HEADROOM_FACTOR = 1.5
# Online replicas must run below saturation so p99 TTFT holds: queue wait
# grows ~ rho/(1-rho) of service time, so leave headroom. Batch ignores this
# (no per-request latency SLO) and runs at ~1.0.
UTILIZATION_TARGET_ONLINE = 0.8  # online per-replica utilization cap, range [0.6, 0.9]

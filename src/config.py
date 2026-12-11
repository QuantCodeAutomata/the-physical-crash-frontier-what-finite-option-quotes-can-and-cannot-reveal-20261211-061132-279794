"""All experiment parameters (module-level variables; meaning, unit and source in each comment)."""

# ---------------------------------------------------------------- common model (Sections 2-3, 4.1)
GAMMA = 2  # relative risk aversion of the power-utility kernel; paper Section 4.1 default
K_CRASH = 0.90  # crash threshold K as a fraction of the forward (decline of at least 10 percent); Section 4.1
SUPPORT_B = 5.0  # support cap B of X = S_T/F; Section 4.1
QUOTE_SETS = ("put_pair", "local_eight", "put_wing", "all_otm")  # nested quote sets; Section 4.1
N_NEAR_PUTS = 6  # puts added to the put pair in the local-eight set; Section 4.1
HORIZONS = (23, 30, 37)  # exact calendar-day horizons of the weekly cross sections; Section 4.1

# ---------------------------------------------------------------- solver / frontier algorithm (Algorithm 1)
SOLVER = "CLARABEL"  # cvxpy conic solver; not specified in the paper
SOLVER_TOLS = (1e-8, 1e-7, 1e-6)  # Clarabel tolerances tried in order until a solution is certified; not specified in the paper
GRID_START = 32  # initial number of support directions (uniform angles in rescaled coordinates); Section 4.2 figures use 32 to 128
GRID_MAX = 128  # maximum number of directions after doubling; Section 4.2
GAP_TOL = 0.01  # geometric tolerance, fraction of the put-pair scale; Section 4.2 (1 percent)
GAP_SWEEP = 7200  # number of unit directions used to evaluate the polygon support gap; not specified in the paper
LAMBDA_CAP = 1e7  # cap on the depth-program scale lambda = 1/A_2 in unbounded relaxations; not specified in the paper
FEAS_TOL = 1e-7  # tolerance for fixing the scenario targets (q, l) in feasibility tests; not specified in the paper
ZERO_TOL = 1e-8  # numerical zero for bounds in percent-free units; not specified in the paper
NEST_TOL = 1e-5  # tolerance on interval nesting checks, absolute in depth units (solver accuracy of the relaxed depth programs); not specified in the paper

# ---------------------------------------------------------------- Experiment 1: synthetic validation (Theorem 3.2, Algorithm 1)
EXP1_SEED = 1  # random seed of the synthetic cross section; not specified in the paper
EXP1_SIGMA = 0.25  # lognormal volatility of the base measure Q*; implementation choice
EXP1_STRIKES = tuple(round(0.60 + 0.025 * i, 4) for i in range(0, 41))  # normalized strikes k_i; implementation choice
EXP1_SPREAD = 0.05  # relative half-spread around exact prices (bid=(1-s)p, ask=(1+s)p); task data description
EXP1_N_ATOMS = 4000  # atoms of the discretized lognormal Q*; implementation choice
EXP1_DISCOUNT = 0.995  # discount factor D; implementation choice
EXP1_FORWARD = 4000.0  # forward F; implementation choice
EXP1_REF_GRID = 3000  # atoms of the brute-force reference LP over measures on a fine grid; implementation choice

# ---------------------------------------------------------------- Experiment 2: vanishing lower bounds (Proposition 3.3)
EXP2_GAMMAS = (0.5, 1.0, 1.5, 2.0, 3.0)  # relative risk aversions examined; task description
EXP2_H_GRID = tuple(10.0 ** e for e in (2, 3, 4, 5, 6, 7, 8))  # large atom locations H; task description (10^2 to 10^8)
EXP2_BASE_ATOMS = (0.35, 0.55, 0.72, 0.82, 0.93, 1.03, 1.12, 1.22, 1.45, 1.8)  # atoms of the base measure Q degree; implementation choice
EXP2_BAND = 0.25  # relative half-width of the bid-ask bands around Q degree prices; implementation choice
EXP2_SEED = 2  # random seed of the Jensen check; not specified in the paper
EXP2_STRIKES = (0.6, 0.8, 0.88, 0.95, 1.0, 1.05, 1.1, 1.2)  # retained normalized strikes; implementation choice

# ---------------------------------------------------------------- SPX cross sections (Section 4.1)
SAMPLE_START = "2022-03-09"  # first Wednesday with historical option quotes available from the data provider; paper: January 2013
SAMPLE_END = "2023-08-30"  # last Wednesday of the paper sample (August 2023); Section 4.1
DOWNLOAD_THREADS = 8  # concurrent REST requests; implementation choice
N_PROCESSES = 3  # worker processes for per-section conic programs; implementation choice
STRIKE_WINDOW = (0.35, 1.5)  # requested strike range relative to the SPY-implied index level; implementation choice
OTM_CALL_PUT_LIMIT = 1.04  # puts requested up to this moneyness and calls down to its inverse (parity region); implementation choice
PARITY_N = 10  # strikes with the smallest |C-P| used in the put-call-parity regression for D and F; not specified in the paper
MIN_QUOTES_PER_SET = 2  # minimum retained quotes needed to form a quote set; implementation choice
REG_GRID_N = 1500  # grid points of the regularity LP; Section 4.1 notes 500 to 2000
REG_GRID_EPS = 1e-6  # half-width of excluded neighbourhoods around strikes, K and the forward (normalized units); implementation choice
REG_MASS_MIN = 1e-3  # minimum mass on each side of the forward in the regularity LP; implementation choice
REG_MARGIN_MIN = 1e-9  # smallest positive optimal margin accepted as a witness; implementation choice

# ---------------------------------------------------------------- Experiment 4: Table 1 and bootstrap
BOOT_REPS = 2000  # bootstrap replications; Table 1 notes
BOOT_BLOCK = 8  # circular block length in calendar weeks; Table 1 notes
BOOT_SEED = 20240601  # random seed; not specified in the paper
BOOT_LEVEL = 0.95  # percentile interval level; Table 1 notes

# ---------------------------------------------------------------- Experiment 5: frontiers and scenarios (Figures 1, 2)
FIG1_DATES = ("2022-06-08",)  # 30-day market states with available option quotes (paper also uses 2015-08-26, 2019-12-04, 2020-03-25, 2022-06-08)
FIG1_DATES_PAPER = ("2015-08-26", "2019-12-04", "2020-03-25", "2022-06-08")  # market states of Figure 1
SCENARIO_Q0 = 0.1853  # proposed crash probability of the 25 March 2020 scenario; Section 4.2
EXP5_SCENARIO_DATE = "2022-06-08"  # date on which the scenario test is run with the available quotes; implementation choice
SCENARIO_FRACTIONS = (0.5, 0.8, 0.95)  # proposed probabilities as fractions of the marginal probability interval [q^-, q^+]; paper uses q_0 = 18.53 percent, which lies outside the available bounds

# ---------------------------------------------------------------- Experiment 6: normalized support gaps (Figure 3)
DIAG_DIRECTIONS = ((1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0))  # prespecified directions (before 1/sqrt(2)); Section 4.2

# ---------------------------------------------------------------- Experiment 7: kernel and threshold sensitivity (Table 2)
K_ALT = 0.85  # deeper threshold (15 percent decline); Section 4.3
GAMMA_ALT = 1  # alternative kernel; Section 4.3

# ---------------------------------------------------------------- Experiments 8 and 9: robustness subsample
ROBUST_PER_HORIZON = 60  # cross sections per horizon in the common robustness subsample; Section 4.3
ROBUST_N_CALM = 30  # calm sections per horizon (lowest stress proxy); selection rule not specified in the paper
ROBUST_CAPS = (2.0, 5.0, 10.0)  # finite support caps B of Figure 4; Section 4.3

"""Experiment parameters (module-level constants only).

Source tags: [Sec. x] / [Fig. x] / [Tab. x] refer to the paper; "not specified in the paper"
marks values the paper leaves open.
"""

# ---------------------------------------------------------------------------
# Shared
# ---------------------------------------------------------------------------
SEED = 20240601  # RNG seed for all Monte Carlo draws; not specified in the paper
RESULTS_DIR = "results"  # output directory for aggregate tables and static figures

# ---------------------------------------------------------------------------
# Experiment 1: scalarization vs. epsilon-constraint, lognormal one-asset market [Sec. 4, Fig. 3]
# ---------------------------------------------------------------------------
E1_RISK_FREE = 0.02  # one-period risk-free rate r (fraction) [Sec. 4]
E1_LOG_MEAN = 0.15  # mean m of log(1 + R^1) [Sec. 4]
E1_LOG_VAR = 0.10  # variance sigma_1^2 of log(1 + R^1) [Sec. 4]
E1_ES_LEVEL = 0.05  # ES level q of ES_q and of the adjusted VaR-ES [Sec. 4]
E1_VAR_LEVEL = 0.01  # VaR level p of the adjusted VaR-ES [Sec. 4]
E1_C1 = 0.01  # adjustment c1 of VE^{c1,c2}_{p,q} [Sec. 4]
E1_C2 = 0.0  # adjustment c2 of VE^{c1,c2}_{p,q} [Sec. 4]
E1_GAMMAS_FIG3 = (0.15, 0.18, 0.22, 0.25, 0.28, 0.32, 0.35, 0.38, 0.42, 0.45)  # risk-aversion weights [Fig. 3]
E1_GAMMA_FINE_LO = 0.25  # lower end of the fine gamma grid (transition search); not specified in the paper
E1_GAMMA_FINE_HI = 0.40  # upper end of the fine gamma grid; not specified in the paper
E1_GAMMA_FINE_STEP = 0.0005  # step of the fine gamma grid; not specified in the paper
E1_NUS = (0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20)  # target expected excess returns [Fig. 3]
E1_PI_GRID_POINTS_RUN = 2001  # points of the pi-grid on [0,1] for the numerical search; not specified in the paper
E1_MC_SCENARIOS_RUN = 1_000_000  # Monte Carlo scenarios for the cross-check of VaR/ES constants; not specified in the paper
E1_GAMMA_TOL = 1e-9  # tolerance for treating the slope as zero when detecting a full-interval solution

# ---------------------------------------------------------------------------
# Experiments 2 and 3: stressed two-asset Black-Scholes market [Sec. 5]
# ---------------------------------------------------------------------------
BS_RISK_FREE = 0.0  # continuously compounded risk-free rate r~ [Sec. 5.1]
BS_LAMBDA = (-0.1, 0.1)  # market prices of risk [Sec. 5.1]
BS_SIGMA = ((0.5, 0.0), (0.0, 0.6))  # volatility matrix [Sec. 5.1]
BS_HORIZON = 1.0  # maturity T in years; not specified in the paper
BS_S0 = (1.0, 1.0)  # initial prices; not specified in the paper (returns do not depend on them)
BS_BOUND_LO = -1.0  # lower bound of each pi_i [Sec. 5.1]
BS_BOUND_HI = 2.0  # upper bound of each pi_i [Sec. 5.1]
BS_VAR_LEVEL = 0.005  # Solvency II VaR level p [Sec. 5.1]
BS_C1 = 0.0  # c1 of VE^{0,c2}_{0.5%,q} [Sec. 5.1]
BS_NU = 0.10  # required expected excess return nu for the main statistics [Sec. 5.1]
BS_NUS_ALLOCATION = (0.0, 0.05, 0.10, 0.125, 0.15)  # nu grid for the allocation curves [Fig. 5]
BS_MAIN_Q = 0.05  # ES level used in Fig. 5/6 and Tab. 1 [Sec. 5.1]
BS_MAIN_C2 = -0.20  # adjustment c2 used in Fig. 5/6 and Tab. 1 [Sec. 5.1]
BS_FIG6_QS = (0.0, 0.03, 0.05, 0.08, 0.10)  # ES levels of Fig. 6 (left); q = 0 means plain VaR_{0.5%} [Fig. 6]
BS_FIG6_C2S = (-0.40, -0.30, -0.20, -0.10, 0.0)  # c2 values of Fig. 6 (right) [Fig. 6]
BS_TAIL_U_LO = -1.4  # lower end of the loss-threshold axis of Fig. 6 [Fig. 6]
BS_TAIL_U_HI = -0.4  # upper end of the loss-threshold axis of Fig. 6 [Fig. 6]
BS_FIG7_QS = tuple(round(0.01 * k, 4) for k in range(1, 11))  # ES grid of Fig. 7 (1%..10%); finer grid not specified
BS_FIG7_C2S = tuple(round(-0.40 + 0.05 * k, 4) for k in range(9))  # c2 grid of Fig. 7 (-40%..0%); not specified
BS_INTERMEDIATE_AB = (-1.2, -0.4)  # (a, b=u) for intermediate losses in D(a,b) and Delta EEL(u) [Fig. 7]
BS_EXTREME_AB = (-2.0, -1.2)  # (a, b=u) for extreme losses [Fig. 7]
BS_TAB1_QS = (0.005, 0.02, 0.035, 0.05, 0.065)  # q grid of Tab. 1 (c2 = -20%) [Tab. 1]
BS_TAB1_C2S = (-0.30, -0.25, -0.20, -0.15, -0.10)  # c2 grid of Tab. 1 (q = 5%) [Tab. 1]
BS_FIG8_QS = (0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.045, 0.05, 0.055, 0.06, 0.065, 0.08, 0.10)  # q grid [Sec. 5.2]
BS_FIG8_C2S = (-0.40, -0.35, -0.30, -0.25, -0.20, -0.15, -0.10, -0.05, 0.0)  # c2 grid [Sec. 5.2]
BS_SCENARIOS_PAPER = 1_000_000  # Monte Carlo scenarios [Sec. 5.1]
BS_SCENARIOS_RUN = 1_000_000  # scenarios actually run (equal to the paper value)
BS_LINE_POINTS = 3001  # grid points along the constraint line E[X_pi] = nu; not specified in the paper
BS_REFINE_POINTS = 81  # points of the local refinement around the grid optimum; not specified in the paper
BS_SEEDS_STABILITY = (1, 2, 3)  # extra seeds for the Monte Carlo stability check of Tab. 1; not specified in the paper

# ---------------------------------------------------------------------------
# Experiment 4: empirical study with 2020 data [Sec. 6]
# ---------------------------------------------------------------------------
E4_ASSETS = ("Bitcoin", "Money Market", "S&P 500", "Real Estate", "Gov. Bonds")  # asset order of Tab. 3 [Tab. 3]
E4_UPPER_BOUNDS = (0.025, 1.0, 0.20, 0.25, 1.0)  # u_i in the order of E4_ASSETS: BTC 2.5%, MM 100%, SPX 20%, RE 25%, GB 100% [Sec. 6]
E4_NU = 0.10  # required expected return nu [Sec. 6]
E4_VAR_LEVEL = 0.005  # VaR level p [Sec. 6]
E4_MAIN_Q = 0.05  # ES level of Fig. 10 and the c2-sweep in Tab. 2 [Sec. 6]
E4_MAIN_C2 = -0.05  # c2 of Fig. 10 and the q-sweep in Tab. 2 [Sec. 6]
E4_TAB2_QS = (0.01, 0.025, 0.05, 0.075, 0.10)  # q grid of Tab. 2 [Tab. 2]
E4_TAB2_C2S = (-0.07, -0.06, -0.05, -0.04, -0.03)  # c2 grid of Tab. 2 [Tab. 2]
E4_NUS_ALLOCATION = (0.0, 0.025, 0.05, 0.075, 0.10, 0.125)  # nu grid for allocation-vs-nu curves [Fig. 10]; not specified
E4_SCENARIOS_PAPER = 1_000_000  # Monte Carlo scenarios [Sec. 6]
E4_SCENARIOS_RUN = 1_000_000  # scenarios actually run
E4_SEARCH_SCENARIOS = 200_000  # scenario subsample used for the multi-start search; not specified in the paper
E4_N_STARTS = 12  # random feasible starting points per problem; not specified in the paper
E4_OPT_SEED = 1  # seed of the multi-start search; not specified in the paper
E4_GRADIENT_WINDOW = 400  # half-width (in order statistics) of the kernel window for the VaR gradient; not specified
E4_ANNUALIZATION_DAYS = 252  # trading days per year for the proxy calibration [Tab. 3 note, annualized]
E4_H1 = ("2020-01-01", "2020-06-30")  # first half of 2020 [Sec. 6]
E4_H2 = ("2020-07-01", "2020-12-31")  # second half of 2020 [Sec. 6]
E4_PROXY_TICKERS = ("X:BTCUSD", "BIL", "SPY", "RWO", "BWX")  # proxies for BTC, ESTR, S&P 500, FTSE EPRA/NAREIT, FTSE WGBI; not in the paper

# ---------------------------------------------------------------------------
# Experiment 5: arbitrage regions, lognormal one-asset market [Sec. 3, Ex. 3.7, Fig. 2]
# ---------------------------------------------------------------------------
E5_VAR_LEVEL = 0.005  # p [Fig. 2]
E5_ES_LEVEL = 0.025  # q [Fig. 2]
E5_RISK_FREE = 0.02  # r [Fig. 2]
E5_M_MAX = 0.6  # upper end of the m-axis [Fig. 2]
E5_SIGMA_MAX = 0.4  # upper end of the sigma_1-axis [Fig. 2]
E5_GRID_POINTS = 801  # grid points per axis; not specified in the paper
E5_BOUNDARY_TOL = 1e-10  # tolerance for the equality case A = -r; not specified in the paper
E5_FIG2_AXIS_POINTS = (  # (sigma_1, m) tick values listed along the paper's Fig. 2 boundary [Fig. 2]
    (0.00, 0.00), (0.05, 0.15), (0.10, 0.28), (0.15, 0.41), (0.20, 0.54),
    (0.22, 0.60), (0.25, 0.60), (0.30, 0.60), (0.35, 0.60), (0.40, 0.60),
)
BS_COARSE_STEP = 0.002  # spacing (in pi-space) of the coarse search along the constraint line; not specified in the paper

# Calibrated annualized moments of the log-returns, order of E4_ASSETS [Tab. 3]
E4_TABLE3_MEAN_H1 = (0.4697, -0.0049, -0.0797, -0.3936, 0.1206)  # annualized mean log-returns, first half of 2020 [Tab. 3]
E4_TABLE3_COV_UPPER_H1 = (  # upper triangle (row-wise) of the annualized covariance matrix, first half of 2020 [Tab. 3]
    0.8898, -0.0009, 0.2149, 0.1191, 0.0011,
    0.0002, -0.0016, 0.0005, -0.0001,
    0.2216, 0.1094, 0.0024,
    0.1457, -0.0008,
    0.0017,
)
E4_TABLE3_MEAN_H2 = (2.3358, -0.0069, 0.3769, 0.0609, 0.0284)  # annualized mean log-returns, second half of 2020 [Tab. 3]
E4_TABLE3_COV_UPPER_H2 = (  # upper triangle (row-wise) of the annualized covariance matrix, second half of 2020 [Tab. 3]
    0.3402, 0.0000, 0.0247, -0.0072, -0.0010,
    0.0000, 0.0000, 0.0000, 0.0000,
    0.0283, 0.0112, 0.0000,
    0.0307, 0.0010,
    0.0026,
)

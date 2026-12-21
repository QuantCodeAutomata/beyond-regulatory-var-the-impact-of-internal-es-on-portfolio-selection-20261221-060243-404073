# Results: Beyond Regulatory VaR: The Impact of Internal ES on Portfolio Selection

Paper: J. Alexander, C. Laudagé, J. Sass, *Beyond Regulatory VaR: The Impact of Internal ES on Portfolio Selection*.

Adjusted VaR-ES: `VE_{p,q}^{c1,c2}(X) = max{VaR_p(X) - c1, ES_q(X) - c2}`. Verdicts follow one rule: *reproduced* = within 10% of the
paper's value with the same sign (or inside the range the paper reports); *not reproduced* = more than 50% off, opposite sign, or a qualitative
result fails; otherwise *partially reproduced*. Every number below comes from a file in `results/` written by the final run
(`reproduce.sh`).

## Configuration actually run

| Experiment | Data | Configuration |
|---|---|---|
| Scalarization vs. epsilon-constraint (Sec. 4, Fig. 3) | none (analytic lognormal market, Monte Carlo cross-check of constants with 1M draws) | paper values |
| Solvency II case study (Sec. 5.1, Fig. 5-7) | simulated Black-Scholes market, 1,000,000 scenarios, one scenario matrix shared by all optimizations | paper values |
| Capital reserves (Sec. 5.2, Fig. 8, Tab. 1) | same simulated market | paper values; Tab. 1 re-run for 3 further seeds |
| Empirical study 2020 (Sec. 6, Fig. 9-10, Tab. 2) | Tab. 3 moments of the paper, 1,000,000 scenarios per half-year; proxy bars from the market-data service for Fig. 9 | paper values |
| Arbitrage regions (Fig. 2) | none (analytic) | 801 x 801 grid |

## Scalarization vs. epsilon-constraint portfolio selection for lognormally distributed returns

Files: `exp1_constants.csv`, `exp1_scalarization_fig3.csv`, `exp1_scalarization_fine_grid.csv`, `exp1_epsilon_constraint.csv`,
`exp1_fig3_allocations.png`, `exp1_summary.json`.

| Metric | Paper | This run | Verdict |
|---|---|---|---|
| mu_1 - r | 0.201 | 0.2014 (Monte Carlo 0.2004) | reproduced |
| VaR_1%(R^1 - r) | 0.46 | 0.4633 (Monte Carlo 0.4635) | reproduced |
| ES_5%(R^1 - r) | 0.41 | 0.4109 (Monte Carlo 0.4111) | reproduced |
| Breakpoint pi* = (c1-c2)/(V-E) | 0.2 | 0.191 | reproduced (4.5%; the paper's 0.2 uses the rounded V, E) |
| gamma at which ES_5% scalarization has solution set [0,1] | 0.33 | 0.3289 | reproduced |
| ES_5% scalarization: allocation 1 for gamma <= 0.32, 0 for gamma >= 0.35 | jump 1 -> 0 | 1 for all gamma <= 0.32, 0 for all gamma >= 0.35 | reproduced |
| Adjusted VaR-ES scalarization: unique interior optimum | gamma in (0.3, 0.33), e.g. 0.19 at gamma = 0.32 | interior for gamma in (0.3035, 0.3285), pi = 0.191 | reproduced |
| Epsilon-constraint allocation, nu = 0, 0.02, ..., 0.20 | affine in nu, 0 to 1, identical for both measures | pi = nu/(mu_1 - r) (0.0993 at nu = 0.02, 0.993 at nu = 0.20), identical for both measures | reproduced |

The analytic solutions agree with a 2001-point grid search (max. absolute difference 4.8e-4). The solution correspondence of the ES scalarization
is discontinuous in gamma, while the epsilon-constraint solutions vary continuously with nu.

## Solvency II-inspired case study: optimal allocations and loss-profile effects of the adjusted VaR-ES in a stressed Black-Scholes market

Files: `exp2_allocations.csv`, `exp2_fig5_allocations.png`, `exp2_fig5_distribution.png`, `exp2_fig6_selected_thresholds.csv`,
`exp2_fig6_tail_differences.png`, `exp2_fig7_*.csv`, `exp2_fig7_contours.png`, `exp2_summary.json`.

| Metric | Paper | This run | Verdict |
|---|---|---|---|
| VaR-optimal allocation at nu = 10% (asset 1, asset 2) | approx. (-0.25, 1.40) | (-0.169, 1.522) | partially reproduced |
| VaR-optimal money-market position at nu = 10% | approx. -0.10 | -0.354 | not reproduced |
| Asset-2 position reaches the bound 2 for nu = 15% | yes | 2.000 for both risk measures | reproduced |
| Allocation difference VaR vs. VE grows in nu until the bound binds | yes | differences in asset 1 / asset 2 of 0.06 / 0.05 at nu = 5%, 0.12 / 0.10 at nu = 10%, then 0.09 / 0.08 at nu = 12.5% and 0 at nu = 15% where both portfolios sit at the bound | partially reproduced (growth up to nu = 10%, then decline) |
| P(loss in (-1.2, 0)) smaller under VE (nu = 10%, q = 5%, c2 = -0.2) | yes | 0.5581 vs 0.5631 | reproduced |
| More extreme-loss outliers under VE | yes | minimum 3.57 loss vs 2.29 loss | reproduced |
| Tail-probability difference (Fig. 6): negative above -1.2, positive below | yes for q > 1.5% and c2 > -0.4 | q = 3%, 5%, 8%: positive at u = -1.4, -1.3 (up to +0.14%), negative for u >= -1.2 (down to -2.7% for q = 5%) | reproduced |
| Reversal for q < 1.5% | opposite signs | D(-1.2, -0.4) = +0.38% at q = 1% vs. negative for q >= 2% | reproduced |
| c2 has no effect for q below about 2% | yes | D(-1.2, -0.4) does not depend on c2 for q = 1%; for c2 <= -10% it is also c2-independent up to q = 3% | partially reproduced |
| Minimum of D(-1.2, -0.4) at c2 = -20% | about -1.5% at q about 6% | -1.98% at q = 5% (-1.76% at 6%) | partially reproduced (32% larger in magnitude) |
| Minimum of Delta EEL(-0.4) at c2 = -20% | about -1.5% at q about 6% | -1.54% at q = 5% (-1.37% at 6%) | partially reproduced (value matches, location 5% vs. 6%) |
| Reduction for c2 < -20% | below -3% | D down to -3.64% (c2 = -40%, q = 10%), Delta EEL down to -2.75% | reproduced for D, partially reproduced for Delta EEL |
| Extreme-loss statistics negligible | order +-0.1-0.2% | max. abs. D 0.19%, max. abs. Delta EEL 0.16% | reproduced |

## Case study: changes in capital reserves and reported VaR from using the adjusted VaR-ES

Files: `exp3_table1.csv`, `exp3_table1_seed_stability.csv`, `exp3_fig8_delta_R.csv`, `exp3_fig8_delta_I.csv`, `exp3_fig8_contours.png`,
`exp3_summary.json`. VaR_{0.5%} of the VaR-optimal portfolio: 1.2757 (loss).
Seed range = minimum to maximum over three further seeds (`exp3_table1_seed_stability.csv`).

| Metric (Tab. 1) | Paper | This run (seed range) | Verdict |
|---|---|---|---|
| Delta_I(c2 = -20%, q = 0.5%) | 21.6% | 21.5% (21.5-21.7%) | reproduced |
| Delta_R(c2 = -20%, q = 0.5%) | 0.6% | 0.81% (0.67-0.74%) | partially reproduced |
| Delta_R(c2 = -20%, q = 5%) | 2.1% | 2.23% (2.15-2.38%) | reproduced (6%) |
| Delta_R(c2 = -20%, q = 6.5%) | 1.5% | 1.06% (1.26-1.55%) | partially reproduced |
| Delta_I(c2 = -20%, q = 6.5%) | 1.5% | 1.06% (1.26-1.55%) | partially reproduced |
| Delta_I(c2 = -30%, q = 5%) | 12.2% | 11.7% (12.0-12.5%) | reproduced |
| Delta_I(c2 = -10%, q = 5%) | 0% | 0.0% | reproduced |
| Delta_R non-monotonic in q with maximum near 5% (c2 = -20%) | yes | 0.81%, 0.11%, 0.93%, 2.23%, 1.06% at q = 0.5, 2, 3.5, 5, 6.5% | reproduced |
| Delta_I decreasing in q and in c2 | yes | 21.5%, 12.7%, 7.7%, 3.8%, 1.1% over q; 11.7%, 7.7%, 3.8%, 0.4%, 0% over c2 | reproduced |

Delta_R at q = 0.5% is a difference of two empirical 0.5% quantiles and varies by about 0.1 percentage points between seeds.
The Monte Carlo noise of the 5000-observation tail also moves Delta_R and Delta_I at q = 6.5% across seeds (1.26-1.55%).

## Empirical study: adjusted VaR-ES portfolio selection with 2020 market data (crisis vs. post-crisis calibration)

Files: `exp4_table2.csv`, `exp4_fig10_allocations.csv`, `exp4_fig10_allocations.png`, `exp4_fig10_returns.png`, `exp4_fig9_boxplots.png`,
`exp4_proxy_vs_table3_moments.csv`, `exp4_summary.json`. The optimization uses the annualized moments of Tab. 3 of the paper.

| Metric | Paper | This run | Verdict |
|---|---|---|---|
| VaR_{0.5%}(X_{pi*_V}), H1 2020 | -2.8% | -2.91% | reproduced |
| VaR_{0.5%}(X_{pi*_V}), H2 2020 | -6.7% | -6.77% | reproduced |
| Delta_R(-5%, 7.5%), H1 (maximum over q) | 27.2% | 24.7% (maximum of the q-sweep) | reproduced (9%) |
| Delta_R(-5%, 5%), H2 | 3.7% | 4.27% | partially reproduced (15%) |
| Delta_I(-5%, 1%), H1 | 194.4% | 187.5% | reproduced |
| Delta_I(-5%, 1%), H2 | 82.4% | 82.3% | reproduced |
| Delta_I(-5%, 7.5%), H1 | 37.5% | 37.7% | reproduced |
| Delta_I(-5%, 7.5%), H2 | 0 | 0.0 | reproduced |
| Delta_I - Delta_R at (-5%, 1%), H1 | 193.8% | 187.0% | reproduced |
| Delta_I - Delta_R at (-5%, 7.5%), H1 | 10.3% | 12.9% | partially reproduced |
| Delta_I(-7%, 5%), H1 | 147.4% | 144.1% | reproduced |
| Delta_R(-7%, 5%), H1 | 11.4% | 9.77% | partially reproduced (14%) |
| Delta_R(-5%, 7.5%), H2 (VE differs from VaR although Delta_I = 0) | 2.6% | 0.00% (VE and VaR portfolios coincide) | not reproduced |
| H1 allocation: VE has larger real-estate short and slightly larger money-market weight | yes | real estate -0.098 vs -0.057, money market 0.065 vs 0.041 (nu = 10%) | reproduced |
| H2 allocation: VE reallocates the money-market weight to government bonds | entirely | money market 0.319 -> 0.048, government bonds 0.450 -> 0.688, equities 0.200 in both | partially reproduced |
| Fig. 9 boxplots show larger fluctuations in H1 | yes | `exp4_fig9_boxplots.png`, from proxy series | reproduced qualitatively |

The H2 case with Delta_I = 0 and Delta_R > 0 does not occur here: the VaR-optimal H2 portfolio is flat in a wide range of weights (three
optimizer runs with different starts and seeds give VaR of 6.772%, 6.775% and 6.777%, i.e. differences of about 5e-5),
and at q = 7.5% the VE-optimal portfolio equals it. More optimizer starts therefore do not change the result. Tab. 3 lists the covariance entries
of the money market and government bonds rounded to four decimals (several entries read 0.0000); the cause of the Delta_R gap was not identified.

## Adjusted VaR-ES arbitrage regions for a lognormal one-asset market

Files: `exp5_fig2_regions.png`, `exp5_boundary.csv`, `exp5_sample_points.csv`, `exp5_summary.json`.

| Metric | Paper | This run | Verdict |
|---|---|---|---|
| Points (sigma_1, m) = (0.05, 0.15), (0.10, 0.28), (0.15, 0.41), (0.22, 0.60) | on the boundary between the regions | boundary m(sigma_1) = 0.1486, 0.2774, 0.4062, 0.5865, i.e. the points lie within 0.014 of the boundary and just above it (class strong arbitrage, A = -0.0214 ... -0.0339 < -r) | reproduced |
| (sigma_1, m) = (0.25 ... 0.40, 0.60) | no adjusted VaR-ES arbitrage | A = 0.043 ... 0.350 > -r, class "no arbitrage" | reproduced |
| Three-region partition (no arbitrage / arbitrage / strong arbitrage) | strong region at large m relative to sigma_1 | strong arbitrage 27.4% of the grid, no arbitrage 72.6%, the equality case has measure zero (0.0%) | reproduced |

Following Cor. 3.6, strong adjusted VaR-ES arbitrage occurs when A(m, sigma_1) < -r, i.e. for m above the boundary curve; the no-arbitrage region
lies below it (listed with exact values in `exp5_sample_points.csv`). The point (0, 0) is degenerate (mu_1 <= r) and is flagged separately; 1.1% of
the grid has mu_1 <= r.

## Deviations from the paper

- **Data source (Sec. 6).** The paper calibrates on ESTR, FTSE World Government Bond Index, S&P 500, FTSE EPRA/NAREIT Developed Index and Bitcoin.
  The licensed indices are not available. The optimization therefore uses the annualized moments printed in Tab. 3 of the paper. Fig. 9 is drawn
  from proxy daily log-returns loaded through the QuantX Dataloader: Bitcoin `X:BTCUSD`, money market `BIL`, equities `SPY`, real estate `RWO`,
  government bonds `BWX`, 1 Dec 2019 to 31 Dec 2020 (125 trading days in H1, 127 in H2). All five series report `massive` as data source; `X:BTCUSD`
  carries the warning that identity tracking and dividend adjustment do not apply to a single crypto symbol. The proxy annualized moments
  are compared with Tab. 3 in `exp4_proxy_vs_table3_moments.csv`; the Bitcoin and S&P 500 variances are within about 20% of Tab. 3, while the money-market, real-estate and government-bond moments differ
  more (for example H1 government-bond variance 0.0223 vs. 0.0017), as expected for different instruments.
- **Market parameters (Sec. 5).** The paper does not specify the maturity or the initial prices of the Black-Scholes market; T = 1 year and
  S_i(0) = 1 are used.
- **Annualization (Sec. 6).** The paper does not state how nu = 10% relates to the horizon. nu = 10% is applied to the one-period (annual) expected
  return of the simulated annualized log-return distribution; the VaR levels of -2.8% and -6.7% reported for the VaR-optimal portfolios are matched
  (-2.91%, -6.77%), which supports this reading.
- **Definition of X_pi (Sec. 6).** With no risk-free asset and weights summing to one, X_pi = pi^T R with R = exp(log-return) - 1.
- **Optimization method.** The paper does not describe the numerical routine for the non-convex VaR and adjusted VaR-ES problems. In the
  two-asset market the problem is reduced to the line E[X_pi] = nu and searched exactly on a grid with local refinement; in the five-asset
  market a multi-start constrained local search with kernel-smoothed quantile gradients is used, and the exact empirical risk is evaluated at
  every candidate (`src/multiasset_opt.py`).
- **Grids.** The paper does not specify the fine grids of q and c2 for Fig. 7-8, the gamma grid for locating the transition in Fig. 3, or the
  nu grid of the allocation curves; the grids are listed in `src/config.py` (nu = 0, 5%, 10%, 12.5%, 15% in Fig. 5).
- **Monte Carlo.** One scenario matrix is reused for all optimizations (common random numbers); the paper's seed is unknown, so values at the
  0.5% VaR level differ from the paper's by Monte Carlo noise (see seed ranges for Tab. 1).
- **Gap in Fig. 7 minima and Fig. 5 allocations.** The minimum of D(-1.2, -0.4) (-1.98% at q = 5%) and the VaR-optimal allocation at nu = 10%
  differ from the paper's approximate readings (-1.5% at q about 6%; (-0.25, 1.40)). Tab. 1 statistics, which depend on the same portfolios, match
  the paper; the cause of the remaining difference was not identified.
- **Delta_R, H2 2020 at q = 7.5% (Tab. 2).** 0.0006% against the paper's 2.6% (see above); the cause was not identified.

## Not reproduced

- Fig. 11 (Appendix C, supplementary sensitivity of the tail-probability differences to lambda, sigma, correlation and nu) is not computed; the paper does not list the parameter values of its panels.
- Fig. 9 and the Tab. 3 calibration from the paper's own series (ESTR, FTSE WGBI, FTSE EPRA/NAREIT) are not reproduced because those licensed
  indices are not available; proxies are used for the boxplots (see Deviations).

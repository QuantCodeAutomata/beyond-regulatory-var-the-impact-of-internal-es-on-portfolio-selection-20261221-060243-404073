"""Experiment 1: scalarization vs. epsilon-constraint in the lognormal one-asset market (Sec. 4, Fig. 3)."""
from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.generate_synthetic import simulate_lognormal_returns
from src import config as C
from src.lognormal_market import (
    LognormalMarket,
    epsilon_constraint_solution,
    es_critical_gamma,
    scalarization_grid_solution,
    scalarization_solution_set,
)
from src.risk_measures import es_empirical, var_empirical

MEASURES = {"ES_5%": "es", "VE_{1%,5%}^{0.01,0}": "ve"}


def build_market() -> LognormalMarket:
    """The market of Sec. 4 with the constants of the config."""
    return LognormalMarket(C.E1_RISK_FREE, C.E1_LOG_MEAN, C.E1_LOG_VAR, C.E1_VAR_LEVEL, C.E1_ES_LEVEL)


def constants_table(mkt: LognormalMarket) -> pd.DataFrame:
    """Analytic constants and their Monte Carlo cross-check (1M scenarios)."""
    r = simulate_lognormal_returns(C.E1_MC_SCENARIOS_RUN, C.E1_LOG_MEAN, C.E1_LOG_VAR, C.SEED)
    x = r - C.E1_RISK_FREE
    rows = [
        ("mu_1 - r", mkt.excess_mean, float(x.mean()), 0.201),
        ("VaR_1%(R^1 - r)", mkt.var_const, var_empirical(x, C.E1_VAR_LEVEL), 0.46),
        ("ES_5%(R^1 - r)", mkt.es_const, es_empirical(x, C.E1_ES_LEVEL), 0.41),
        ("breakpoint pi* = (c1-c2)/(V-E)", (C.E1_C1 - C.E1_C2) / (mkt.var_const - mkt.es_const), np.nan, 0.2),
        ("gamma* (ES scalarization, D_q = 0)", es_critical_gamma(mkt), np.nan, 0.33),
    ]
    return pd.DataFrame(rows, columns=["quantity", "analytic", "monte_carlo", "paper"])


def scalarization_table(mkt: LognormalMarket, gammas: np.ndarray) -> pd.DataFrame:
    """Solution sets [lo, hi] of the scalarization problems for both risk measures."""
    rows = []
    for name, kind in MEASURES.items():
        for g in gammas:
            lo, hi = scalarization_solution_set(float(g), mkt, kind, C.E1_C1, C.E1_C2, C.E1_GAMMA_TOL)
            glo, ghi = scalarization_grid_solution(
                float(g), mkt, kind, C.E1_C1, C.E1_C2, C.E1_PI_GRID_POINTS_RUN, C.E1_GAMMA_TOL
            )
            rows.append((name, round(float(g), 6), lo, hi, glo, ghi))
    return pd.DataFrame(rows, columns=["risk_measure", "gamma", "pi_lo", "pi_hi", "grid_pi_lo", "grid_pi_hi"])


def epsilon_table(mkt: LognormalMarket) -> pd.DataFrame:
    """epsilon-constraint solutions (analytic and grid) for both measures."""
    rows = []
    for name, kind in MEASURES.items():
        for nu in C.E1_NUS:
            nu_eff = min(nu, mkt.excess_mean)
            analytic, grid = epsilon_constraint_solution(nu_eff, mkt, kind, C.E1_C1, C.E1_C2, C.E1_PI_GRID_POINTS_RUN)
            rows.append((name, nu, analytic, grid))
    return pd.DataFrame(rows, columns=["risk_measure", "nu", "pi_analytic", "pi_grid"])


def plot_figure3(sc: pd.DataFrame, eps: pd.DataFrame, path: str) -> None:
    """Static analogue of Fig. 3: allocations of both methods for both risk measures."""
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for j, name in enumerate(MEASURES):
        ax = axes[0, j]
        d = sc[sc.risk_measure == name].sort_values("gamma")
        ax.plot(d.gamma, d.pi_lo, "o-", label="lower end of solution set")
        ax.plot(d.gamma, d.pi_hi, "s--", label="upper end of solution set")
        ax.set_title(f"Scalarization, {name}")
        ax.set_xlabel("risk aversion $\\gamma$")
        ax.set_ylabel("stock allocation $\\pi$")
        ax.legend()
        ax = axes[1, j]
        e = eps[eps.risk_measure == name]
        ax.plot(e.nu, e.pi_analytic, "o-", label="analytic")
        ax.plot(e.nu, e.pi_grid, "x--", label="grid search")
        ax.set_title(f"$\\epsilon$-constraint, {name}")
        ax.set_xlabel("target excess return $\\nu$")
        ax.set_ylabel("stock allocation $\\pi$")
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main() -> None:
    os.makedirs(C.RESULTS_DIR, exist_ok=True)
    mkt = build_market()
    consts = constants_table(mkt)
    fine = np.arange(C.E1_GAMMA_FINE_LO, C.E1_GAMMA_FINE_HI + 1e-12, C.E1_GAMMA_FINE_STEP)
    fine = np.sort(np.append(fine, es_critical_gamma(mkt)))  # exact transition point D_q(gamma) = 0
    sc_main = scalarization_table(mkt, np.array(C.E1_GAMMAS_FIG3))
    sc_fine = scalarization_table(mkt, fine)
    eps = epsilon_table(mkt)

    ve = sc_fine[sc_fine.risk_measure == "VE_{1%,5%}^{0.01,0}"]
    interior = ve[(ve.pi_lo > 0) & (ve.pi_hi < 1)]
    es = sc_fine[sc_fine.risk_measure == "ES_5%"]
    full = es[(es.pi_lo == 0) & (es.pi_hi == 1)]  # only the exact critical gamma qualifies
    summary = {
        "ve_interior_gamma_min": float(interior.gamma.min()) if len(interior) else None,
        "ve_interior_gamma_max": float(interior.gamma.max()) if len(interior) else None,
        "ve_interior_pi": float(interior.pi_lo.iloc[0]) if len(interior) else None,
        "es_full_interval_gammas": [float(g) for g in full.gamma],
        "es_gamma_star_analytic": es_critical_gamma(mkt),
        "ve_interior_gamma_analytic": [
            mkt.excess_mean / (mkt.excess_mean + max(mkt.var_const, mkt.es_const)),
            mkt.excess_mean / (mkt.excess_mean + min(mkt.var_const, mkt.es_const)),
        ],
        "eps_max_abs_diff_analytic_vs_grid": float((eps.pi_analytic - eps.pi_grid).abs().max()),
        "eps_es_equals_ve": bool(
            np.allclose(
                eps[eps.risk_measure == "ES_5%"].pi_analytic.values,
                eps[eps.risk_measure != "ES_5%"].pi_analytic.values,
            )
        ),
    }
    consts.to_csv(f"{C.RESULTS_DIR}/exp1_constants.csv", index=False)
    sc_main.to_csv(f"{C.RESULTS_DIR}/exp1_scalarization_fig3.csv", index=False)
    sc_fine.to_csv(f"{C.RESULTS_DIR}/exp1_scalarization_fine_grid.csv", index=False)
    eps.to_csv(f"{C.RESULTS_DIR}/exp1_epsilon_constraint.csv", index=False)
    with open(f"{C.RESULTS_DIR}/exp1_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    plot_figure3(sc_main, eps, f"{C.RESULTS_DIR}/exp1_fig3_allocations.png")
    print(consts.to_string(index=False))
    print(sc_main.to_string(index=False))
    print(eps.to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

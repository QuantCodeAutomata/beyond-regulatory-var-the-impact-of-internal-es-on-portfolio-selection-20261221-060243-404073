"""Experiment 2: Solvency II-inspired case study in a stressed Black-Scholes market (Sec. 5.1, Fig. 5-7)."""
from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.generate_synthetic import simulate_black_scholes_returns
from src import config as C
from src.case_study import (
    d_statistic,
    delta_eel,
    solve_ve_optimal,
    solve_var_optimal,
    tail_probability_difference,
)
from src.scenario_market import ScenarioMarket


def make_market(seed: int = C.SEED) -> ScenarioMarket:
    """One scenario matrix shared by all optimizations (common random numbers)."""
    r = simulate_black_scholes_returns(
        C.BS_SCENARIOS_RUN, C.BS_RISK_FREE, np.array(C.BS_LAMBDA), np.array(C.BS_SIGMA), C.BS_HORIZON, seed
    )
    return ScenarioMarket(r, C.BS_RISK_FREE, C.BS_VAR_LEVEL)


class Solver:
    """Memoized access to pi*_V(nu) and pi*(c2, q; nu) on one market."""

    def __init__(self, market: ScenarioMarket) -> None:
        self.market = market
        self._var: dict[float, np.ndarray] = {}
        self._ve: dict[tuple[float, float, float], np.ndarray] = {}

    def var_pi(self, nu: float) -> np.ndarray:
        if nu not in self._var:
            self._var[nu] = solve_var_optimal(self.market, nu, C.BS_BOUND_LO, C.BS_BOUND_HI, C.BS_COARSE_STEP).pi
        return self._var[nu]

    def ve_pi(self, nu: float, q: float, c2: float) -> np.ndarray:
        if q == 0.0:
            return self.var_pi(nu)
        key = (nu, q, c2)
        if key not in self._ve:
            self._ve[key] = solve_ve_optimal(
                self.market, nu, q, C.BS_C1, c2, C.BS_BOUND_LO, C.BS_BOUND_HI, C.BS_COARSE_STEP
            ).pi
        return self._ve[key]


def allocation_table(solver: Solver) -> pd.DataFrame:
    """Fig. 5 (left): optimal allocations of VaR_{0.5%} and VE_{0.5%,5%}^{0,-0.2} versus nu."""
    rows = []
    for nu in C.BS_NUS_ALLOCATION:
        for name, pi in (("VaR_0.5%", solver.var_pi(nu)), ("VE_0.5%,5%^{0,-0.2}", solver.ve_pi(nu, C.BS_MAIN_Q, C.BS_MAIN_C2))):
            rows.append((name, nu, pi[0], pi[1], 1.0 - pi.sum()))
    return pd.DataFrame(rows, columns=["risk_measure", "nu", "pi_asset1", "pi_asset2", "pi_money_market"])


def tail_curves(solver: Solver, x_var: np.ndarray, u: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fig. 6: tail-probability differences varying q (c2 fixed) and varying c2 (q fixed), nu = 10%."""
    nu, m = C.BS_NU, solver.market
    by_q, by_c2 = {}, {}
    for q in C.BS_FIG6_QS:
        by_q[q] = tail_probability_difference(m.payoff(solver.ve_pi(nu, q, C.BS_MAIN_C2)), x_var, u)
    for c2 in C.BS_FIG6_C2S:
        by_c2[c2] = tail_probability_difference(m.payoff(solver.ve_pi(nu, C.BS_MAIN_Q, c2)), x_var, u)
    return (
        pd.DataFrame(by_q, index=pd.Index(u, name="u")).rename(columns=lambda q: f"q={q:.0%}"),
        pd.DataFrame(by_c2, index=pd.Index(u, name="u")).rename(columns=lambda c: f"c2={c:.0%}"),
    )


def contour_grids(solver: Solver, x_var: np.ndarray) -> dict[str, pd.DataFrame]:
    """Fig. 7: D(a,b) and Delta EEL(u) over the (q, c2) grid for intermediate and extreme losses."""
    nu, m = C.BS_NU, solver.market
    qs, c2s = C.BS_FIG7_QS, C.BS_FIG7_C2S
    out = {k: pd.DataFrame(index=pd.Index(c2s, name="c2"), columns=pd.Index(qs, name="q"), dtype=float)
           for k in ("D_intermediate", "EEL_intermediate", "D_extreme", "EEL_extreme")}
    for q in qs:
        for c2 in c2s:
            x = m.payoff(solver.ve_pi(nu, q, c2))
            a, b = C.BS_INTERMEDIATE_AB
            out["D_intermediate"].loc[c2, q] = d_statistic(x, x_var, a, b)
            out["EEL_intermediate"].loc[c2, q] = delta_eel(x, x_var, b)
            a, b = C.BS_EXTREME_AB
            out["D_extreme"].loc[c2, q] = d_statistic(x, x_var, a, b)
            out["EEL_extreme"].loc[c2, q] = delta_eel(x, x_var, b)
    return out


def plot_allocations(tab: pd.DataFrame, path: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, col, title in zip(axes, ["pi_asset1", "pi_asset2", "pi_money_market"], ["asset 1", "asset 2", "money market"]):
        for name, ls in (("VaR_0.5%", "--"), ("VE_0.5%,5%^{0,-0.2}", "-")):
            d = tab[tab.risk_measure == name]
            ax.plot(d.nu, d[col], ls, marker="o", label=name)
        ax.set_title(title)
        ax.set_xlabel("$\\nu$")
    axes[0].set_ylabel("fraction of wealth")
    axes[0].legend()
    fig.suptitle("Optimal allocations (Fig. 5, left)")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_distribution(x_ve: np.ndarray, x_var: np.ndarray, path: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    bins = np.linspace(-1.6, 0.0, 33)
    axes[0].hist([x_var, x_ve], bins=bins, label=["VaR$_{0.5\\%}$", "VE$_{0.5\\%,5\\%}^{0,-0.2}$"])
    axes[0].set_xlabel("$X_{\\pi^*}$")
    axes[0].set_ylabel("count (of 1M scenarios)")
    axes[0].set_title("Losses in (-1.6, 0)")
    axes[0].legend()
    sub = slice(None, None, 10)
    axes[1].violinplot([x_var[sub], x_ve[sub]], showmedians=True)
    axes[1].set_xticks([1, 2], ["VaR", "VE"])
    axes[1].set_title("Violin plot")
    axes[2].boxplot([x_var, x_ve], tick_labels=["VaR", "VE"], whis=(0.5, 99.5))
    axes[2].set_title("Boxplot (whiskers: 0.5% / 99.5% quantiles)")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_tail_curves(by_q: pd.DataFrame, by_c2: pd.DataFrame, path: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, df, title in ((axes[0], by_q, "varying q ($c_2=-20\\%$)"), (axes[1], by_c2, "varying $c_2$ ($q=5\\%$)")):
        for col in df.columns:
            ax.plot(df.index, 100 * df[col], label=col)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xlabel("u")
        ax.set_title(title)
        ax.legend()
    axes[0].set_ylabel("$P(X_{VE}\\leq u)-P(X_{VaR}\\leq u)$ (%)")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_contours(grids: dict[str, pd.DataFrame], path: str) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    titles = {
        "D_intermediate": "D(-1.2, -0.4) (%)",
        "EEL_intermediate": "$\\Delta$EEL(-0.4) (%)",
        "D_extreme": "D(-2, -1.2) (%)",
        "EEL_extreme": "$\\Delta$EEL(-1.2) (%)",
    }
    for ax, (key, title) in zip(axes.ravel(), titles.items()):
        g = grids[key]
        cs = ax.contourf(100 * g.columns.values, 100 * g.index.values, 100 * g.values, levels=20, cmap="RdBu_r")
        fig.colorbar(cs, ax=ax)
        ax.set_xlabel("ES level q (%)")
        ax.set_ylabel("$c_2$ (%)")
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main() -> None:
    os.makedirs(C.RESULTS_DIR, exist_ok=True)
    market = make_market()
    solver = Solver(market)
    nu = C.BS_NU
    x_var = market.payoff(solver.var_pi(nu))
    x_ve = market.payoff(solver.ve_pi(nu, C.BS_MAIN_Q, C.BS_MAIN_C2))

    alloc = allocation_table(solver)
    alloc.to_csv(f"{C.RESULTS_DIR}/exp2_allocations.csv", index=False)
    plot_allocations(alloc, f"{C.RESULTS_DIR}/exp2_fig5_allocations.png")
    plot_distribution(x_ve, x_var, f"{C.RESULTS_DIR}/exp2_fig5_distribution.png")

    u = np.linspace(C.BS_TAIL_U_LO, C.BS_TAIL_U_HI, 101)
    by_q, by_c2 = tail_curves(solver, x_var, u)
    plot_tail_curves(by_q, by_c2, f"{C.RESULTS_DIR}/exp2_fig6_tail_differences.png")
    u_sel = [-1.4, -1.3, -1.2, -1.1, -1.0, -0.8, -0.6, -0.4]
    sel = [x for x in u if np.isclose(x, u_sel).any()]
    by_q.loc[sel].join(by_c2.loc[sel]).to_csv(f"{C.RESULTS_DIR}/exp2_fig6_selected_thresholds.csv")

    grids = contour_grids(solver, x_var)
    for key, g in grids.items():
        g.to_csv(f"{C.RESULTS_DIR}/exp2_fig7_{key}.csv")
    plot_contours(grids, f"{C.RESULTS_DIR}/exp2_fig7_contours.png")

    inter = (x_var > -1.2) & (x_var < 0)
    summary = {
        "n_scenarios": int(market.n),
        "mu_hat": [float(v) for v in market.mu],
        "pi_var_nu10": [float(v) for v in solver.var_pi(nu)],
        "pi_ve_nu10_q5_c2m20": [float(v) for v in solver.ve_pi(nu, C.BS_MAIN_Q, C.BS_MAIN_C2)],
        "prob_loss_in_(-1.2,0)_var": float(np.mean(inter)),
        "prob_loss_in_(-1.2,0)_ve": float(np.mean((x_ve > -1.2) & (x_ve < 0))),
        "prob_below_-1.2_var": float(np.mean(x_var <= -1.2)),
        "prob_below_-1.2_ve": float(np.mean(x_ve <= -1.2)),
        "min_x_var": float(x_var.min()),
        "min_x_ve": float(x_ve.min()),
    }
    for c2 in (-0.2,):
        g = grids["D_intermediate"].loc[c2]
        e = grids["EEL_intermediate"].loc[c2]
        summary["D_intermediate_min_q_at_c2=-20%"] = float(g.idxmin())
        summary["D_intermediate_min_value_at_c2=-20%"] = float(g.min())
        summary["EEL_intermediate_min_q_at_c2=-20%"] = float(e.idxmin())
        summary["EEL_intermediate_min_value_at_c2=-20%"] = float(e.min())
    summary["D_intermediate_min_below_c2_-20%"] = float(grids["D_intermediate"].loc[:-0.2].values.min())
    summary["max_abs_D_extreme"] = float(grids["D_extreme"].abs().values.max())
    summary["max_abs_EEL_extreme"] = float(grids["EEL_extreme"].abs().values.max())
    with open(f"{C.RESULTS_DIR}/exp2_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    print(alloc.to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

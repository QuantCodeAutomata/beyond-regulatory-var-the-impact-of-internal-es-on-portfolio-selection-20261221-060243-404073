"""Experiment 3: changes in capital reserves and reported VaR from using the adjusted VaR-ES (Sec. 5.2, Fig. 8, Tab. 1)."""
from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from exp.exp2 import Solver, make_market
from src import config as C
from src.case_study import delta_i, delta_r
from src.scenario_market import ScenarioMarket


def capital_statistics(solver: Solver, q: float, c2: float) -> tuple[float, float]:
    """(Delta_R, Delta_I) of the VE_{0.5%,q}^{0,c2}-optimal portfolio versus the VaR_{0.5%}-optimal one at nu = 10%."""
    m: ScenarioMarket = solver.market
    var_v = m.var_of(m.profile(solver.var_pi(C.BS_NU)))
    prof = m.profile(solver.ve_pi(C.BS_NU, q, c2))
    return delta_r(m.var_of(prof), var_v), delta_i(m.es_of(prof, q), c2, var_v)


def grid_statistics(solver: Solver, qs: tuple[float, ...], c2s: tuple[float, ...]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Delta_R and Delta_I over a (c2 x q) grid."""
    idx, cols = pd.Index(c2s, name="c2"), pd.Index(qs, name="q")
    dr = pd.DataFrame(index=idx, columns=cols, dtype=float)
    di = pd.DataFrame(index=idx, columns=cols, dtype=float)
    for q in qs:
        for c2 in c2s:
            dr.loc[c2, q], di.loc[c2, q] = capital_statistics(solver, q, c2)
    return dr, di


def table1(solver: Solver) -> pd.DataFrame:
    """Tab. 1: (Delta_R, Delta_I) for the q-sweep at c2 = -20% and the c2-sweep at q = 5%."""
    rows = []
    for q in C.BS_TAB1_QS:
        r, i = capital_statistics(solver, q, C.BS_MAIN_C2)
        rows.append(("q-sweep (c2=-20%)", q, C.BS_MAIN_C2, r, i))
    for c2 in C.BS_TAB1_C2S:
        r, i = capital_statistics(solver, C.BS_MAIN_Q, c2)
        rows.append(("c2-sweep (q=5%)", C.BS_MAIN_Q, c2, r, i))
    return pd.DataFrame(rows, columns=["sweep", "q", "c2", "Delta_R", "Delta_I"])


def plot_contours(dr: pd.DataFrame, di: pd.DataFrame, path: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, g, title in ((axes[0], dr, "$\\Delta_R(c_2,q)$ (%)"), (axes[1], di, "$\\Delta_I(c_2,q)$ (%)")):
        cs = ax.contourf(100 * g.columns.values, 100 * g.index.values, 100 * g.values, levels=20, cmap="viridis")
        fig.colorbar(cs, ax=ax)
        ax.set_xlabel("ES level q (%)")
        ax.set_ylabel("$c_2$ (%)")
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def seed_stability(seeds: tuple[int, ...]) -> pd.DataFrame:
    """Table 1 recomputed on independent scenario sets to gauge the Monte Carlo error."""
    frames = []
    for s in seeds:
        t = table1(Solver(make_market(s)))
        t["seed"] = s
        frames.append(t)
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    os.makedirs(C.RESULTS_DIR, exist_ok=True)
    solver = Solver(make_market())
    dr, di = grid_statistics(solver, C.BS_FIG8_QS, C.BS_FIG8_C2S)
    dr.to_csv(f"{C.RESULTS_DIR}/exp3_fig8_delta_R.csv")
    di.to_csv(f"{C.RESULTS_DIR}/exp3_fig8_delta_I.csv")
    plot_contours(dr, di, f"{C.RESULTS_DIR}/exp3_fig8_contours.png")
    tab = table1(solver)
    tab.to_csv(f"{C.RESULTS_DIR}/exp3_table1.csv", index=False)
    stab = seed_stability(C.BS_SEEDS_STABILITY)
    stab.to_csv(f"{C.RESULTS_DIR}/exp3_table1_seed_stability.csv", index=False)
    m = solver.market
    var_v = m.var_of(m.profile(solver.var_pi(C.BS_NU)))
    with open(f"{C.RESULTS_DIR}/exp3_summary.json", "w") as fh:
        json.dump({"VaR_0.5%_of_VaR_optimal": var_v, "pi_VaR_optimal": [float(v) for v in solver.var_pi(C.BS_NU)]}, fh, indent=2)
    print(tab.to_string(index=False))
    print(stab.groupby(["sweep", "q", "c2"])[["Delta_R", "Delta_I"]].agg(["mean", "std"]).to_string())


if __name__ == "__main__":
    main()


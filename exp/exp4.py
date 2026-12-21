"""Experiment 4: adjusted VaR-ES portfolio selection calibrated to 2020 data (Sec. 6, Fig. 9-10, Tab. 2-3)."""
from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.data_loader import load_ohlcv
from data.generate_synthetic import simulate_multivariate_lognormal_returns
from src import config as C
from src.case_study import delta_i, delta_r
from src.empirical_study import annualized_moments, daily_log_returns, table3_moments
from src.multiasset_opt import MultiAssetSolution, solve_multiasset
from src.risk_measures import es_empirical, var_empirical

HALVES = {"H1": C.E4_H1, "H2": C.E4_H2}
UPPER = np.array(C.E4_UPPER_BOUNDS)
VE_LABEL = "VE_0.5%,5%^{0,-5%}"


class HalfYear:
    """Scenarios of one half-year plus memoized optimal portfolios (common random numbers)."""

    def __init__(self, half: str) -> None:
        mean, cov = table3_moments(half)
        self.half = half
        self.returns = simulate_multivariate_lognormal_returns(C.E4_SCENARIOS_RUN, mean, cov, C.SEED)
        self._cache: dict[tuple[float, float, float], MultiAssetSolution] = {}

    def solve(self, nu: float, q: float, c2: float) -> MultiAssetSolution:
        """q = 0 selects VaR_{0.5%}; otherwise VE_{0.5%,q}^{0,c2}."""
        key = (nu, q, c2 if q > 0 else 0.0)
        if key not in self._cache:
            self._cache[key] = solve_multiasset(
                self.returns, UPPER, nu, C.E4_VAR_LEVEL, q, 0.0, key[2],
                n_starts=C.E4_N_STARTS, window=C.E4_GRADIENT_WINDOW,
                search_n=C.E4_SEARCH_SCENARIOS, seed=C.E4_OPT_SEED,
            )
        return self._cache[key]

    def payoff(self, pi: np.ndarray) -> np.ndarray:
        return self.returns @ pi


def capital_row(hy: HalfYear, q: float, c2: float) -> dict[str, float]:
    """Delta_R and Delta_I of the VE-optimal versus the VaR-optimal portfolio at nu = 10% (Sec. 5.2 definitions)."""
    x_v = hy.payoff(hy.solve(C.E4_NU, 0.0, 0.0).pi)
    var_v = var_empirical(x_v, C.E4_VAR_LEVEL)
    x = hy.payoff(hy.solve(C.E4_NU, q, c2).pi)
    var_ve = var_empirical(x, C.E4_VAR_LEVEL)
    es_adj = es_empirical(x, q) - c2
    return {
        "VaR_of_VaR_optimal": var_v,
        "VaR_of_VE_optimal": var_ve,
        "ES_q_minus_c2": es_adj,
        "Delta_R": delta_r(var_ve, var_v),
        "Delta_I": delta_i(es_empirical(x, q), c2, var_v),
    }


def table2(hy: HalfYear) -> pd.DataFrame:
    rows = []
    for q in C.E4_TAB2_QS:
        rows.append({"sweep": "q-sweep (c2=-5%)", "q": q, "c2": C.E4_MAIN_C2, **capital_row(hy, q, C.E4_MAIN_C2)})
    for c2 in C.E4_TAB2_C2S:
        rows.append({"sweep": "c2-sweep (q=5%)", "q": C.E4_MAIN_Q, "c2": c2, **capital_row(hy, C.E4_MAIN_Q, c2)})
    out = pd.DataFrame(rows)
    out.insert(0, "half", hy.half)
    out["Delta_I_minus_Delta_R"] = out["Delta_I"] - out["Delta_R"]
    return out


def allocation_table(hy: HalfYear) -> pd.DataFrame:
    rows = []
    for nu in C.E4_NUS_ALLOCATION:
        for name, q in (("VaR_0.5%", 0.0), (VE_LABEL, C.E4_MAIN_Q)):
            s = hy.solve(nu, q, C.E4_MAIN_C2)
            rows.append({"half": hy.half, "risk_measure": name, "nu": nu, **dict(zip(C.E4_ASSETS, s.pi)),
                         "risk": s.risk, "mean_return": s.mean})
    return pd.DataFrame(rows)


def plot_allocations(tab: pd.DataFrame, path: str) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    for r, half in enumerate(("H1", "H2")):
        for c, name in enumerate(("VaR_0.5%", VE_LABEL)):
            ax = axes[r, c]
            d = tab[(tab.half == half) & (tab.risk_measure == name)]
            for a in C.E4_ASSETS:
                ax.plot(d.nu, d[a], marker="o", label=a)
            ax.set_title(f"{half} 2020, {name}")
            ax.set_ylabel("allocation")
    for ax in axes[1]:
        ax.set_xlabel("$\\nu$")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Optimal allocations vs. $\\nu$ (Fig. 10, left)")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_returns(halves: dict[str, HalfYear], path: str) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for r, (half, hy) in enumerate(halves.items()):
        xs = [hy.payoff(hy.solve(C.E4_NU, 0.0, 0.0).pi),
              hy.payoff(hy.solve(C.E4_NU, C.E4_MAIN_Q, C.E4_MAIN_C2).pi)]
        axes[r, 0].violinplot([x[::10] for x in xs], showmedians=True)
        axes[r, 0].set_xticks([1, 2], ["VaR", "VE"])
        axes[r, 0].set_ylabel("$X_{\\pi^*}$")
        axes[r, 0].set_title(f"{half} 2020: violin plot")
        axes[r, 1].boxplot(xs, tick_labels=["VaR", "VE"], whis=(0.5, 99.5))
        axes[r, 1].set_ylabel("$X_{\\pi^*}$")
        axes[r, 1].set_title(f"{half} 2020: boxplot (whiskers at 0.5%/99.5%)")
    fig.suptitle("Optimal portfolio returns, $\\nu=10\\%$ (Fig. 10, right)")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def proxy_calibration() -> tuple[pd.DataFrame, dict[str, pd.DataFrame], dict]:
    """Daily log-returns of freely available proxies (Fig. 9) and their annualized moments next to Tab. 3."""
    bars, meta = load_ohlcv(list(C.E4_PROXY_TICKERS), "2019-12-01", "2020-12-31")
    closes = bars.pivot(index="date", columns="ticker", values="close")[list(C.E4_PROXY_TICKERS)]
    closes.columns = list(C.E4_ASSETS)
    rets = daily_log_returns(closes, C.E4_ASSETS)
    rows, per_half = [], {}
    for half, (a, b) in HALVES.items():
        r = rets.loc[a:b]
        per_half[half] = r
        mean, cov = annualized_moments(r, C.E4_ANNUALIZATION_DAYS)
        t_mean, t_cov = table3_moments(half)
        for i, asset in enumerate(C.E4_ASSETS):
            rows.append({"half": half, "asset": asset, "proxy_ticker": C.E4_PROXY_TICKERS[i], "n_days": len(r),
                         "proxy_mean": mean[i], "table3_mean": t_mean[i],
                         "proxy_var": cov[i, i], "table3_var": t_cov[i, i]})
    return pd.DataFrame(rows), per_half, meta


def plot_boxplots(per_half: dict[str, pd.DataFrame], path: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    for ax, (half, r) in zip(axes, per_half.items()):
        ax.boxplot([100 * r[a].values for a in C.E4_ASSETS], tick_labels=C.E4_ASSETS)
        ax.set_title(f"{half} 2020 (proxy series)")
        ax.set_yscale("symlog", linthresh=1.0)
        ax.tick_params(axis="x", labelrotation=20)
    axes[0].set_ylabel("daily log-return (%)")
    fig.suptitle("Daily log-returns (Fig. 9)")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main() -> None:
    os.makedirs(C.RESULTS_DIR, exist_ok=True)
    mom, per_half, meta = proxy_calibration()
    mom.to_csv(f"{C.RESULTS_DIR}/exp4_proxy_vs_table3_moments.csv", index=False)
    plot_boxplots(per_half, f"{C.RESULTS_DIR}/exp4_fig9_boxplots.png")
    print(mom.to_string(index=False))
    print("failed:", meta["failed"], "non-massive:", meta["non_massive_source"])

    halves = {h: HalfYear(h) for h in HALVES}
    t2 = pd.concat([table2(hy) for hy in halves.values()], ignore_index=True)
    t2.to_csv(f"{C.RESULTS_DIR}/exp4_table2.csv", index=False)
    print(t2.to_string(index=False))
    alloc = pd.concat([allocation_table(hy) for hy in halves.values()], ignore_index=True)
    alloc.to_csv(f"{C.RESULTS_DIR}/exp4_fig10_allocations.csv", index=False)
    plot_allocations(alloc, f"{C.RESULTS_DIR}/exp4_fig10_allocations.png")
    plot_returns(halves, f"{C.RESULTS_DIR}/exp4_fig10_returns.png")
    print(alloc.round(3).to_string(index=False))
    with open(f"{C.RESULTS_DIR}/exp4_summary.json", "w") as fh:
        json.dump({"proxy_ticker_sources": {d["ticker"]: d["data_source"] for d in meta["ticker_details"]},
                   "proxy_warnings": meta["warnings"], "n_scenarios": C.E4_SCENARIOS_RUN}, fh, indent=2)


if __name__ == "__main__":
    main()

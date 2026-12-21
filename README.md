# Beyond Regulatory VaR: The Impact of Internal ES on Portfolio Selection

Paper: J. Alexander, C. Laudagé, J. Sass, *Beyond Regulatory VaR: The Impact of Internal ES on Portfolio Selection*.

Replication of the numerical experiments with the adjusted VaR-ES risk measure
`VE_{p,q}^{c1,c2}(X) = max{VaR_p(X) - c1, ES_q(X) - c2}`.

| Experiment | Paper | Script |
|---|---|---|
| Scalarization vs. epsilon-constraint portfolio selection, lognormal market | Sec. 4, Fig. 3 | `exp/exp1.py` |
| Solvency II-inspired case study, stressed Black-Scholes market | Sec. 5.1, Fig. 5-7 | `exp/exp2.py` |
| Changes in capital reserves and reported VaR | Sec. 5.2, Fig. 8, Tab. 1 | `exp/exp3.py` |
| Empirical study with 2020 data (crisis vs. post-crisis calibration) | Sec. 6, Fig. 9-10, Tab. 2-3 | `exp/exp4.py` |
| Adjusted VaR-ES arbitrage regions | Fig. 2 | `exp/exp5.py` |

Findings, deviations and paper comparison: `results/RESULTS.md`.

## Layout
- `src/` risk measures, lognormal market, scenario-based optimizers, case-study statistics, arbitrage classification, `config.py` (all parameters).
- `exp/` one script per experiment; each writes tables (`.csv`, `.json`) and static figures (`.png`) to `results/`.
- `data/` `data_loader.py` (QuantX Dataloader REST client, used for the proxy series of Fig. 9) and `generate_synthetic.py` (simulated markets).
- `tests/` pytest suite; tests marked `market_data` need API keys.

## Setup and commands
    pip install -r requirements.txt
    cp .env.example .env        # fill in DATALOADER_API_KEY and MASSIVE_API_KEY (only exp4 Fig. 9 needs them)
    python -m pytest -m "not market_data"
    python -m pytest -m market_data
    python -m exp.exp1
    python -m exp.exp5
    python -m exp.exp2
    python -m exp.exp3
    python -m exp.exp4
    ./reproduce.sh              # tests and all experiments

All experiments run with the paper configuration (1,000,000 scenarios, full grids); no `--full` switch is needed.

## Data
The optimization in Sec. 6 uses the annualized moments of Tab. 3 of the paper. Fig. 9 is drawn from proxy series (`X:BTCUSD`, `BIL`, `SPY`,
`RWO`, `BWX`) loaded through the QuantX Dataloader; the paper's ESTR and FTSE indices are licensed. Downloads are cached outside the repository.

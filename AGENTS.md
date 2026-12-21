# Guide for coding agents

Implements the numerical experiments of J. Alexander, C. Laudagé, J. Sass, *Beyond Regulatory VaR: The Impact of Internal ES on Portfolio
Selection* (adjusted VaR-ES `VE_{p,q}^{c1,c2}`): Fig. 2, Fig. 3, Fig. 5-10, Tab. 1-3.

## Layout
- `src/` flat library modules; all parameters live in `src/config.py` (module-level variables with source comments).
  `risk_measures.py` (empirical VaR/ES/VE, lognormal formulas), `lognormal_market.py` (Sec. 4), `scenario_market.py` and `case_study.py`
  (two-asset market, Sec. 5), `multiasset_opt.py` and `empirical_study.py` (Sec. 6), `arbitrage.py` (Fig. 2).
- `exp/exp1..exp5.py` experiments, run from the repository root as `python -m exp.expN`; they overwrite the files in `results/`.
- `data/data_loader.py` loads OHLCV bars only via the QuantX Dataloader; `data/generate_synthetic.py` simulates the markets.
- `tests/` pytest suite. `results/RESULTS.md` holds the paper comparison.

## Commands
    pip install -r requirements.txt
    python -m pytest -m "not market_data"     # no API keys needed
    python -m pytest -m market_data           # needs DATALOADER_API_KEY and MASSIVE_API_KEY
    ./reproduce.sh                            # tests plus all experiments in the paper configuration

## Conventions
- Parameters only in `src/config.py`; data only through `data/`; API keys only in an uncommitted `.env` (see `.env.example`).
- Never commit downloaded data, caches (kept in `/tmp`), market-derived time series or `.html` plots; `results/` holds aggregate tables and `.png` figures.
- After a rerun the experiment commands overwrite `results/`; check the numbers and verdicts in `results/RESULTS.md` against the new files and update them by hand.

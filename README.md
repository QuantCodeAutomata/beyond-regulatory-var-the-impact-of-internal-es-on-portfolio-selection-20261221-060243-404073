# Beyond Regulatory VaR: The Impact of Internal ES on Portfolio Selection

Authors: J. Alexander, C. Laudagé, J. Sass.

Replication of the numerical experiments with the adjusted VaR-ES risk measure
VE_{p,q}^{c1,c2}(X) = max{VaR_p(X) - c1, ES_q(X) - c2}.

## Commands
    pip install -r requirements.txt
    python -m pytest -m "not market_data"
    python -m exp.exp1
    python -m exp.exp5

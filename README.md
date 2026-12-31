# Portfolio risk simulator (Monte Carlo)

How much could a set of stocks lose, and can that estimate be trusted?

![tests](https://github.com/hisir-sys/monte-carlo-stock-simulater/actions/workflows/tests.yml/badge.svg)

## Features
- Web dashboard: pick stocks (e.g. `TCS.NS`, `AAPL`), shares and time horizon
- Correlated multi-stock simulation (Cholesky decomposition)
- VaR and CVaR
- Walk-forward backtest of three 1-day VaR methods with the Kupiec test
- Single-stock comparison of GBM and block bootstrap
- A small neural network written from scratch in NumPy

## Run
    pip install -r requirements.txt
    streamlit run app.py               # dashboard
    python backtest.py --ticker AAPL   # test the risk estimate
    python sim.py                      # single stock, demo data
    python nn.py                       # neural network experiment
    python -m pytest

## Method
| Part | How |
|---|---|
| Portfolio | Daily log returns drawn from a multivariate normal fitted to history; buy and hold |
| Backtest | Each day's VaR uses only the previous 250 days |
| Kupiec test | Checks whether the number of breaches matches the promised 5% |

## Limits
The portfolio model assumes normal returns, so it can understate extreme losses.
The past may not resemble the future. A learning project, not financial advice.

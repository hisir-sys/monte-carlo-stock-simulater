# Monte Carlo stock simulator

Simulates thousands of possible price paths and measures downside risk.

## Run
    pip install -r requirements.txt
    python sim.py                      # demo (synthetic) data
    python sim.py --csv prices.csv     # CSV with a Close column, oldest first
    python -m pytest

## Method
- GBM: ln(S[t+1]/S[t]) = (mu - sigma^2/2)dt + sigma*sqrt(dt)*Z
- Block bootstrap: resamples 5-day blocks of real returns
- VaR 95: the loss exceeded in 5% of paths. CVaR 95: average loss in that worst 5%

## Limits
Assumes the future resembles the sample. Drift estimates are very uncertain.
This is a learning project, not financial advice.

## Also here
- `python nn.py`: a neural network written from scratch in NumPy
- [LEARNING.md](LEARNING.md): every concept explained from zero

"""Would yesterday's risk estimate have been right? Test it on history."""
import argparse
from math import erfc, log, sqrt
from statistics import NormalDist
import numpy as np
import data
import sim


def var_historical(past, level):
    return -np.quantile(past, 1 - level)


def var_normal(past, level):
    return -(past.mean() + past.std(ddof=1) * NormalDist().inv_cdf(1 - level))


def var_ewma(past, level, decay=0.94):
    """Recent days count more, so it reacts when markets turn wild."""
    weights = decay ** np.arange(len(past))[::-1]
    variance = weights @ past**2 / weights.sum()
    return -sqrt(variance) * NormalDist().inv_cdf(1 - level)


METHODS = {"historical": var_historical, "normal": var_normal, "ewma": var_ewma}


def kupiec(breaches, n, p):
    """p-value: is the number of breaches consistent with the promised rate p?"""
    def loglik(q):
        return ((n - breaches) * log(1 - q) if n > breaches else 0) + (breaches * log(q) if breaches else 0)
    lr = max(0.0, -2 * (loglik(p) - loglik(breaches / n)))
    return erfc(sqrt(lr / 2))  # chi-square with 1 degree of freedom


def run(returns, level=0.95, window=250):
    """Walk through time. Each day uses only the `window` days before it."""
    n = len(returns) - window
    if n <= 0:
        raise ValueError("not enough history for this window")
    out = {}
    for name, method in METHODS.items():
        hits = sum(returns[t] < -method(returns[t - window:t], level) for t in range(window, len(returns)))
        out[name] = {"days": n, "breaches": int(hits), "expected": n * (1 - level),
                     "p_value": kupiec(int(hits), n, 1 - level)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ticker", help="e.g. AAPL or TCS.NS (default: demo data)")
    ap.add_argument("--level", type=float, default=0.95)
    a = ap.parse_args()
    prices = data.download([a.ticker], "5y").iloc[:, 0] if a.ticker else data.demo().iloc[:, 0]
    print(a.ticker or "DEMO DATA")
    for name, r in run(sim.log_returns(prices.to_numpy()), a.level).items():
        verdict = "rejected" if r["p_value"] < 0.05 else "not rejected"
        print(f"{name:11s} breaches={r['breaches']} expected={r['expected']:.0f} "
              f"p={r['p_value']:.2f} ({verdict})")


if __name__ == "__main__":
    main()

"""Monte Carlo stock price simulator: GBM vs historical bootstrap."""
import argparse
import csv
import numpy as np

DAYS_PER_YEAR = 252  # trading days


def load_prices(path):
    """Read the 'Close' column of a CSV ordered oldest to newest."""
    with open(path, newline="") as f:
        prices = [float(r["Close"]) for r in csv.DictReader(f) if r["Close"] not in ("", "null")]
    if len(prices) < 30 or min(prices) <= 0:
        raise ValueError("need at least 30 positive closing prices")
    return np.array(prices)


def log_returns(prices):
    # Log returns add up over time: ln(P2/P0) = ln(P1/P0) + ln(P2/P1)
    return np.diff(np.log(prices))


def estimate(returns):
    """Annualised drift (mu) and volatility (sigma) from daily log returns."""
    sigma = returns.std(ddof=1) * np.sqrt(DAYS_PER_YEAR)
    # mean log return = (mu - sigma^2 / 2) * dt, so add the half-variance back
    mu = returns.mean() * DAYS_PER_YEAR + 0.5 * sigma**2
    return mu, sigma


def simulate_gbm(s0, mu, sigma, days, paths, rng):
    """Geometric Brownian motion. Returns an array of shape (paths, days + 1)."""
    dt = 1 / DAYS_PER_YEAR
    z = rng.standard_normal((paths, days))
    steps = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z
    return _to_prices(s0, steps)


def simulate_bootstrap(s0, returns, days, paths, rng, block=5):
    """Resample real return blocks: keeps fat tails and some volatility clustering."""
    n_blocks = -(-days // block)  # ceiling division
    starts = rng.integers(0, len(returns) - block + 1, size=(paths, n_blocks))
    idx = (starts[..., None] + np.arange(block)).reshape(paths, -1)[:, :days]
    return _to_prices(s0, returns[idx])


def _to_prices(s0, steps):
    cum = np.cumsum(steps, axis=1)
    return s0 * np.exp(np.hstack([np.zeros((len(steps), 1)), cum]))


def risk(paths, level=0.95):
    """VaR and CVaR of the end-of-horizon loss, as fractions of the start price."""
    losses = 1 - paths[:, -1] / paths[:, 0]
    var = np.quantile(losses, level)
    cvar = losses[losses >= var].mean()
    return var, cvar


def demo_prices(rng, n=750):
    """Fake data with fat tails (Student-t), so the program runs without a download."""
    r = 0.0004 + 0.012 * rng.standard_t(4, n) / np.sqrt(2)
    return 100 * np.exp(np.cumsum(r))


def plot(results, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, (name, p) in zip(axes, results.items()):
        lo, mid, hi = np.percentile(p, [5, 50, 95], axis=0)
        ax.plot(p[:100].T, lw=0.5, alpha=0.2)
        ax.fill_between(range(len(mid)), lo, hi, alpha=0.25, color="black", label="5-95% band")
        ax.plot(mid, color="black", label="median")
        ax.set_title(name)
        ax.set_xlabel("trading days")
        ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=130)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", help="price file with a Close column (default: demo data)")
    ap.add_argument("--days", type=int, default=252)
    ap.add_argument("--paths", type=int, default=20_000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--plot", default="simulation.png")
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    prices = load_prices(a.csv) if a.csv else demo_prices(rng)
    r = log_returns(prices)
    mu, sigma = estimate(r)
    s0 = prices[-1]
    print(f"{'DEMO DATA ' if not a.csv else ''}start={s0:.2f} mu={mu:.1%} sigma={sigma:.1%}")

    results = {
        "GBM": simulate_gbm(s0, mu, sigma, a.days, a.paths, rng),
        "Bootstrap": simulate_bootstrap(s0, r, a.days, a.paths, rng),
    }
    for name, p in results.items():
        var, cvar = risk(p)
        print(f"{name:9s} median={np.median(p[:, -1]):.2f} "
              f"P(loss)={(p[:, -1] < s0).mean():.1%} VaR95={var:.1%} CVaR95={cvar:.1%}")
    plot(results, a.plot)
    print("saved", a.plot)


if __name__ == "__main__":
    main()

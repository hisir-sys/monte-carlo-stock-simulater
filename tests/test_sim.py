import numpy as np
import sim


def test_gbm_matches_theory():
    p = sim.simulate_gbm(100, 0.08, 0.2, 252, 100_000, np.random.default_rng(1))
    end = p[:, -1]
    assert abs(end.mean() - 100 * np.exp(0.08)) < 0.5      # E[S_T] = S0 * e^(mu T)
    assert abs(np.median(end) - 100 * np.exp(0.06)) < 0.5  # median uses mu - sigma^2/2


def test_estimate_recovers_parameters():
    p = sim.simulate_gbm(100, 0.1, 0.3, 200_000, 1, np.random.default_rng(2))[0]
    mu, sigma = sim.estimate(sim.log_returns(p))
    assert abs(sigma - 0.3) < 0.005
    assert abs(mu - 0.1) < 0.03  # drift is far noisier than volatility


def test_bootstrap_and_risk():
    rng = np.random.default_rng(3)
    p = sim.simulate_bootstrap(50, rng.normal(0, 0.01, 500), 23, 1000, rng)
    assert p.shape == (1000, 24) and (p > 0).all() and (p[:, 0] == 50).all()
    var, cvar = sim.risk(p)
    assert cvar >= var

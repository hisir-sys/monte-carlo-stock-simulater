"""A neural network from scratch: can it predict tomorrow's return from the last 10?"""
import argparse
import numpy as np
import sim

WINDOW = 10  # days of history the network sees


def make_dataset(returns, window=WINDOW):
    """Each row of X is `window` past returns; y is the return that came next."""
    X = np.lib.stride_tricks.sliding_window_view(returns, window)[:-1]
    y = returns[window:, None]
    return X, y


def init(n_in, n_hidden, rng):
    return {
        "W1": rng.normal(0, 1 / np.sqrt(n_in), (n_in, n_hidden)),
        "b1": np.zeros(n_hidden),
        "W2": rng.normal(0, 1 / np.sqrt(n_hidden), (n_hidden, 1)),
        "b2": np.zeros(1),
    }


def forward(p, X):
    h = np.tanh(X @ p["W1"] + p["b1"])  # hidden layer
    out = h @ p["W2"] + p["b2"]         # output layer
    return out, h


def mse(p, X, y):
    return float(np.mean((forward(p, X)[0] - y) ** 2))


def backward(p, X, y):
    """Gradient of the mean squared error for every weight (the chain rule)."""
    out, h = forward(p, X)
    d_out = 2 * (out - y) / len(X)
    d_h = (d_out @ p["W2"].T) * (1 - h**2)  # derivative of tanh is 1 - tanh^2
    return {
        "W1": X.T @ d_h,
        "b1": d_h.sum(axis=0),
        "W2": h.T @ d_out,
        "b2": d_out.sum(axis=0),
    }


def train(p, X, y, rng, epochs=200, lr=0.01, batch=32):
    for _ in range(epochs):
        order = rng.permutation(len(X))
        for i in range(0, len(X), batch):
            j = order[i:i + batch]
            grads = backward(p, X[j], y[j])
            for k in p:
                p[k] -= lr * grads[k]  # step downhill
    return p


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    prices = sim.load_prices(a.csv) if a.csv else sim.demo_prices(rng)
    X, y = make_dataset(sim.log_returns(prices))

    cut = int(0.8 * len(X))  # split by time: never train on the future
    mean, std = X[:cut].mean(), X[:cut].std()  # scaling from training data only
    X, y = (X - mean) / std, (y - mean) / std

    p = train(init(WINDOW, 16, rng), X[:cut], y[:cut], rng)
    print(f"train MSE     {mse(p, X[:cut], y[:cut]):.3f}")
    print(f"test MSE      {mse(p, X[cut:], y[cut:]):.3f}")
    print(f"baseline MSE  {np.mean((y[cut:] - y[:cut].mean()) ** 2):.3f}  (always guess the average)")


if __name__ == "__main__":
    main()

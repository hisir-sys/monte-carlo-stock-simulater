import numpy as np
import nn


def test_backprop_matches_numerical_gradient():
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(8, 4)), rng.normal(size=(8, 1))
    p = nn.init(4, 3, rng)
    grads, eps = nn.backward(p, X, y), 1e-6
    for k in p:
        for i in np.ndindex(p[k].shape):
            old = p[k][i]
            p[k][i] = old + eps
            up = nn.mse(p, X, y)
            p[k][i] = old - eps
            down = nn.mse(p, X, y)
            p[k][i] = old
            assert abs((up - down) / (2 * eps) - grads[k][i]) < 1e-5


def test_dataset_has_no_lookahead():
    X, y = nn.make_dataset(np.arange(20.0), 5)
    assert len(X) == len(y) == 15
    assert (y[:, 0] == X[:, -1] + 1).all()

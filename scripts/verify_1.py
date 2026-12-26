from itertools import product

import numpy as np

rng = np.random.default_rng(42)


def root(x):
    p = np.exp(x - x.max())
    return np.sqrt(p / p.sum())


certified = 0
for _ in range(2000):
    x = rng.normal(size=(2, 5))
    y = x + rng.choice([0.005, 0.05, 0.5]) * rng.normal(size=x.shape)
    p, s = [np.stack([root(v) for v in z]) for z in (x, y)]
    e = s - p
    b = rng.choice([0.0, 0.25, 1.0, 4.0])
    a = 1 + 4 * b
    c, v = e.mean(0), (e[1] - e[0]) / 2
    loss = (e * e).sum() / 2 + b * ((e[1] - e[0]) ** 2).sum()
    assert np.isclose(loss, c @ c + a * (v @ v))
    mu = np.diff(np.sort(p)[:, -2:], axis=1).ravel()
    u = min(1.0, 2 * (1 + 1 / a) * loss / (mu**2).min())
    direct = min(1.0, (2 * (e * e).sum(1) / mu**2).max())
    flip = int(np.any(p.argmax(1) != s.argmax(1)))
    assert flip <= direct + 1e-12 and direct <= u + 1e-12
    certified += int(u < 1)
print("pairs=2000 certified=", certified)

K = np.array([2, 4, 8])
P = list(product(range(3), repeat=4))
slots = np.array([K[list(m)].sum() for m in P] + [64])
for _ in range(500):
    C = rng.random((4, 3))
    pred = np.array([C[np.arange(4), list(m)].mean() for m in P] + [0.0])
    true = np.clip(pred + rng.uniform(-0.04, 0.04, len(pred)), 0, 1)
    true[-1] = 0.0
    delta = abs(true - pred).max()
    eps = rng.uniform(0.1, 0.8)
    lo = slots[true <= eps].min()
    hi = slots[true <= eps - 2 * delta].min()
    selected = slots[pred + delta <= eps].min()
    assert lo <= selected <= hi
print("budget intervals=500")

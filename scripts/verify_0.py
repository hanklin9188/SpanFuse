import itertools

import numpy as np

rng = np.random.default_rng(20261225)
norm = np.linalg.norm


def softmax(x):
    y = np.exp(x - x.max())
    return y / y.sum()


def solve(C, K):
    table = {0: (0.0, ())}
    for row in C:
        nxt = {}
        for s, (v, path) in table.items():
            for k, c in zip(K, row):
                cand = (v + c, path + (k,))
                nxt[s + k] = min(nxt.get(s + k, (float("inf"), ())), cand)
        table = nxt
    return table


checks = 0
cert = 0
for _ in range(100):
    J = rng.normal(size=(9, 5))
    v = rng.normal(size=5)
    x = rng.normal(size=9)
    p = softmax(x)
    F = np.diag(p) - np.outer(p, p)
    G = J.T @ F @ J / 4
    h = 1e-5
    d = (np.sqrt(softmax(x + h * (J @ v))) - np.sqrt(softmax(x - h * (J @ v)))) / (
        2 * h
    )
    assert np.isclose(d @ d, v @ G @ v, rtol=1e-7, atol=1e-9)
    a, b = rng.normal(size=(2, 9))
    for strength in (0.01, 0.5, 2.0):
        u, w = rng.normal(size=(2, 9))
        t0, t1 = np.sqrt(softmax(a)), np.sqrt(softmax(b))
        s0 = np.sqrt(softmax(a + strength * u))
        s1 = np.sqrt(softmax(b + strength * w))
        e0, e1 = s0 - t0, s1 - t1
        delta = (s1 - s0) - (t1 - t0)
        assert np.allclose(e1 - e0, delta)
        assert e1 @ e1 <= 2 * (e0 @ e0 + delta @ delta) + 1e-12
        mu = np.sort(t1)[-1] - np.sort(t1)[-2]
        if norm(e0) + norm(delta) < mu / np.sqrt(2):
            cert += 1
            assert s1.argmax() == t1.argmax()
    A = rng.normal(size=(12, 7))
    U, sv, V = np.linalg.svd(A, full_matrices=False)
    R = (U[:, :3] * sv[:3]) @ V[:3]
    assert np.isclose(norm(A - R) ** 2, sum(sv[3:] ** 2))
    K = (2, 4, 8)
    C = rng.random((4, 3))
    dp = solve(C, K)
    ref = {}
    for ix in itertools.product(range(3), repeat=4):
        s = sum(K[i] for i in ix)
        loss = sum(row[i] for row, i in zip(C, ix))
        ref[s] = min(ref.get(s, np.inf), loss)
    assert dp.keys() == ref.keys()
    for s, (loss, path) in dp.items():
        assert sum(path) == s and np.isclose(loss, ref[s])
        checks += 1
print("Fisher=100 pairs=300 certified=%d SVD=100 DP=%d" % (cert, checks))

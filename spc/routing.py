import itertools
import math

import numpy as np
import torch as t
from torch import nn
from torch.nn import functional as F

K = (1, 2, 4, 8, 16, 32, 64)


def lengths(n, L):
    return [min(L, n - i) for i in range(0, n, L)]


def uniform(n, L, r):
    return tuple(
        1 if i == 1 else max(k for k in K if k <= max(2, i // r)) for i in lengths(n, L)
    )


def solve(cost, lens):
    table = {0: (0.0, ())}
    for row, n in zip(cost, lens, strict=True):
        nxt = {}
        for m, (v, path) in table.items():
            for k, x in zip(K, row, strict=True):
                if k > n or (k == 1 and n > 1):
                    continue
                nxt[m + k] = min(
                    nxt.get(m + k, (math.inf, ())),
                    (v + float(x) / len(lens), path + (k,)),
                )
        table = nxt
    return table


def slack(residuals, alpha):
    j = math.ceil((len(residuals) + 1) * (1 - alpha))
    return max(0.0, sorted(residuals)[j - 1]) if j <= len(residuals) else math.inf


def risks(a, b, y, beta=1.0):
    p = (a.double().log_softmax(-1) * 0.5).exp()
    e = (b.double().log_softmax(-1) * 0.5).exp() - p
    d = e.square().sum(-1)
    point = d.mean()
    delta = (e[1] - e[0]).square().sum()
    loss = point + beta * delta
    mu = -p.topk(2).values.diff().flatten()
    tied = mu.min() <= 0
    common = (
        1.0
        if tied
        else min(1.0, float(2 * (1 + 1 / (1 + 4 * beta)) * loss / mu.min().square()))
    )
    direct = 1.0 if tied else min(1.0, float((2 * d / mu.square()).max()))
    flip = float((a.argmax(-1) != b.argmax(-1)).any())
    if flip > direct + 1e-7 or direct > common + 1e-7:
        raise ArithmeticError("certificate")
    return dict(
        point=float(point),
        delta=float(delta),
        loss=float(loss),
        common=common,
        direct=direct,
        flip=flip,
        nll=float(F.cross_entropy(b, y)),
        kl=float(F.kl_div(b.log_softmax(-1), a.softmax(-1), reduction="batchmean")),
    )


class Head(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, 128), nn.SiLU(), nn.Linear(128, 6), nn.Softplus()
        )

    def forward(self, x):
        y = self.net(x)
        return t.cat([y[:, :1], y], 1)


def predict(head, x, plans):
    values = head(x)
    idx = t.tensor([[K.index(k) for k in p] for p in plans], device=x.device)
    return values.gather(1, idx.T).mean(0)


def fit(samples, dev, key, c):
    def y(s):
        return t.tensor([v[key] for v in s[2]], dtype=t.float32)

    t.manual_seed(42)
    model = Head(samples[0][0].size(1))
    opt = t.optim.AdamW(model.parameters(), lr=5e-4)
    scale = t.cat([y(s) for s in samples]).std().clamp_min(0.01)
    ds = t.cat([t.pdist(y(s)[:, None]) for s in dev])
    temp = ds[ds > 1e-6].median().nan_to_num(0.01).clamp_min(1e-4)
    for _ in range(c["epochs"]):
        for s in samples:
            a = y(s)
            b = predict(model, *s[:2])
            diff = a[:, None] - a
            valid = diff.abs() > 1e-6
            loss = F.huber_loss(b / scale, a / scale)
            if valid.any():
                loss = (
                    loss
                    + 0.1
                    * F.softplus((-diff.sign() * (b[:, None] - b) / temp)[valid]).mean()
                )
            opt.zero_grad()
            loss.backward()
            t.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    return model.eval().requires_grad_(False)


def menus(head, x, lens):
    table = solve(head(x).tolist(), lens)
    return [
        table[m]
        for m in sorted({sum(max(1, min(i, k)) for i in lens) for k in K[1:]})
        if m in table
    ]


def allocate(menu, q, eps):
    return next((p for score, p in menu if score + q <= eps), None)


def audit81(plans, real, pred, epsilon):
    assert len(plans) == 81
    truth = np.r_[real, 0.0]
    est = np.r_[pred, 0.0]
    sizes = np.r_[np.sum(plans, 1), 512]
    delta = float(abs(est - truth).max())
    pos = {p: i for i, p in enumerate(plans)}

    def D(*short):
        return real[pos[tuple(8 if j in short else 32 for j in range(4))]]

    interactions = [
        D(i, j) - D(i) - D(j) + D() for i, j in itertools.combinations(range(4), 2)
    ]
    result = dict(
        max_error=delta, interactions=interactions, applicable=epsilon >= 2 * delta
    )
    if result["applicable"]:
        lo = sizes[truth <= epsilon].min()
        hi = sizes[truth <= epsilon - 2 * delta].min()
        selected = sizes[est + delta <= epsilon].min()
        assert lo <= selected <= hi
        result.update(lo=int(lo), hi=int(hi), selected=int(selected))
    regrets = []
    for n in sorted(set(sizes[:-1])):
        indices = np.flatnonzero(sizes[:-1] == n)
        regret = float(truth[indices[est[indices].argmin()]] - min(truth[indices]))
        assert regret <= 2 * delta + 1e-6
        regrets.append(regret)
    from scipy.stats import spearmanr

    rank = spearmanr(real, pred).statistic if np.ptp(real) and np.ptp(pred) else None
    return dict(result, mean_regret=float(np.mean(regrets)), rank=rank)


@t.no_grad()
def exact_plan(cost, lens, budget):
    """Exact on-device DP, iterating backwards for lexicographic tie breaking."""
    if budget < 1 or cost.shape != (len(lens), len(K)):
        raise ValueError("shape/budget")
    dev = cost.device
    # skip odd columns for full segments
    step = 1 if 1 in lens else 2
    if budget % step:
        raise ValueError("unreachable budget")
    k = t.tensor(K, device=dev)
    states = t.arange(0, budget + 1, step, device=dev)
    src = states[None, :] - k[:, None]
    valid = src >= 0
    src = src.clamp_min(0) // step
    n = t.tensor(lens, device=dev)[:, None]
    allowed = (k <= n) & ((k > 1) | (n == 1))
    c = cost.double().masked_fill(~allowed, t.inf)
    values = t.where(states == 0, 0.0, t.inf).double()
    parents = []
    for row in reversed(c.unbind()):
        choices = (values[src] + row[:, None]).masked_fill(~valid, t.inf)
        values, arg = choices.min(0)
        parents.append(arg)
    cur = states[-1]
    path = []
    for arg in reversed(parents):
        length = k.gather(0, arg.gather(0, (cur // step).view(1)))
        path.append(length)
        cur = cur - length[0]
    out = tuple(t.cat(path).tolist())
    if sum(out) != budget or any(
        m > n or (m == 1 and n != 1) for m, n in zip(out, lens)
    ):
        raise ValueError("unreachable budget")
    return out

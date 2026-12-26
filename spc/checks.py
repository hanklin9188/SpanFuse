import itertools

import torch as t

from .data import groups
from .model import gather
from .routing import K, slack, solve, uniform
from .train import paired


def verify(r, enc):
    for i, p in enumerate(groups(r.tok, "audit", 2 if r.tiny else 32, 4, enc.L)[::2]):
        ids = t.tensor([p.docs[0]], device=r.device)
        with t.no_grad():
            a = r.model(input_ids=ids, logits_to_keep=1, use_cache=False).logits
            b = r.model(
                inputs_embeds=r.embed(ids), logits_to_keep=1, use_cache=False
            ).logits
            t.testing.assert_close(a, b)
    plan = uniform(len(p.docs[0]), enc.L, 2)

    def grad(replay):
        enc.zero_grad()
        paired(r, enc, p, plan, "pair", 1.0, replay=replay)
        return t.cat([v.grad.flatten() for v in enc.parameters() if v.grad is not None])

    x = grad(False)
    y = grad(True)
    assert t.isfinite(x).all() and x.norm() > 0 and (x - y).norm() / x.norm() < 0.02
    z = r.encode(enc, p.docs[0] + [1])[0]
    assert len(gather(z, plan + (1,))) == sum(plan) + 1
    assert slack([0] * 3, 0.05) == float("inf")
    costs = t.rand(4, 7).tolist()
    table = solve(costs, [8] * 4)
    for plan in itertools.product([2, 4, 8], repeat=4):
        assert (
            table[sum(plan)][0]
            <= sum(row[K.index(k)] for row, k in zip(costs, plan)) / 4 + 1e-7
        )
    print(
        "P0 passed",
        len(r.labels),
        r.embed.weight.shape,
        float((x - y).norm() / x.norm()),
    )

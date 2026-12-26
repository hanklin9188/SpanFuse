"""Protect one original occurrence of every distinct local phrase when it fits."""

import torch as t
from spc.routing import uniform
from spc.v2.encoder import compress
from .evidence import keep


def route(ids, budget, window=12, prior=None):
    n = len(ids)
    if not 1 <= budget <= n:
        raise ValueError("slot budget")
    w = min(n, window)
    seen = set()
    union = []
    for i in range(n - w + 1):
        key = tuple(ids[i : i + w])
        if key in seen:
            continue
        seen.add(key)
        union.extend(range(max(i, union[-1] + 1 if union else 0), i + w))
        if len(union) > budget:
            break
    if len(union) <= budget:
        # Preserve absolute order and exactly match the slot count.
        chosen = set(union)
        for i in range(n):
            if len(chosen) == budget:
                break
            chosen.add(i)
        return sorted(chosen), True
    # The dictionary cannot fit. Protect separate contiguous runs with high
    # distinct-token mass. Use the same number of original slots for controls.
    from collections import Counter

    freq = Counter(ids)
    hard = budget // 8
    if hard == 0:
        return [], False
    length = min(hard, w)

    # Maximize the retained intervention weight on fixed-size blocks. Choose an offset by comparing complete, non-overlapping tilings.
    def weight(x):
        return (prior[x] if prior is not None and x < len(prior) else 1.0) / freq[x]

    wts = [weight(x) for x in ids]
    prefix = [0.0]
    for val in wts:
        prefix.append(prefix[-1] + val)

    def tile(offset):
        rank = sorted(
            range(offset, n - length + 1, length),
            key=lambda i: prefix[i] - prefix[i + length],
        )
        return sum(prefix[j + length] - prefix[j] for j in rank[: hard // length]), rank

    _, groups = max(
        (tile(i) for i in (0, length // 2, (n - length) % length)), key=lambda x: x[0]
    )
    chosen = sorted(j for i in groups[: hard // length] for j in range(i, i + length))
    return chosen, False


def encode(r, enc, ids, ratio=8, policy="coverage"):
    if enc is None:
        return r.emb(ids), dict(slots=len(ids), hard=len(ids), complete=False)
    plan = uniform(len(ids), enc.L, ratio)
    cost = sum(plan)
    ix, complete = (
        ([], False)
        if policy == "soft"
        else route(
            ids, cost, prior=None if policy == "rare" else getattr(r, "prior", None)
        )
    )
    if policy == "middle":
        offset = (len(ids) - len(ix)) // 2
        ix = list(range(offset, offset + len(ix)))
        complete = False
    raw = r.emb(ids)
    if len(ix) == cost:
        z = raw.index_select(0, t.tensor(ix, device=r.device))
    else:
        z = compress(enc, raw, ratio)
        if ix:
            soft = keep(plan, cost - len(ix))
            z = t.cat(
                [
                    z.index_select(0, t.tensor(soft, device=r.device)),
                    raw.index_select(0, t.tensor(ix, device=r.device)),
                ]
            )
    if len(z) != cost:
        raise RuntimeError("invalid output budget")
    return z, dict(slots=cost, hard=len(ix), complete=complete)

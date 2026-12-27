"""Question evidence under a fixed document budget. No labels or new weights."""

from collections import Counter
from math import log

import torch as t

from spc.routing import uniform
from v4.engine import encode as baseline
from v4.engine import hard_budget, interval, summaries


def route(ids, query, width, split):
    start = interval(ids, query, width)
    single = [(start, start + width)]
    if not split or width < 8:
        return single
    counts = Counter(ids)
    weight = {
        u: log((1 + len(ids)) / (1 + counts[u]))
        for u in sorted(set(query))
        if counts[u]
    }

    def covered(ranges):
        return {u for a, b in ranges for u in ids[a:b] if u in weight}

    original = covered(single)
    if len(original) == len(weight):
        return single
    best = single
    gain = 0.0
    # Greedy proposals. Retain all matched query types and require extra coverage.
    for first in sorted({width // 2, 3 * width // 4}):
        a = interval(ids, query, first)
        b = a + first
        missing = set(weight) - covered([(a, b)])
        k = width - first
        for left, right in [(0, a), (b, len(ids))]:
            if right - left < k:
                continue
            c = left + interval(ids[left:right], missing, k)
            spans = sorted([(a, b), (c, c + k)])
            keys = covered(spans)
            score = sum(weight[u] for u in sorted(keys - original))
            if original < keys and score > gain:
                best, gain = spans, score
    return best


def layout(ids, query, budget, L, hard, policy):
    spans = route(ids, query, hard, policy in ("split", "guarded"))
    chosen = {i for a, b in spans for i in range(a, b)}
    segments = list(range((len(ids) + L - 1) // L))[: budget - hard]
    if policy in ("refund", "guarded"):
        for j in segments.copy():
            if all(i in chosen for i in range(j * L, min(len(ids), (j + 1) * L))):
                # Exchange one duplicate summary for one adjacent, unseen token.
                extra = next(
                    (
                        i
                        for a, b in spans
                        for i in (b, a - 1)
                        if 0 <= i < len(ids) and i not in chosen
                    ),
                    None,
                )
                if extra is None:
                    break
                segments.remove(j)
                chosen.add(extra)
                spans = [
                    (a - int(extra == a - 1), b + int(extra == b)) for a, b in spans
                ]
    assert len(chosen) + len(segments) == budget
    return sorted(chosen), segments


def encode(r, enc, ids, ratio, policy, query):
    if policy not in ("guarded", "refund", "split"):
        return baseline(r, enc, ids, ratio, policy, query)
    plan = uniform(len(ids), enc.L, ratio)
    budget = sum(plan)
    hard = hard_budget(plan, "direct")
    ix, seg = layout(ids, query, budget, enc.L, hard, policy)
    x = r.emb(ids)
    z = x[ix]
    if seg:
        z = t.cat((summaries(enc, x, ratio)[seg], z))
    return z, {
        "slots": len(z),
        "hard": len(ix),
        "complete": not seg,
        "refund": len(ix) - hard,
        "split": int(ix[-1] - ix[0] + 1 != len(ix)),
    }

"""Select a question-conditioned contiguous interval and reuse the remaining soft prefix."""

from collections import Counter
import math
import torch as t
from spc.routing import uniform
from spc.v2.encoder import compress
from spc.v3.evidence import keep
from spc.v3.coverage import encode as previous


def interval(ids, query, width):
    """Exact weighted distinct query coverage by a sliding window, center the first maximizing plateau."""
    if not 1 <= width <= len(ids):
        raise ValueError("span budget")
    freq = Counter(ids)
    # Integer scores ensure repeated windows have deterministic ties.
    weights = {
        u: round(1e6 * math.log((len(ids) + 1) / (freq[u] + 1))) for u in set(query)
    }
    counts = Counter()
    best = score = start = end = 0
    for j, u in enumerate(ids):
        counts[u] += 1
        if counts[u] == 1:
            score += weights.get(u, 0)
        if j >= width:
            old = ids[j - width]
            counts[old] -= 1
            if not counts[old]:
                score -= weights.get(old, 0)
        if j + 1 >= width and score > best:
            start, end, best = j - width + 1, j - width + 1, score
        elif j - width + 1 == end + 1 and score == best:
            end += 1
    return (start + end) // 2 if best else (len(ids) - width) // 2


def encode(r, enc, ids, ratio, policy, query):
    if policy in ("full", "v3"):
        return previous(r, enc, ids, ratio, "coverage")
    plan = uniform(len(ids), enc.L, ratio)
    budget = sum(plan)
    hard = budget if policy == "raw" else (budget + 1) // 2
    start = interval(ids, [] if policy == "blind" else query, hard)
    x = r.emb(ids)
    evidence = x[start : start + hard]
    if hard == budget:
        z = evidence
    else:
        ix = keep(plan, budget - hard)
        if policy == "pool":
            # Same span, slot count and locations, without learned summaries.
            pooled = t.nn.functional.adaptive_avg_pool1d(x.T[None].float(), budget)
            soft = pooled[0].T.to(x.dtype)
        else:
            soft = compress(enc, x, ratio)
        z = t.cat([soft.index_select(0, t.tensor(ix, device=x.device)), evidence])
    assert len(z) == budget
    return z, dict(slots=budget, hard=hard, complete=hard == budget, start=start)

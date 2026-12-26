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


def hard_budget(plan, policy):
    """Maximize contiguous evidence after reserving one summary per segment."""
    budget = sum(plan)
    if policy == "raw":
        return budget
    if policy == "v4":
        return (budget + 1) // 2
    return max(1, budget - len(plan))


def summaries(enc, x, ratio):
    """The first trained query of each segment. No other cross-attention rows."""
    from torch.nn import functional as F

    if ratio not in (4, 8):
        raise ValueError("unsupported compression ratio")
    n, L = len(x), enc.L
    b = (n + L - 1) // L
    ids = t.arange(b * L, device=x.device).view(b, L)
    mask = ids >= n
    y = enc.down(F.pad(x.float(), (0, 0, 0, b * L - n)).view(b, L, -1))
    y = y + 0.05 * (enc.pos(ids % L) + enc.seg(ids // L))
    for block in enc.blocks:
        y = block(y, mask)
    i = int(ratio == 8)
    q = enc.query[:1] * (1 + enc.scale[i]) + enc.offset[i]
    z = enc.cross(q.expand(b, -1, -1), y, y, key_padding_mask=mask, need_weights=False)[
        0
    ][:, 0]
    return (F.normalize(enc.out(z).float(), dim=-1) * x.size(1) ** 0.5 * enc.gain).to(
        x.dtype
    )


def encode(r, enc, ids, ratio, policy, query):
    if policy in ("full", "v3"):
        return previous(r, enc, ids, ratio, "coverage")
    plan = uniform(len(ids), enc.L, ratio)
    budget = sum(plan)
    hard = hard_budget(plan, policy)
    start = interval(ids, [] if policy == "blind" else query, hard)
    x = r.emb(ids)
    evidence = x[start : start + hard]
    if hard == budget:
        z = evidence
    else:
        if policy == "v4":
            ix = t.tensor(keep(plan, budget - hard), device=x.device)
            soft = compress(enc, x, ratio).index_select(0, ix)
        elif policy == "pool":
            soft = t.stack([a.float().mean(0) for a in x.split(enc.L)]).to(x.dtype)
        else:
            soft = summaries(enc, x, ratio)
        z = t.cat((soft[: budget - hard], evidence))
    assert len(z) == budget
    return z, dict(slots=budget, hard=hard, complete=hard == budget, start=start)

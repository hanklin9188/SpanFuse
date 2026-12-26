"""Apply budget-specific FiLM to the active prefix of the query table."""

import torch as t
from torch import nn
from torch.nn import functional as F

from spc.model import Encoder, gather
from spc.routing import uniform


class Conditional(Encoder):
    def __init__(self, base):
        super().__init__(
            base.down.in_features, base.down.out_features, base.L, base.gain.item()
        )
        self.load_state_dict(base.state_dict())
        self.offset = nn.Parameter(t.zeros(2, self.query.size(-1)))
        self.scale = nn.Parameter(t.zeros_like(self.offset))

    def forward(self, x, ratio):
        if ratio not in (4, 8):
            raise ValueError("trained budgets are 4 and 8")
        n = len(x)
        plan = uniform(n, self.L, ratio)
        b = len(plan)
        if not 1 <= b <= self.seg.num_embeddings:
            raise ValueError("empty or long document")
        ids = t.arange(b * self.L, device=x.device).view(b, -1)
        mask = ids >= n
        y = self.down(F.pad(x.float(), (0, 0, 0, b * self.L - n)).view(b, self.L, -1))
        y = y + 0.05 * (self.pos(ids % self.L) + self.seg(ids // self.L))
        for block in self.blocks:
            y = block(y, mask)
        idx = 0 if ratio == 4 else 1
        q = self.query[: max(plan)] * (1 + self.scale[idx]) + self.offset[idx]
        z = self.cross(
            q.expand(b, -1, -1), y, y, key_padding_mask=mask, need_weights=False
        )[0]
        if min(plan) == max(plan):
            z = z.flatten(0, 1)
        else:
            z = gather(z, plan)
        return (
            F.normalize(self.out(z).float(), dim=-1) * x.size(-1) ** 0.5 * self.gain
        ).to(x.dtype)


def compress(enc, x, ratio):
    if isinstance(enc, Conditional):
        return enc(x, ratio)
    return gather(enc(x)[0], uniform(len(x), enc.L, ratio))

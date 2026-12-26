"""Evaluate the two routing rules on exactly the same bank."""

import torch as t

from spc.comparators import elastic
from spc.model import gather
from spc.routing import Head, exact_plan


def prepare(reader, d):
    enc = reader.encoder().eval()
    head = Head(reader.c["width"] * 2).eval()
    enc.load_state_dict(
        t.load(d / "encoder.pt", map_location=reader.device, weights_only=True)
    )
    head.load_state_dict(
        t.load(d / "head-loss.pt", map_location="cpu", weights_only=True)
    )
    if not (d / "elastic.pt").exists():
        raise FileNotFoundError("MANTA allocator not trained")
    manta = elastic(reader, enc, [], d)

    @t.no_grad()
    def compress(chunks, klist):
        bank, h = reader.encode(enc, sum(chunks, []))
        lens = [enc.L] * len(chunks)
        for k in klist:
            yield f"Uniform-{k}", gather(bank, [k] * len(chunks))
        for name, cost in [("SPC", head(h.cpu())), ("MANTA-allocator", manta(bank))]:
            for k in klist:
                plan = exact_plan(cost, lens, k * len(chunks))
                yield name + "-" + str(k), gather(bank, plan)

    return compress

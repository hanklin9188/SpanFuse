"""Document-only compression. The reader never sees counterfactuals at deployment."""

import json
import sys
from pathlib import Path

import torch as t

from .model import Reader, gather
from .routing import Head, allocate, lengths, menus


class Compressor:
    def __init__(self, folder, key="loss", alpha=0.05):
        self.folder = Path(folder)
        meta = json.loads((self.folder.parent / "manifest.json").read_text())
        if meta["mode"] == "check":
            raise ValueError("Checkpoints from random CPU checks cannot be deployed")
        self.r = Reader(meta["config"])
        self.enc = self.r.encoder()
        self.enc.load_state_dict(
            t.load(
                self.folder / "encoder.pt",
                weights_only=True,
                map_location=self.r.device,
            )
        )
        self.head = Head(2 * self.r.c["width"])
        self.head.load_state_dict(
            t.load(
                self.folder / f"head-{key}.pt", map_location="cpu", weights_only=True
            )
        )
        self.slack = json.loads((self.folder / f"calibration-{key}.json").read_text())[
            "slack"
        ][str(alpha)]

    @t.no_grad()
    def compress(self, text):
        d = self.r.tok(text)
        if not d:
            raise ValueError("Empty document")
        if len(d) > 256 * self.enc.L:
            raise ValueError("Segment limit exceeded")
        if len(d) < self.enc.L or self.slack is None:
            return self.r.emb(d), None
        bank, h = self.r.encode(self.enc, d)
        menu = menus(self.head, h.cpu(), lengths(len(d), self.enc.L))
        plan = allocate(menu, self.slack, self.r.c["epsilon"])
        return (gather(bank, plan), plan) if plan else (self.r.emb(d), None)

    def answer(self, memory, question):
        return self.r.generate(memory, self.r.tok("\n" + question + "\nAnswer:"), 64)


if __name__ == "__main__":
    model = Compressor(sys.argv[1])
    z, plan = model.compress(Path(sys.argv[2]).read_text())
    print("slots", len(z), "bypass", plan is None)
    for question in sys.argv[3:]:
        print(model.answer(z, question))

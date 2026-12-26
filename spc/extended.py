import json
from pathlib import Path

import torch as t

from .evaluate import qa_eval
from .routing import Head
from .train import save


def benchmarks(r, pair, b3, d, emit):
    rows = [json.loads(line) for line in Path("data/bench.jsonl").open()]
    folder = d / "qa-parts"
    folder.mkdir(exist_ok=True)
    for method, enc, ratio in [
        ("Full", pair, 1),
        ("B3", b3, 8),
        ("Pair", pair, 8),
        ("DP-nll", pair, 8),
        ("DP-loss", pair, 8),
    ]:
        head = None
        if method.startswith("DP-"):
            head = Head(2 * r.c["width"])
            head.load_state_dict(
                t.load(
                    d / f"head-{method[3:]}.pt", weights_only=True, map_location="cpu"
                )
            )
        for start in range(0, len(rows), 10):
            dest = folder / f"{method}-{start}.pt"
            if not dest.exists():
                buf = []
                for item in rows[start : start + 10]:
                    try:
                        current = next(qa_eval(r, enc, [item], ratio, method, head))
                    except t.cuda.OutOfMemoryError:
                        current = dict(
                            dataset=item["dataset"],
                            source_id=item["source_id"],
                            status="OOM",
                        )
                    buf.append(
                        dict(
                            current, method=method, domain=item["dataset"], ratio=ratio
                        )
                    )
                save(dest, buf)
            for row in t.load(dest, weights_only=True):
                emit("qa", row)

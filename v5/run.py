import os
import sys
from pathlib import Path

import torch as t

from spc.model import Reader
from spc.v3.evidence import learn
from spc.v3.study import datasets, network

from .common import QUICK, ROOT, init_gpu, prepare, read, run_jobs
from .measure import assess, timed

base = Path(os.environ.get("PAIR_BASE", ROOT / "results/evidence-v3/full"))
manifest = read(base / "manifest.json")
cfg = manifest["config"].copy()
cfg["model"] = os.environ.get("MODEL_PATH", cfg["model"])
schedule, tasks = datasets(cfg)
for task, items in tasks.items():
    if [(x[0] if task == "Edits" else x)["source_id"] for x in items] != manifest[
        "test"
    ][task]:
        raise ValueError("Test set mismatch")
if QUICK:
    cfg.update(warmup=1, reps=1, output=8)
    tasks = {k: v[:4] for k, v in tasks.items()}


@t.inference_mode()
def study():
    init_gpu(cfg["seed"])
    r = Reader(cfg)
    r.prior = learn(r, schedule)
    pair = network(r, base / "pair.pt")

    arms = {k: (pair, k) for k in ["raw", "direct", "refund", "split", "guarded"]}
    arms.update(full=(None, "full"))

    def evaluate(task, i):
        return [
            dict(task=task, arm=name, i=j, **assess(r, *spec, x, 8, task))
            for j, x in enumerate(tasks[task][i : i + 8], i)
            for name, spec in arms.items()
        ]

    run_jobs(
        [
            (f"quality-{task}-{i:03}", (task, i))
            for task, rows in tasks.items()
            for i in range(0, len(rows), 8)
        ],
        evaluate,
    )

    def speed(corpus, b):
        names = ["full", "raw", "direct", "guarded"]
        rows = {name: [] for name in names}
        for i in range(-cfg["warmup"], cfg["reps"]):
            text = (
                tasks["Archive"][i % len(tasks["Archive"])]["context"]
                if corpus == "natural"
                else f"The code is {100 + i}. "
                + "A note about the green valley. " * 1700
            )
            if corpus == "independent":
                text = [
                    tasks["Archive"][(i * b + j) % len(tasks["Archive"])]["context"]
                    for j in range(b)
                ]
            j = i % len(names)
            for name in names[j:] + names[:j]:
                row = timed(r, *arms[name], text, b, cfg["output"])
                if i >= 0:
                    rows[name].append(row)
        return [
            {
                "arm": name,
                "batch": b,
                "corpus": corpus,
                "status": "ok",
                "samples": samples,
            }
            for name, samples in rows.items()
        ]

    run_jobs(
        [
            (f"speed-{corpus}-{b}", (corpus, b))
            for corpus in ("natural", "repeat", "independent")
            for b in (1, 4)
            if (corpus, b) in [("independent", 4), ("repeat", 1), ("natural", 4)]
            and (not QUICK or corpus == "repeat")
        ],
        speed,
    )


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        paths = [
            base / "manifest.json",
            base / "pair.pt",
            Path("data/bench.jsonl"),
            Path("data/qa.jsonl"),
            *Path("spc").rglob("*.py"),
        ]
        prepare(cfg["model"], paths, cfg)
    else:
        study()

import hashlib
import json
import os
import random
import subprocess
import sys
import traceback
from pathlib import Path

import numpy as np
import torch as t

from .checks import verify
from .data import groups, natural
from .diagnostics import spectra
from .evaluate import allocation, evaluate, qa_eval
from .model import Reader
from .train import save, train


def dump(p, x):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(x, allow_nan=False, indent=2))
    tmp.replace(p)


def mean(xs):
    return float(np.mean(xs)) if xs else None


def run(c, d, mode, seed):
    t.manual_seed(seed)
    random.seed(seed)
    tiny = mode == "check"
    core = mode == "core"
    official = mode in ["all", "gated", "core"]
    r = Reader(c, tiny)
    start = r.encoder()
    verify(r, start)
    qa = natural()

    def qaset(split, limit):
        return [x for x in qa if x["split"] == split][:limit]

    def data(split, count, n=8):
        return groups(
            r.tok, split if official else mode + "-" + split, count, n, c["span"]
        )

    def emit(file, row):
        with (d / (file + ".jsonl")).open("a") as f:
            f.write(json.dumps(dict(row, seed=seed), allow_nan=False) + "\n")

    def block(tag, fn):
        p = d / (tag + ".done")
        if p.exists():
            return json.loads(p.read_text())
        before = {
            x.name: x.stat().st_size
            for x in d.glob("*.jsonl")
            if x.name != "training.jsonl"
        }
        offsets = d / (tag + ".offsets")
        if offsets.exists():
            before = json.loads(offsets.read_text())
            for x in d.glob("*.jsonl"):
                if x.name != "training.jsonl":
                    with x.open("ab") as f:
                        f.truncate(before.get(x.name, 0))
        else:
            dump(offsets, before)
        print("Running", seed, tag, flush=True)
        result = fn()
        dump(p, result)
        subprocess.run(
            [os.environ["PLOT_PY"], "-m", "spc.report", str(d.parent)], check=True
        )
        return result

    dump(
        d / "splits.json",
        {
            k: [(k if official else mode + "-" + k) + "-" + str(i) for i in range(n)]
            for k, n in [
                ("train", c["train"]),
                ("dev", c["dev"]),
                ("pilot-test", c["test"]),
                ("full-train", c["full_train"]),
                ("short-train", c["full_train"] // 2),
                ("cal", c["cal"]),
                ("test", c["test"]),
                ("ood", min(c["test"], c.get("ood_count", 80))),
                ("long-test", 30),
                ("oracle-test", c.get("oracle_count", 10) if official else 1),
            ]
        },
    )

    def score(enc, rows, tag, method, ratios, arm="soft"):
        vals = {}
        for ratio in ratios:
            current = []
            for p in rows:
                row = evaluate(r, enc, p, ratio, arm)
                emit("scores", dict(row, domain=tag, method=method, ratio=ratio))
                current.append(row["correct"])
            vals[str(ratio)] = mean(current)
        return vals

    def real(enc, split, method, ratios, head=None):
        result = {}
        for ratio in ratios:
            vals = []
            for row in qa_eval(
                r,
                enc,
                qaset(
                    split if official else "dev",
                    c.get("qa_count", 200) if official else 2 if not tiny else 0,
                ),
                ratio,
                method,
                head,
            ):
                emit("qa", dict(row, method=method, ratio=ratio, domain=split))
                if row["status"] == "ok":
                    vals.append(row["f1"])
            result[str(ratio)] = mean(vals)
        return result

    def controls(rows, tag):
        for method, arm in [
            ("Full", "full"),
            ("Empty", "empty"),
            ("Wrong document", "wrongdoc"),
            ("Head+tail", "truncate"),
        ]:
            score(start, rows, tag, method, [4, 8] if arm == "truncate" else [1], arm)

    pilot = data("pilot-test", c["test"])
    dev = data("dev", c["dev"])
    examples = data("train", c["train"])
    if seed == c["seed"][0]:
        block("P1", lambda: controls(pilot, "P1"))
    a = train(
        r,
        start,
        examples[:64],
        dev,
        "point",
        seed,
        d,
        (40 if core else 100) if official else 1,
        stage="A",
    )
    base = train(r, a, examples, dev, "point", seed, d, c["steps"], qa=qa, stage="B")
    pool = train(
        r, start, examples, dev, "pool", seed, d, c["steps"], qa=(), stage="pool"
    )

    def baseline():
        controls(dev, "dev")
        score(pool, dev, "dev", "Pooling", [4, 8], "pool")
        return score(base, dev, "dev", "Warmup", [4, 8])

    block("P0-B", baseline)
    trained = {}
    for arm, beta in [("point", 0.0), ("pair", 1.0)] + (
        [("pair", 0.25), ("pair", 4.0)] if official and not core else []
    ):
        model = train(r, base, examples, dev, arm, seed, d, c["steps"], beta, qa)
        name = arm + str(beta)
        v = block("dev-" + name, lambda: score(model, dev, "dev", name, [4, 8]))
        trained[name] = (model, v["8"], beta)
    b3 = trained["point0.0"][0]
    choice = max(
        [k for k in trained if k.startswith("pair")], key=lambda k: trained[k][1]
    )
    pair, _, beta = trained[choice]
    c["beta"] = beta

    def pilot_eval():
        result = {}
        for name, m in [("B3", b3), ("Pair", pair)]:
            result[name] = score(m, pilot, "pilot", name, [4, 8])
            result[name + "QA"] = real(m, "pilot", name, [4, 8])
        result["selected"] = choice
        result["pass"] = (
            result["Pair"]["8"] > result["B3"]["8"]
            and result["PairQA"]["8"] is not None
            and result["PairQA"]["8"] >= result["B3QA"]["8"] - 0.02
        )
        return result

    g = block("P2", pilot_eval)
    print("P2", g)
    if mode == "gated" and not g["pass"]:
        return "P2 stopped"
    if mode == "smoke":
        return "smoke"
    full = data("full-train", c["full_train"], 16 if official else 8)
    test = data("test", c["test"])
    ood = data("ood", min(c["test"], c.get("ood_count", 80)), 32 if official else 8)
    if official:
        full += data("short-train", c["full_train"] // 2, 8)
        b3 = train(
            r, b3, full, dev, "point", seed, d, 2 * c["steps"], 0.0, qa, stage="D"
        )
        pair = train(
            r, pair, full, dev, "pair", seed, d, 2 * c["steps"], beta, qa, stage="D"
        )

    def compare():
        controls(test, "test")
        real(start, "test", "Full", [1])
        for name, m in [("B3", b3), ("Pair", pair)]:
            score(m, test, "test", name, c["ratios"])
            real(m, "test", name, c["ratios"])
            score(m, ood, "ood", name, [4, 8])
            if official:
                score(m, data("long-test", 30, 64), "8K", name, [4, 8])
        score(pool, test, "test", "Pooling", [4, 8], "pool")

    block("E2-E3", compare)
    ablations = (
        ["single", "wrong"]
        if core
        else ["single", "only", "wrong", "scaled", "norm", "reconstruction"]
    )
    for arm in ablations:
        m = train(r, base, examples, dev, arm, seed, d, c["steps"], beta, qa)
        block("ablation-" + arm, lambda: score(m, pilot, "pilot", arm, [4, 8]))

    def geometry():
        for i in range(30 if official else 1):
            emit("geometry", spectra(r, pair, i))

    block("E1", geometry)

    def route():
        cal = data("cal", c["cal"])
        for key, head in allocation(
            r,
            pair,
            full,
            dev,
            cal,
            test,
            ood,
            data("oracle-test", c.get("oracle_count", 10) if official else 1, 4),
            d,
            emit,
        ):
            if key in ("nll", "loss"):
                real(pair, "test", "DP-" + key, [4, 8], head)

    block("E4-E6", route)
    save(d / "encoder.pt", pair.state_dict())
    from .comparators import controls as extra_controls

    block("matched-controls", lambda: extra_controls(r, pair, full, test, d, emit))
    if official and not core:
        from .extended import benchmarks

        block("additional-qa", lambda: benchmarks(r, pair, b3, d, emit))

    if not tiny:
        from .systems import benchmark

        block("E7", lambda: benchmark(r, pair, emit, official, d))
    if official and not core:
        from .systems import transfer

        block("E8", lambda: transfer(c, d, seed, examples, dev, test, emit, pair))
    return "complete"


def main():
    mode = sys.argv[1]
    root = Path(sys.argv[2])
    root.mkdir(exist_ok=True, parents=True)
    cfg = "all" if mode in ["all", "gated", "smoke"] else mode
    c = json.loads(Path("configs/" + cfg + ".json").read_text())
    if mode == "smoke":
        c.update(seed=[17])
    f = Path(c["model"])
    files = (
        list(Path("spc").glob("*.py"))
        + list(f.glob("*.safetensors"))
        + [
            Path("data/bench.jsonl"),
            Path("data/vendor/manta/model/elastic_allocator.py"),
            Path("data/vendor/manta/model/tolerance_oracle.py"),
        ]
        + [f / "config.json", f / "tokenizer.json", Path("data/qa.jsonl")]
    )
    meta = dict(
        mode=mode,
        config=c,
        torch=str(t.__version__),
        device="CPU random tiny Llama" if mode == "check" else t.cuda.get_device_name(),
        hashes={
            str(x): hashlib.file_digest(x.open("rb"), "sha256").hexdigest()
            for x in files
            if x.exists() and x.name != "report.py"
        },
    )
    path = root / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != meta:
        raise SystemExit("Changed config/code/data. Choose a new OUT.")
    dump(path, meta)
    for seed in c["seed"]:
        d = root / str(seed)
        d.mkdir(exist_ok=True)
        if (d / "finished.json").exists():
            continue
        try:
            dump(d / "finished.json", run(dict(c), d, mode, seed))
        except BaseException as exc:
            dump(
                d / "failure.json",
                dict(reason=repr(exc), traceback=traceback.format_exc()),
            )
            raise
        else:
            (d / "failure.json").unlink(missing_ok=True)


if __name__ == "__main__":
    main()

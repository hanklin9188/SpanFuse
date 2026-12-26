"""Pinned held-out datasets and the upstream RULER generator. CPU only."""

import hashlib
import json
import os
import runpy
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

import pyarrow.parquet as pq

D = Path("data/vendor").resolve()
D.mkdir(parents=True, exist_ok=True)
HP = "1908d6afbbead072334abe2965f91bd2709910ab"


def file(name, url, sha):
    p = D / name
    if not p.exists():
        tmp = p.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        if hashlib.sha256(tmp.read_bytes()).hexdigest() != sha:
            raise ValueError(name)
        tmp.replace(p)
    if hashlib.sha256(p.read_bytes()).hexdigest() != sha:
        raise ValueError(f"checksum mismatch: {p}")
    return p


def repository(name, repo, rev):
    p = D / name
    if not p.exists():
        subprocess.run(
            [
                "git",
                "clone",
                "--filter=blob:none",
                "--no-checkout",
                "https://github.com/" + repo + ".git",
                str(p),
            ],
            check=True,
        )
        subprocess.run(["git", "-C", str(p), "checkout", "--detach", rev], check=True)
    if (
        subprocess.check_output(
            ["git", "-C", str(p), "rev-parse", "HEAD"], text=True
        ).strip()
        != rev
    ):
        raise ValueError(f"Revision mismatch {p}")
    return p


def ruler():
    root = repository(
        "ruler", "NVIDIA/RULER", "db43f92ff634bbce1c33d1fb15858aec4bba509a"
    )
    if not (D / "deps/wonderwords").exists():
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--target",
                str(D / "deps"),
                "--no-deps",
                "nltk==3.9.1",
                "tenacity==9.1.2",
                "wonderwords==2.2.0",
                "joblib==1.5.2",
                "click==8.2.1",
            ],
            check=True,
        )
    folder = root / "scripts/data/synthetic"
    task = runpy.run_path(str(folder / "constants.py"))["TASKS"]["niah"]
    model = json.load(open("configs/all.json"))["model"]
    for n in (4096, 8192, 16384):
        label = "niah_single_1_" + str(n)
        target = D / label / "validation.jsonl"
        if not target.exists() or len(target.read_text().splitlines()) != 100:
            subprocess.run(
                [
                    sys.executable,
                    str(folder / "niah.py"),
                    "--save_dir",
                    str(D),
                    "--save_name",
                    label,
                    "--tokenizer_path",
                    model,
                    "--tokenizer_type",
                    "hf",
                    "--max_seq_length",
                    str(n),
                    "--tokens_to_generate",
                    "128",
                    "--num_samples",
                    "100",
                    "--type_haystack",
                    "noise",
                    "--random_seed",
                    str(n + 17),
                    "--template",
                    task["template"] + task["answer_prefix"],
                ],
                env=dict(
                    os.environ,
                    PYTHONPATH=str(D / "deps"),
                    CUDA_VISIBLE_DEVICES="",
                    HF_HUB_OFFLINE="1",
                ),
                check=True,
            )
        for j, line in enumerate(target.read_text().splitlines()):
            item = json.loads(line)
            ctx, sep, q = item["input"].rpartition("\nWhat ")
            assert sep and item["outputs"][0] in ctx
            yield row(
                "RULER-" + str(n),
                str(j),
                ctx,
                "What " + q,
                item["outputs"],
                "db43f92f",
                "Apache-2.0",
                suffix=item["answer_prefix"],
            )


def row(ds, i, x, q, y, rev, license, **kw):
    return dict(
        dataset=ds,
        source_id=ds + "-" + str(i),
        context=x,
        question=q,
        answers=y,
        revision=rev,
        license=license,
        split="test",
        **kw,
    )


def sources():
    hp = file(
        "hotpot.parquet",
        f"https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/{HP}/distractor/validation-00000-of-00001.parquet",
        "c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6",
    )
    for x in next(pq.ParquetFile(hp).iter_batches(batch_size=200)).to_pylist():
        ctx = "\n".join(
            k + ": " + "".join(v)
            for k, v in zip(x["context"]["title"], x["context"]["sentences"])
        )
        yield row(
            "HotpotQA", x["id"], ctx, x["question"], [x["answer"]], HP, "CC BY-SA 4.0"
        )
    lb = file(
        "longbench.zip",
        "https://huggingface.co/datasets/THUDM/LongBench/resolve/main/data.zip",
        "cb45b11a4133c6bc1d6a44b0f8e701335ff1e543195db1103472e575857f7f64",
    )
    with zipfile.ZipFile(lb) as z:
        for task in ["multifieldqa_en", "qasper", "2wikimqa"]:
            for line in z.open("data/" + task + ".jsonl"):
                x = json.loads(line)
                yield row(
                    "LongBench-" + task,
                    x["_id"],
                    x["context"],
                    x["input"],
                    x["answers"],
                    "v1-cb45b11a",
                    "LongBench v1 / source terms",
                )
    yield from ruler()


if __name__ == "__main__":
    from collections import Counter

    repository("manta", "SII-ljh/MANTA", "fd2393e967e32306e2c80c170c81fd1e310d946a")
    dataset = list(sources())
    assert len({x["source_id"] for x in dataset}) == len(dataset)
    tmp = Path("data/bench.tmp")
    tmp.write_text("".join(json.dumps(x) + "\n" for x in dataset))
    tmp.replace("data/bench.jsonl")
    print(Counter(x["dataset"] for x in dataset))

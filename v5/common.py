"""Atomic jobs, immutable input contract and progress common to both studies."""

import hashlib
import json
import os
import time
from pathlib import Path

import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
PROJECT = "KVQuota" if (ROOT / "v3/config.json").exists() else "SpanFuse"
QUICK = os.getenv("V5_MODE") == "quick"
OUT = ROOT / "results/v5" / ("quick" if QUICK else "full")
JOBS = OUT / "jobs"
JOBS.mkdir(parents=True, exist_ok=True)


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False, indent=1))
    tmp.replace(path)


def prepare(model, paths, config):
    model = Path(os.environ.get("MODEL_PATH", model))
    weights = sorted(model.glob("*.safetensors"))
    if not weights:
        raise FileNotFoundError(f"Missing Llama weights at {model}")
    inputs = sorted(
        [
            *paths,
            *(ROOT / "v4").glob("*.py"),
            *Path(__file__).parent.glob("*.py"),
            model / "tokenizer.json",
            model / "config.json",
        ]
    )
    record = {
        "model": str(model),
        "quick": QUICK,
        "config": config,
        "torch": str(torch.__version__),
        "weights": [[p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in weights],
        "hashes": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
    }
    pin("manifest", record)
    return model


def pin(name, record):
    path = OUT / (name + ".json")
    if (
        path.exists()
        and read(path) != record
        and (any(JOBS.glob("*.json")) or (OUT / "allocation.json").exists())
    ):
        raise ValueError(
            f"Changed {name}. Move {OUT} aside before starting a different run"
        )
    write(path, record)


def init_gpu(seed):
    torch.manual_seed(seed)
    pin("gpu", {"device": torch.cuda.get_device_name(), "cuda": torch.version.cuda})
    free, total = torch.cuda.mem_get_info()
    if free < 2**30:
        raise MemoryError("Less than 1 GiB free")
    torch.cuda.set_per_process_memory_fraction(min(1.0, (free - 768 * 2**20) / total))


def run_jobs(items, fn):
    bar = tqdm(items, desc=PROJECT, mininterval=2)
    for key, args in bar:
        path = JOBS / (key + ".json")
        if path.exists():
            continue
        bar.set_description(key, refresh=False)
        start = time.monotonic()
        data = fn(*args)
        write(path, {"seconds": time.monotonic() - start, "data": data})

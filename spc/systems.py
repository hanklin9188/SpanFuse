"""Synchronized first-use, prefix reuse and shared KVQuota backend measurements."""

import copy
import gc
import itertools
import json
import os
import sys
import time
from pathlib import Path

import torch as t
from torch import nn

from .data import generate
from .evaluate import evaluate
from .model import Reader, gather
from .routing import Head, exact_plan, lengths, uniform
from .train import train


class PrefillInput(nn.Module):
    """Supply the prefix once. Graph warmup and replay must embed decode IDs."""

    def __init__(self, embed):
        super().__init__()
        self.normal = embed
        self.x = None

    def forward(self, ids):
        if self.x is None:
            return self.normal(ids)
        prefix, self.x = self.x, None
        if prefix.shape[:2] != ids.shape:
            raise ValueError("Prefill shape mismatch")
        return prefix


def clock():
    t.cuda.synchronize()
    return time.perf_counter()


@t.no_grad()
def once(r, enc, head, text, N, B, K, soft, reuse):
    t.cuda.reset_peak_memory_stats()
    start = clock()
    ids = r.tok(text)[:N]
    assert len(ids) == N
    tok = clock()
    ev, ev2 = t.cuda.Event(enable_timing=True), t.cuda.Event(enable_timing=True)
    ev.record()
    raw = r.emb(ids)
    q = r.emb(r.tok("\nWhat is the code? Answer:")).expand(B, -1, -1)
    device = clock()
    if soft:
        z, h = enc(raw)
    encoded = clock()
    if soft:
        plan = exact_plan(head(h), lengths(N, enc.L), N // 8)
        raw = gather(z, plan)
    routed = clock()
    prefix = t.cat((r.emb(r.sys), raw)).expand(B, -1, -1)

    def step(x, cache):
        o = r.model(
            inputs_embeds=x, past_key_values=cache, use_cache=True, logits_to_keep=1
        )
        return o.past_key_values, o.logits[:, -1:].argmax(-1)

    base = None
    if reuse:
        base, _ = step(prefix, None)
    built = clock()
    events = []
    peaks = []
    for j in range(r.c.get("reuse_count", 16)):
        c, token = step(q if reuse else t.cat((prefix, q), 1), base)
        first = clock()
        for _ in range(K - 1):
            c, token = step(r.embed(token), c)
        if reuse:
            base.crop(prefix.size(1))
        del c
        end = clock()
        events.append((first, end))
        if j + 1 in (1, 4, 16):
            ev2.record()
            ev2.synchronize()
            peaks.append(
                dict(
                    repeat=j + 1,
                    ms=1000 * (end - start),
                    gpu_ms=ev.elapsed_time(ev2),
                    ttft_ms=1000 * (events[0][0] - start),
                    tpot_ms=1000
                    * sum(y - x for x, y in events)
                    / len(events)
                    / (K - 1),
                    tokenize_ms=1000 * (tok - start),
                    transfer_embed_ms=1000 * (device - tok),
                    encode_ms=1000 * (encoded - device),
                    route_ms=1000 * (routed - encoded),
                    build_ms=1000 * (built - routed),
                    prefill_first_ms=1000 * (events[0][0] - built),
                    peak=t.cuda.max_memory_allocated(),
                    reserved=t.cuda.max_memory_reserved(),
                    slots=len(raw),
                    kv_bytes=sum(
                        x.numel() * x.element_size()
                        for layer in base.layers
                        for x in (layer.keys, layer.values)
                    )
                    if reuse
                    else 0,
                )
            )
    return peaks


@t.no_grad()
def benchmark(r, enc, emit, official, d):
    c = r.c
    head = Head(2 * c["width"])
    head.load_state_dict(
        t.load(d / "head-loss.pt", map_location="cpu", weights_only=True)
    )
    grid = itertools.product(
        c.get("contexts", [4096, 8192, 16384]) if official else [512],
        [1, 4] if official else [1],
        c.get("outputs", [32, 128, 512]) if official else [8],
        [False, True],
        [False, True],
    )
    from .train import save

    head.to(r.device)
    chunks = d / "timing_parts"
    chunks.mkdir(exist_ok=True)
    for n, b, k, s, cache in grid:
        tag = dict(n=n, batch=b, output=k, method="Soft" if s else "Full", reuse=cache)
        dest = chunks / f"{n}-{b}-{k}-{s}-{cache}.pt"
        if dest.exists():
            for row in t.load(dest, weights_only=True):
                emit("timing", row)
            continue
        result = []
        print("E7", tag, flush=True)
        try:
            for i in range(-c["warm"], c["reps"]):
                text = (
                    f"The code is {i + 1000}. "
                    + "A note about the green valley. " * (n // 5 + 1)
                )
                for row in once(r, enc, head, text, n, b, k, s, cache):
                    if i >= 0 or i == -c["warm"]:
                        result.append(dict(tag, **row, status="ok", trial=i))
        except t.cuda.OutOfMemoryError:
            result = [dict(tag, status="OOM")]
        save(dest, result)
        for row in result:
            emit("timing", row)
        gc.collect()
        t.cuda.empty_cache()
    if official and c.get("factorial", True):
        factorial(r, enc, emit)


def transfer(c, d, seed, examples, dev, test, emit, source):
    root = (
        Path.home()
        / ".cache/huggingface/hub/models--meta-llama--Llama-3.2-1B/snapshots"
    )
    models = sorted(root.glob("*/model.safetensors"))
    if not models:
        emit("transfer", dict(status="missing model"))
        return
    r = Reader(dict(c, model=str(models[0].parent)))
    from .data import groups

    tr = groups(r.tok, "train", c["train"], 8, c["span"])
    va = groups(r.tok, "dev", c["dev"], 8, c["span"])
    te = groups(r.tok, "test", c["test"], 8, c["span"])
    init = r.encoder()
    match = {
        k: v
        for k, v in source.state_dict().items()
        if init.state_dict()[k].shape == v.shape
    }
    direct = len(match) == len(init.state_dict())
    init.load_state_dict(match, strict=False)
    for mode in ["direct", "adapter", "retrain"]:
        m = copy.deepcopy(init)
        if mode == "direct" and not direct:
            emit("transfer", dict(method=mode, status="incompatible dimensions"))
            continue
        if mode == "adapter":
            for k, p in m.named_parameters():
                p.requires_grad_(k.startswith(("down.", "out.", "gain")))
        if mode != "direct":
            m = train(
                r, m, tr, va, "pair", seed, d, c["steps"], stage="transfer-" + mode
            )
        for p in te:
            emit(
                "transfer",
                dict(
                    evaluate(r, m, p, 8), method=mode, status="ok", model=r.c["model"]
                ),
            )


@t.no_grad()
def factorial(r, enc, emit):
    root = Path(__file__).resolve().parents[2]
    kv = root / "URTC"
    g = root / "KVQuota"
    if not g.exists():
        g = root / "GESC"
    if not (g / "joint/backend.py").exists() or not kv.exists():
        emit("factorial", dict(status="missing sibling backend"))
        return
    sys.path[:0] = [
        str(g / "v2"),
        str(g),
        str(kv / "experiments/transformer_pareto"),
        str(kv / "experiments/recoverable_kv"),
        str(kv),
    ]
    os.environ["OUT"] = str(kv / "artifacts/phase2-full")
    from joint.backend import Llama, Options, Stream, prepare
    from phase2.precision import transform

    # Preserve the initial embedding table for the frozen soft compressor.
    prepare(r.model, {})
    plan = {"mlp": "fp8-int8"}
    choice = g / "results/joint/choice-1.json"
    cut = dict(method="dual", sink=4, w=64, tile=64)
    ratio = 0.25
    mode = "A"
    if choice.exists():
        decision = json.loads(choice.read_text())["plan"]
        plan = decision["weights"]
        cut = decision["cache"]["options"]
        ratio = cut.pop("m") / 8064
        mode = decision["cache"]["mode"]

    for weight in (False, True):
        if weight:
            transform(r.model, plan)
        for compressed, soft, graph in itertools.product((False, True), repeat=3):
            attr = dict(urtc=weight, gesc=compressed, soft=soft, graph=graph)
            embed = PrefillInput(r.model.model.embed_tokens)
            r.model.model.embed_tokens = embed
            try:
                p = next(generate(r.tok, "factorial", 0, 32, 128))
                e = None
                for i in range(-r.c["warm"], r.c["reps"]):
                    t.cuda.reset_peak_memory_stats()
                    start = clock()
                    doc = p.docs[i % 2]
                    raw = r.emb(doc)
                    if soft:
                        raw = gather(enc(raw)[0], uniform(len(doc), 128, 8))
                    x = t.cat(
                        (
                            embed.normal(t.tensor(r.sys, device="cuda")),
                            raw,
                            embed.normal(t.tensor(p.prompt, device="cuda")),
                        )
                    )[None]
                    n = x.size(1)
                    if e is None:
                        opt = (
                            Options(max(128, int(n * ratio)), **cut)
                            if compressed
                            else Options(n, "biased")
                        )
                        e = Llama(r.model, opt, chunk=n, reserve=128, mode=mode)
                        e.accelerate = graph
                        stream = Stream(e)
                    embed.x = x
                    stream.reset()
                    stream.prompts = [[0] * n]
                    if graph:
                        token = stream.step()[0][1]
                        stream.pos.fill_(n)
                    else:
                        token = int(
                            e.batch_begin(
                                t.zeros((1, n), device="cuda", dtype=t.long)
                            ).argmax(-1)
                        )
                    embed.x = None
                    first = clock()
                    answer = token
                    for _ in range(127):
                        if graph:
                            token = stream.step()[0][1]
                        else:
                            token = int(
                                e.advance(t.tensor([[token]], device="cuda")).argmax(-1)
                            )
                    end = clock()
                    if i >= 0:
                        emit(
                            "factorial",
                            dict(
                                attr,
                                status="ok",
                                trial=i,
                                ms=(end - start) * 1000,
                                ttft_ms=1000 * (first - start),
                                first=answer,
                                match=answer == r.labels[p.gold[i % 2]][0],
                                kv_bytes=sum(v.bytes() for v in e.pages),
                                peak=t.cuda.max_memory_allocated(),
                                n=n,
                            ),
                        )
            except t.cuda.OutOfMemoryError:
                emit("factorial", dict(attr, status="OOM"))
            finally:
                r.model.model.embed_tokens = embed.normal
                e = stream = None
                gc.collect()
                t.cuda.empty_cache()

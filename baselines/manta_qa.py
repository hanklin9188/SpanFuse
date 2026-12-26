"""Native MANTA greedy QA using the checkpoint from upstream training."""

import hashlib
import json
import sys
from pathlib import Path

import torch
from baselines.manta_worker import trainer

from scripts.native_manta import (
    extract_full_kv,
    get_model,
    load_adapter,
    load_eval_config,
    truncate_kv_to_k,
)


@torch.no_grad()
def evaluate(m, x, limit=4096):
    tok = m.tokenizer

    def ids(v):
        return torch.tensor([v], device=m.device)

    def encode(s):
        return tok.encode(s, add_special_tokens=False)

    raw = encode(x["context"])
    kv, end, sizes = m.compress({"input_ids": ids(raw[:limit])})
    prompt = ids(
        encode("Read these records. Answer the question.\n")
        + encode("\n" + x["question"] + "\nAnswer:")
    )
    rows = []
    for epsilon in (0.01, 0.1, 0.3):
        _, keep = m.allocator.predict_k(
            extract_full_kv(kv), sizes, torch.tensor([epsilon], device=m.device)
        )
        cache = truncate_kv_to_k(kv, keep, sizes)
        generated = m.generate_from_kv(cache, end, prompt, generate_num=32)
        rows.append(
            dict(
                dataset=x["dataset"],
                source_id=x["source_id"],
                method=f"MANTA-native-{epsilon}",
                answer=tok.decode(generated, skip_special_tokens=True),
                slots=sum(min(int(k), n) for k, n in zip(keep, sizes, strict=True)),
                tokens=min(len(raw), limit),
                truncated=len(raw) > limit,
            )
        )
    return rows


def main(folder, ckpt):
    cfg = json.loads((folder / "manifest.json").read_text())["config"]
    train, task, config = load_eval_config(str(ckpt))
    if train["model_id"] not in (cfg["model"], "meta-llama/Llama-3.2-3B"):
        raise ValueError("wrong MANTA backbone")
    trainer._merge_matryoshka_config(task, config["matryoshka_training_config"])
    weights = ckpt / "output/instruction_adapter.pt"
    m = load_adapter(get_model(cfg["model"], task, 0), str(weights)).eval()
    items = (folder / "items.json").read_bytes()
    key = hashlib.sha256(
        items
        + weights.read_bytes()
        + Path(__file__).read_bytes()
        + json.dumps(config, sort_keys=True).encode()
    ).hexdigest()
    chunks = folder / key
    chunks.mkdir(exist_ok=True)
    rows = []
    for i, x in enumerate(json.loads(items)):
        p = chunks / f"{i}.json"
        if not p.exists():
            p.with_suffix(".tmp").write_text(json.dumps(evaluate(m, x)))
            p.with_suffix(".tmp").replace(p)
        rows.extend(json.loads(p.read_text()))
    (folder / "native.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))

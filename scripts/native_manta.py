"""Use an upstream trained MANTA stage-2 checkpoint for blind candidate scoring."""

import json
import os
import sys
from pathlib import Path

import torch

base = Path("data/vendor/manta").resolve()
sys.path[:0] = [str(base), str(base / "scripts")]
from eval_utils import load_eval_config
from model import extract_full_kv, get_model, load_adapter, truncate_kv_to_k


@torch.no_grad()
def main(root, folder):
    config = json.loads((root / "manifest.json").read_text())["config"]
    train, task, _ = load_eval_config(str(folder))
    if train["model_id"] not in (config["model"], "meta-llama/Llama-3.2-3B"):
        raise ValueError("MANTA must use Llama-3.2-3B base")
    m = get_model(config["model"], task, 0)
    m = load_adapter(m, str(folder / "output/instruction_adapter.pt")).eval()
    assert m.allocator is not None
    results = []
    for line in Path("data/external-test.jsonl").open():
        x = json.loads(line)

        def ids(v):
            return torch.tensor([v], device="cuda")

        pred = []
        slots = []
        for d in x["docs"]:
            kv, end, sizes = m.compress({"input_ids": ids(d)})
            _, keep = m.allocator.predict_k(
                extract_full_kv(kv),
                sizes,
                torch.tensor([config["epsilon"]], device="cuda"),
            )
            cache = truncate_kv_to_k(kv, keep, sizes)
            question = m.decoder.model.embed_tokens(ids(x["system"] + x["question"]))
            emb = torch.cat([m.special_tokens[1:2][None], question], dim=1)
            kwargs = {"inputs_embeds": emb, "past_key_values": cache, "use_cache": True}
            if task["use_pe"]:
                kwargs["position_ids"] = torch.arange(
                    end, end + emb.size(1), device=emb.device
                )[None]
            scores = m.decoder(**kwargs).logits[0, -1, x["label_ids"]]
            pred.append(int(scores.argmax()))
            slots.append(
                1 + sum(min(int(n), int(k)) for n, k in zip(sizes, keep, strict=True))
            )
        results.append(dict(gid=x["gid"], kind=x["kind"], pred=pred, slots=slots))
    import hashlib

    result = dict(
        method="MANTA",
        source="https://github.com/SII-ljh/MANTA",
        version="fd2393e9",
        model=config["model"],
        rows=results,
        input_sha256=hashlib.sha256(
            Path("data/external-test.jsonl").read_bytes()
        ).hexdigest(),
    )
    (root / "manta_predictions.json").write_text(json.dumps(result))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(os.environ["MANTA_DIR"]))

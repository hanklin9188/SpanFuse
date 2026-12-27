import json
import shutil
from collections import Counter
from pathlib import Path

import numpy
import scipy
import torch
import transformers
from transformers import AutoConfig, AutoTokenizer

from spc.data import groups, natural

c = json.loads(Path("configs/all.json").read_text())
model = Path(c["model"])
config = AutoConfig.from_pretrained(model, local_files_only=True)
assert (
    config.model_type == "llama"
    and config.hidden_size == 3072
    and config.num_hidden_layers == 28
)
assert list(model.glob("*.safetensors"))
tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
print(
    model,
    config.hidden_size,
    "A/B/C/D",
    [tok.encode(" " + a, add_special_tokens=False) for a in "ABCD"],
)
examples = groups(
    lambda x: tok.encode(x, add_special_tokens=False), "preflight", 100, 8, 128
)
assert all(len(d) == 1024 for p in examples for d in p.docs)
print("Pairs", len(examples), "QA", Counter(x["split"] for x in natural()))
print(
    "Versions",
    torch.__version__,
    transformers.__version__,
    numpy.__version__,
    scipy.__version__,
)
print("Free disk GiB", shutil.disk_usage(".").free // 2**30)
for file in [
    "../KVQuota/joint/backend.py",
    "../URTC/experiments/transformer_pareto/phase2/precision.py",
]:
    print(file, Path(file).exists())
print("CPU preflight passed")

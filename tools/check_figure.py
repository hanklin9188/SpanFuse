"""Check the selected text in the architecture diagram without running generation."""

import json
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

from transformers import AutoTokenizer

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from v4.engine import interval

model = os.environ.get("MODEL_PATH")
if not model:
    base = Path(os.environ.get("PAIR_BASE", root / "results/evidence-v3/full"))
    model = json.loads((base / "manifest.json").read_text())["config"]["model"]
tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
cells = {
    c.get("id"): c.get("value")
    for c in ET.parse(root / "figures/architecture-v4.drawio").iter("mxCell")
}
for i in range(3):
    text = " " + ". ".join(cells[f"phrase{i}-{j}"].rstrip(".") for j in range(3)) + "."
    ids = tok.encode(text, add_special_tokens=False)
    query = tok.encode(cells[f"question{i}"], add_special_tokens=False)
    start = interval(ids, query, 4)
    selected = tok.decode(ids[start : start + 4]).strip()
    assert selected == cells[f"phrase{i}-{int(i > 0) * 2}"]
    assert cells[f"evidence{i}"] in selected.split()
    print(i, start, selected)
from v4.engine import hard_budget
from spc.routing import uniform

plan = uniform(8192, 128, 8)
h = hard_budget(plan, "direct")
assert h == int(cells["hl"].split()[0]) and sum(plan) - h == int(cells["sl"].split()[0])

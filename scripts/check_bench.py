"""Check QA and plotting with a tiny random reader in a disposable directory."""

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch

from spc.extended import benchmarks
from spc.model import Reader


def main():
    torch.manual_seed(17)
    src = Path("results/check")
    r = Reader(json.loads(Path("configs/check.json").read_text()), True)
    enc = r.encoder().eval()
    cases = {}
    for line in Path("data/bench.jsonl").open():
        item = json.loads(line)
        if item["dataset"] in cases:
            continue
        item["context"] = item["context"][:240]
        cases[item["dataset"]] = json.dumps(item)
    assert len(cases) == 7
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "run"
        shutil.copytree(src, root)
        d = root / "17"
        original = Path.open
        f = Path(tmp) / "short.jsonl"
        f.write_text("\n".join(cases.values()))

        def redirect(p, *a, **kw):
            return original(f if p == Path("data/bench.jsonl") else p, *a, **kw)

        rows = []
        with patch.object(Path, "open", redirect):
            benchmarks(r, enc, enc, d, lambda tag, row: rows.append(row))
            resumed = []
            benchmarks(r, enc, enc, d, lambda tag, row: resumed.append(row))
        assert (
            rows == resumed
            and len(rows) == 35
            and all(x["status"] == "ok" for x in rows)
        )
        (d / "qa.jsonl").write_text(
            "".join(json.dumps(dict(v, seed=17)) + "\n" for v in rows)
        )
        subprocess.run(
            [os.environ["PLOT_PY"], "-m", "spc.report", str(root)], check=True
        )
        assert (root / "benchmarks.svg").is_file()
        print("35 QA smoke cases, cached replay and benchmark plot passed")


if __name__ == "__main__":
    main()

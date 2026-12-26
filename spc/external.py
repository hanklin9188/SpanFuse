"""Import comparable third-party outputs with exact group alignment."""

import json
import sys
from pathlib import Path


def compare(root, arm, source):
    metadata = json.loads((root / "manifest.json").read_text())
    pkg = json.loads(source.read_text())
    if not all(pkg.get(k) for k in ["version", "source", "model", "method", "rows"]):
        raise ValueError("missing provenance")
    if pkg["model"] != metadata["config"]["model"]:
        raise ValueError("Backbone mismatch. Report separately.")
    import hashlib

    if metadata["mode"] not in ["all", "gated"] or pkg["method"] != arm:
        raise ValueError("Protocol mismatch")
    if (
        pkg.get("input_sha256")
        != hashlib.sha256(Path("data/external-test.jsonl").read_bytes()).hexdigest()
    ):
        raise ValueError("Input digest mismatch")
    expected = {}
    for p in root.glob("*/scores.jsonl"):
        for row in map(json.loads, p.open()):
            if row["domain"] == "test" and row["method"] == "Full":
                expected[(row["gid"], row["kind"])] = row
    if not expected:
        raise ValueError("Need full test outputs")
    records = []
    for x in pkg["rows"]:
        key = x["gid"], x["kind"]
        y = expected.pop(key)
        if (
            len(x["pred"]) != 2
            or len(x["slots"]) != 2
            or not all(type(n) == int and n >= 1 for n in x["slots"])
            or not all(type(i) == int and 0 <= i < 4 for i in x["pred"])
            or x.get("gold", y["gold"]) != y["gold"]
        ):
            raise ValueError("unaligned outputs")
        records.append(
            dict(correct=x["pred"] == y["gold"], n=y["n"], m=sum(x["slots"]))
        )
    if expected:
        raise ValueError("partial output")
    summary = dict(
        method=arm,
        source=pkg["source"],
        version=pkg["version"],
        pairs=len(records),
        accuracy=sum(x["correct"] for x in records) / len(records),
        ratio=sum(x["n"] for x in records) / sum(x["m"] for x in records),
    )
    (root / ("external-" + Path(arm).name + ".json")).write_text(json.dumps(summary))
    print(summary)


if __name__ == "__main__":
    compare(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))

"""Check visibility of answer strings in original spans. Training examples only."""

from .run import cfg, schedule
from .engine import interval
from spc.routing import uniform
from transformers import AutoTokenizer
from .common import OUT, write
from spc.v3.study import tokens


def audit():
    tok = AutoTokenizer.from_pretrained(cfg["model"], local_files_only=True)
    counts = dict(blind=0, v4=0, raw=0)
    n = 0
    for group in schedule:
        if len(group) != 1:
            continue
        row = group[0]
        ids = tok.encode(row["context"], add_special_tokens=False)
        query = tok.encode(row["question"], add_special_tokens=False)
        slots = sum(uniform(len(ids), cfg["span"], 8))
        for name in counts:
            h = slots if name == "raw" else (slots + 1) // 2
            start = interval(ids, [] if name == "blind" else query, h)
            visible = " " + " ".join(tokens(tok.decode(ids[start : start + h]))) + " "
            counts[name] += int(
                any(
                    tokens(a) and (" " + " ".join(tokens(a)) + " ") in visible
                    for a in row["answers"]
                )
            )
        n += 1
    result = dict(training_rows=n, visible=counts)
    print(result)
    write(OUT / "visibility.json", result)


if __name__ == "__main__":
    audit()

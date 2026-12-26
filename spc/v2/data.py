import json
import random
import re
from collections import defaultdict
from pathlib import Path

from spc.data import natural


def edit_sets(rows, count, variants, seed):
    # Controlled lexical interventions, restricted to one unambiguous span.
    rng = random.Random(seed)
    buckets = defaultdict(list)
    for row in rows:
        a = row["answers"][0].strip()
        if not a or a.casefold() in row["question"].casefold():
            continue
        if a.isdigit():
            key = ("number", len(a))
        elif re.fullmatch(r"[A-Z][a-z]{2,18}", a):
            key = ("name", 0)
        else:
            continue
        if len(re.findall(r"(?<!\w)" + re.escape(a) + r"(?!\w)", row["context"])) != 1:
            continue
        buckets[key].append((row, a))
    result = []
    for group in buckets.values():
        pool = sorted(set(a for _, a in group))
        if len(pool) < variants:
            continue
        for row, original in group:
            options = [
                a
                for a in pool
                if a.casefold()
                not in (row["context"] + " " + row["question"]).casefold()
            ]
            if len(options) < variants - 1:
                continue
            answers = [original] + rng.sample(options, variants - 1)
            result.append(
                [
                    dict(
                        row,
                        context=re.sub(
                            r"(?<!\w)" + re.escape(original) + r"(?!\w)",
                            a,
                            row["context"],
                        ),
                        answers=[a],
                    )
                    for a in answers
                ]
            )
    rng.shuffle(result)
    if len(result) < count:
        raise ValueError(f"Need {count} eligible edit sets, found {len(result)}")
    return result[:count]


def datasets(c):
    data = natural()
    splits = {k: [x for x in data if x["split"] == k] for k in ("train", "dev", "test")}
    bench = [
        json.loads(line) for line in Path("data/bench.jsonl").read_text().splitlines()
    ]
    # V1 used the first 64 test questions. Keep the next examples for V2.
    train = splits["train"]
    random.Random(c["seed"]).shuffle(train)
    edits = edit_sets(train, c["steps"] // c["edit_every"], c["variants"], c["seed"])
    test = {"SQuAD": splits["test"][64 : 64 + c["test"]]}
    for key in ("HotpotQA", "RULER-8192"):
        offset = 64 if key == "HotpotQA" else 0
        test[key] = [x for x in bench if x["dataset"] == key][
            offset : offset + c["long"]
        ]
    held = edit_sets(splits["test"][64 + c["test"] :], c["edit_test"], 2, c["seed"] + 1)
    if any(len(x) < c["long"] for x in test.values()):
        raise ValueError("incomplete evaluation data")
    return train, edits, splits["dev"][: c["dev"]], test, held

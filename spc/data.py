"""One group owns both readings, all questions, interventions and templates."""

import hashlib
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Pair:
    gid: str
    kind: str
    docs: list
    prompt: list
    gold: list
    evidence: int
    nseg: int
    options: list
    other: int = -1


def seed(key):
    return int(hashlib.sha256(key.encode()).hexdigest()[:12], 16)


def generate(tok, split, i, n=8, L=128):
    gid = f"{split}-{i}"
    rng = random.Random(seed(gid))
    # The file id is never rendered. Calibration and test draw independently
    # from the same held-out generator; deliberately shifted tasks are separate.
    names = ["P" + str(u) for u in rng.sample(range(10000000000, 99999999999), 6)]
    low, high = (800, 1000) if "ood" in split else (100, 800)
    vals = rng.sample(range(low, high), 6)
    a, b, c, d, e, f = names
    families = ["swap", "negation", "time", "hop", "noise"]
    iid = split in ("cal", "test")
    family = rng.choice(families) if iid else families[i % 5]
    alt = "test" in split or "cal" in split
    if "long-test" in split or "ood" in split:
        # Each family covers both endpoints plus the middle even on short sweeps.
        pos = round(((i // 5) % 6) * (n - 1) / 5)
    else:
        pos = rng.randrange(n)
    other = (pos + rng.randrange(1, n)) % n
    allowed0 = rng.choice([False, True])
    wording = rng.randrange(3)

    def phrase(*variants):
        return variants[wording]

    def facts(changed):
        v = vals.copy()
        if changed and family == "swap":
            v[0], v[1] = v[1], v[0]
        allowed = allowed0 ^ (changed and family == "negation")
        link = c if changed and family == "hop" else b
        new = v[1] if changed and family == "time" else v[0]
        rows = [[] for _ in range(n)]

        def add(j, s):
            rows[j].append(s)

        def value(k):
            return (
                phrase(
                    f"{names[k]} owns {v[k]}.",
                    f"{names[k]} has {v[k]} credits.",
                    f"Account {names[k]} holds {v[k]}.",
                )
                if not alt
                else phrase(
                    f"Balance of {names[k]}: {v[k]}.",
                    f"The ledger records {v[k]} for {names[k]}.",
                    f"{v[k]} is assigned to {names[k]}.",
                )
            )

        if family == "negation":
            add(
                pos,
                f"{a} is {'allowed' if allowed else 'forbidden'} to enter."
                if not alt
                else f"Entry for {a}: {'permitted' if allowed else 'prohibited'}.",
            )
            q = phrase(
                f"Can {a} enter?", f"May {a} enter?", f"Is entry permitted for {a}?"
            )
            ans = "yes" if allowed else "no"
            opts = ["yes", "no", "unknown", "both"]
        elif family == "time":
            add(other, f"2020: {a} had {v[2]}.")
            add(
                pos,
                f"2024: {a} has {new}."
                if not alt
                else f"{a} balance in 2024 is {new}.",
            )
            q = phrase(
                f"Latest balance of {a}?",
                f"Current balance for {a}?",
                f"How much does {a} have now?",
            )
            ans = str(new)
            opts = list(map(str, vals[:4]))
        elif family == "hop":
            add(
                pos,
                f"{a} refers to {link}." if not alt else f"Reference for {a}: {link}.",
            )
            add(other, value(1))
            add(other, value(2))
            q = f"Balance of the person referenced by {a}?"
            ans = str(v[names.index(link)])
            opts = list(map(str, vals[:4]))
        else:
            add(pos, value(0))
            add(other, value(1))
            if family == "noise":
                add(other, f"{a}X has {v[2] if changed else v[3]}.")
            q = phrase(
                f"Balance of {a}?",
                f"How much does {a} have?",
                f"What amount belongs to {a}?",
            )
            ans = str(v[0])
            opts = list(map(str, vals[:4]))
        add((pos + 2) % n, value(5))
        return rows, [
            (q, ans, opts),
            (f"Balance of {f}?", str(v[5]), list(map(str, vals[2:]))),
        ]

    sides = [facts(x) for x in (False, True)]
    docs = [[], []]
    for j in range(n):
        parts = [tok(" ".join(rows[j])) for rows, _ in sides]
        gap = L - max(map(len, parts))
        if gap < 0:
            raise ValueError("Segment too short for evidence")
        fill = tok(
            " ".join(
                rng.choices(
                    "hill river bird stone cloud road trail field tree lake".split(),
                    k=L + 3,
                )
            )
        )
        start = rng.randrange(gap + 1)
        for doc, p in zip(docs, parts):
            doc.extend(fill[:start] + p + fill[start : start + L - start - len(p)])
    assert all(len(d) == n * L for d in docs)
    for k in range(2):
        q, _, opts = sides[0][1][k]
        rng.shuffle(opts)
        answers = [opts.index(s[1][k][1]) for s in sides]
        assert (answers[0] != answers[1]) == (k == 0 and family != "noise")
        prompt = tok(
            "\n"
            + q
            + " "
            + " ".join(f"{x}. {v}" for x, v in zip("ABCD", opts))
            + "\nAnswer:"
        )
        yield Pair(
            gid,
            family if not k else "irrelevant-" + family,
            docs,
            prompt,
            answers,
            (pos + 2) % n if k else pos,
            n,
            opts,
            other,
        )


def groups(tok, split, count, n, L):
    return [p for i in range(count) for p in generate(tok, split, i, n, L)]


def natural(path=Path("data/qa.jsonl")):
    if not path.exists():
        return []
    seen = {}
    rows = []
    for line in path.read_text().splitlines():
        x = json.loads(line)
        for k in (
            "context",
            "answers",
            "question",
            "source_id",
            "split",
            "dataset",
            "license",
            "revision",
        ):
            if not x.get(k):
                raise ValueError(k)
        assert isinstance(x["answers"], list) and x["split"] in (
            "train",
            "dev",
            "test",
            "pilot",
        )
        for key in (x["source_id"], re.sub(r"\s+", " ", x["context"]).strip().lower()):
            if seen.setdefault(key, x["split"]) != x["split"]:
                raise ValueError("QA split overlap")
        rows.append(x)
    return rows

"""Extract one prompt per SQuAD v1.1 paragraph, split by article."""

import hashlib
import json
import random
import re
import urllib.request
from pathlib import Path

root = Path("data")
seen = set()
items = []
for source, checksum in [
    ("train", "3527663986b8295af4f7fcdff1ba1ff3f72d07d61a20f487cb238a6ef92fd955"),
    ("dev", "95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9"),
]:
    path = root / (source + ".json")
    if not path.exists():
        urllib.request.urlretrieve(
            "https://rajpurkar.github.io/SQuAD-explorer/dataset/"
            + source
            + "-v1.1.json",
            path,
        )
    assert hashlib.sha256(path.read_bytes()).hexdigest() == checksum, (
        "SQuAD checksum mismatch"
    )
    articles = json.loads(path.read_text())["data"]
    random.Random(17).shuffle(articles)
    for i, article in enumerate(articles):
        split = (
            ("train" if i >= 25 else "dev")
            if source == "train"
            else ("pilot" if i % 2 else "test")
        )
        for j, p in enumerate(article["paragraphs"]):
            k = re.sub(r"\s+", " ", p["context"]).strip().lower()
            if k in seen:
                continue
            seen.add(k)
            q = p["qas"][0]
            a = [x["text"] for x in q["answers"]]
            assert all(x in p["context"] for x in a)
            items.append(
                dict(
                    dataset="SQuAD",
                    license="CC BY-SA 4.0",
                    revision="1.1",
                    split=split,
                    source_id=article["title"] + "-" + str(j),
                    context=p["context"],
                    question=q["question"],
                    answers=a,
                )
            )
random.Random(17).shuffle(items)
with (root / "qa.jsonl").open("w") as f:
    for x in items:
        f.write(json.dumps(x) + "\n")
print("SQuAD", len(items))

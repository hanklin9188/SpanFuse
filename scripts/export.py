import json
from pathlib import Path

from transformers import AutoTokenizer

from spc.data import generate

c = json.loads(Path("configs/all.json").read_text())
tok = AutoTokenizer.from_pretrained(c["model"], local_files_only=True)
with Path("data/external-test.jsonl").open("w") as f:
    for i in range(c["test"]):
        for p in generate(
            lambda s: tok.encode(s, add_special_tokens=False), "test", i, 8, 128
        ):
            f.write(
                json.dumps(
                    dict(
                        gid=p.gid,
                        system=tok.encode(
                            "Read these records. Answer the question.\n",
                            add_special_tokens=False,
                        ),
                        label_ids=[
                            tok.encode(" " + v, add_special_tokens=False)[0]
                            for v in "ABCD"
                        ],
                        kind=p.kind,
                        docs=p.docs,
                        question=p.prompt,
                        labels=[" A", " B", " C", " D"],
                    )
                )
                + "\n"
            )

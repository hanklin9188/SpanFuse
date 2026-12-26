import json
import sys
from pathlib import Path

from spc.evaluate import scores

folder = Path(sys.argv[1])
answers = {
    (x["dataset"], x["source_id"]): x["answers"]
    for x in json.loads((folder / "items.json").read_text())
}
rows = json.loads((folder / "native.json").read_text())
for x in rows:
    x["f1"] = max(
        scores(x["answer"], v)[1] for v in answers[x["dataset"], x["source_id"]]
    )
assert len(rows) == 3 * len(answers)
(folder / "native-scored.json").write_text(json.dumps(rows))

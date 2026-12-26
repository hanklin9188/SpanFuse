"""Fetch and verify only the two pinned MANTA corpora."""

import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

root = Path("data/native")


def download(args):
    name, k, size, url, sha = args
    assert Path(k).name == k
    dest = root / name / k
    dest.parent.mkdir(exist_ok=True, parents=True)
    part = dest.with_suffix(dest.suffix + ".partial")
    if dest.exists() and dest.stat().st_size == size:
        return
    for i in range(6):
        try:
            start = part.stat().st_size if part.exists() else 0
            if start < size:
                with requests.get(
                    url,
                    headers={"Range": f"bytes={start}-", "Accept-Encoding": "identity"},
                    stream=True,
                    timeout=(20, 75),
                ) as r:
                    r.raise_for_status()
                    if r.status_code == 200:
                        start = 0
                    elif not r.headers.get("Content-Range", "").startswith(
                        f"bytes {start}-"
                    ):
                        raise ValueError("range mismatch")
                    with part.open("ab" if start else "wb") as w:
                        for chunk in r.iter_content(2**20):
                            w.write(chunk)
            assert part.stat().st_size == size
            if (
                sha
                and hashlib.file_digest(part.open("rb"), "sha256").hexdigest() != sha
            ):
                part.unlink()
                raise ValueError("digest mismatch")
            if k.endswith(".json"):
                json.load(part.open())
            part.replace(dest)
            print("OK", name, k, flush=True)
            return
        except Exception as e:
            print(
                name,
                k,
                type(e).__name__,
                getattr(getattr(e, "response", None), "status_code", None),
                flush=True,
            )
            if i == 5:
                raise
            time.sleep(2**i)


if __name__ == "__main__":
    items = json.loads(Path("scripts/manta-corpora.json").read_text())
    assert len(items) == 34
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(download, items))
    print("MANTA corpora ready", len(items))

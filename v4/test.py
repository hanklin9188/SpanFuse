import torch as t
from spc.model import Reader
from .engine import interval, encode, summaries
from spc.v2.encoder import compress
from spc.routing import uniform
from .run import cfg, tasks
from spc.v2.train import build
from .measure import assess

assert interval([3, 4, 5, 6, 7], [6, 7], 2) == 3
assert interval([1, 2, 3, 4], [], 2) == 1
assert interval([1, 1, 2, 3, 4], [1, 2, 3], 3) == 1
with t.inference_mode():
    r = Reader(cfg, tiny=True)
    enc = build(r, "budget", None).eval()
    for n in (1, 16, 129, 8192):
        ids = list(range(128)) * (n // 128) + list(range(n % 128))
        plan = uniform(n, enc.L, 8)
        start = t.tensor([0, *plan[:-1]]).cumsum(0)
        t.testing.assert_close(
            summaries(enc, r.emb(ids), 8),
            compress(enc, r.emb(ids), 8)[start],
            rtol=2e-4,
            atol=1e-5,
        )
        for name in ("raw", "blind", "pool", "v4", "v3", "direct"):
            z, m = encode(r, enc, ids, 8, name, [18, 19])
            assert len(z) == m["slots"] and t.isfinite(z).all()
            if n == 8192:
                assert len(z) == 1024
                if name == "direct":
                    assert m["hard"] == 960
    for task in ("Edits", "SQuAD"):
        assess(r, enc, "v4", tasks[task][0], 8, task)
print("PASS question routing, fixed slots and tiny reader")

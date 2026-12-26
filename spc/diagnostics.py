import torch as t

from .model import gather
from .routing import uniform


@t.no_grad()
def spectra(r, enc, i):
    # Fixed set of four questions. Each edit swaps two balances.
    values = [100 + i % 100, 300 + i % 100, 500 + i % 100, 700 + i % 100]
    names = [f"M{i}x{j}" for j in range(8)]
    prompts = [
        r.tok(
            f"\nBalance of {name}? "
            + " ".join(f"{x}. {v}" for x, v in zip("ABCD", values))
            + "\nAnswer:"
        )
        for name in names[:4]
    ]

    background = r.tok(
        " The account records are maintained in this ledger." * (1 + i % 7)
    )
    distractors = [f"Other{i}X{j} owns {700 + j}." for j in range(i % 5)]
    filler = background + r.tok(" ".join(distractors))

    def read(v):
        d = r.tok(" ".join(f"{a} owns {b}." for a, b in zip(names, v)))
        d += filler
        raw = r.emb(d)
        z = gather(r.encode(enc, d)[0], uniform(len(d), enc.L, 8))

        def point(x):
            return (
                t.cat([(0.5 * r.score(x, q).log_softmax(-1)).exp() for q in prompts])
                .double()
                .cpu()
                / 2
            )

        h = t.cat([r.read(raw, q, hidden=True)[0] for q in prompts]).double().cpu()
        return point(raw), point(z), h

    v = values * 2
    a, b, h = read(v)
    cols = []
    import itertools
    import random

    choices = [
        (j, k) for j, k in itertools.combinations(range(8), 2) if j < 4 and v[j] != v[k]
    ]
    random.Random(i).shuffle(choices)
    for j, k in choices:
        u = v.copy()
        u[j], u[k] = u[k], u[j]
        x, y, z = read(u)
        cols.append((x - a, y - b, z - h))
    A, B, H = [t.stack(v, 1) for v in zip(*cols)]
    n = A.size(1) // 2
    X, Y = A[:, :n], A[:, n:]
    U, s, V = t.linalg.svd(X, full_matrices=False)
    energy = s.square().sum()
    k = int((s.square().cumsum(0) < 0.95 * energy).sum() + 1) if energy else 0

    def err(Q):
        return float(
            (Y - Q @ (Q.T @ Y)).square().sum() / Y.square().sum().clamp_min(1e-20)
        )

    rng = t.Generator().manual_seed(i)
    random_basis = t.linalg.qr(
        t.randn(len(A), max(k, 1), generator=rng, dtype=t.double)
    ).Q[:, :k]
    # Use hidden principal sample directions mapped into response coordinates.
    H0 = H[:, :n] - H[:, :n].mean(1, keepdim=True)
    basis = t.linalg.eigh(H0.T @ H0).eigenvectors.flip(1)[:, :k]
    return dict(
        gid=i,
        context_length=len(filler)
        + len(r.tok(" ".join(f"{a} owns {b}." for a, b in zip(names, v)))),
        entities=8 + len(distractors),
        k95=k,
        energy=float(energy / n),
        spectrum=s.tolist(),
        truncated=k == min(X.shape),
        heldout=err(U[:, :k]),
        random=err(random_basis),
        hidden=err(t.linalg.qr(X @ basis).Q),
        delta=float((A[:, n:] - B[:, n:]).square().sum() / Y.size(1)),
        edits=len(cols),
        local_bound_nonzero=False,
    )

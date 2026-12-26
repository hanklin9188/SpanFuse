import torch as t


@t.no_grad()
def features(r, p, h):
    x = r.emb(p.docs[0]).float().reshape(p.nseg, -1, r.embed.weight.size(1))
    gram = x @ x.transpose(1, 2)
    vals = t.linalg.eigvalsh(gram).flip(1).clamp_min(0)
    energy = vals.sum(1, keepdim=True)
    rank = (vals.cumsum(1) < 0.95 * energy).sum(1, keepdim=True).float() + 1
    density = t.tensor(
        [
            [sum(ch.isdigit() for ch in r.tokenizer.decode(v))]
            for v in t.tensor(p.docs[0]).reshape(p.nseg, -1).tolist()
        ],
        dtype=t.float32,
    )

    def expand(y):
        return t.nn.functional.pad(y.cpu(), (0, h.size(1) - y.size(1)))

    return dict(
        density=expand(density / 128),
        energy=expand(energy / 128),
        pca=expand(
            t.cat([energy / 128, rank / 128, vals[:, :8] / energy.clamp_min(1e-10)], 1)
        ),
    )

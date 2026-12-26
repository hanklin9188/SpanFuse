"""Local response geometry on the sphere of square-root probabilities."""

import torch as t


def tangent(anchor, points):
    # Spherical log at the unedited document. All points share vocabulary coordinates.
    dot = (points @ anchor).clamp(0, 1)
    sin = (1 - dot.square()).clamp_min(1e-8).sqrt()
    scale = t.where(
        dot > 0.9999, 1 + (1 - dot) / 3, t.acos(dot.clamp_max(0.99999)) / sin
    )
    return (points - dot[:, None] * anchor) * scale[:, None]


def response_loss(logits, teacher, mode="geometry", energy=0.95):
    if not 0 < energy <= 1 or mode not in ("geometry", "isotropic", "rank1"):
        raise ValueError("geometry settings")
    dtype = t.float64 if logits.dtype == t.float64 else t.float32
    target = teacher.detach().to(dtype)
    s = (logits.to(dtype).log_softmax(-1) * 0.5).exp()
    # Both sets use the same anchor so no tangent vectors from different spaces are compared.
    anchor = target[0]
    x = tangent(anchor, target[1:])
    y = tangent(anchor, s[1:]) - tangent(anchor, s[:1])
    gram = x @ x.T
    eig, left = t.linalg.eigh(gram)
    eig = eig.flip(0).clamp_min(0)
    total = eig.sum()
    residual = y - x
    if float(total) < 1e-7:
        return logits.sum() * 0, dict(
            k95=0,
            energy=0.0,
            rank=0,
            projected=0.0,
            error=float(residual.detach().square().sum()),
        )
    k = min(len(eig), int((eig.cumsum(0) < energy * total).sum()) + 1)
    rank = 1 if mode == "rank1" else k
    # Basis of teacher response differences, computed from the small edit Gram matrix.
    basis = (left.flip(1)[:, :rank].T @ x) / eig[:rank, None].clamp_min(1e-10).sqrt()
    projected = (residual @ basis.T).square().sum()
    err = residual.square().sum()
    # Keep some penalty off the estimated subspace to discourage spurious changes.
    loss = err if mode == "isotropic" else 0.25 * err + 0.75 * projected
    return loss / len(x), dict(
        k95=k,
        energy=float(total),
        rank=rank if mode != "isotropic" else 0,
        projected=float(projected.detach()),
        error=float(err.detach()),
    )


def confidence(teacher, labels):
    # Trust the frozen teacher only to the extent that it tracks the edited answer.
    p = teacher.square()[:, labels]
    return ((p.diag() - p[0]).clamp_min(0)[1:].mean() / 0.05).clamp_max(1).detach()

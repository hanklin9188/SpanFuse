"""Controlled comparisons on a shared reader. Never relabel as native scores."""

import copy
import sys
from pathlib import Path

import torch as t
from torch.nn import functional as F

from .evaluate import banks_for, evaluate, pairs
from .model import gather
from .routing import Head, exact_plan, predict, uniform
from .train import paired, save, teacher


def upstream():
    p = str(Path("data/vendor/manta").resolve())
    if p not in sys.path:
        sys.path.insert(0, p)
    from model import (
        ElasticAllocator,
        allocator_loss,
        compute_oracle_k,
        monotone_keep_logprob,
    )

    return ElasticAllocator, allocator_loss, compute_oracle_k, monotone_keep_logprob


@t.no_grad()
def kv(r, z):
    layer = r.model.model.layers[0]
    x = layer.input_layernorm(z)
    a = layer.self_attn
    return t.stack((a.k_proj(x), a.v_proj(x)), 1).unsqueeze(1).float()


def elastic(r, enc, groups, out):
    """Fit upstream survival loss on single-chunk excess NLL, then rank prefixes."""
    Alloc, bce, oracle, logp = upstream()
    d = r.model.model.layers[0].self_attn.k_proj.out_features
    t.manual_seed(818)
    net = Alloc(num_layers=1, d_kv=d, max_tokens=64, d_hidden=128).to(r.device)
    dest = out / "elastic.pt"
    if dest.exists():
        net.load_state_dict(t.load(dest, weights_only=True, map_location=r.device))
    else:
        opt = t.optim.AdamW(net.parameters(), lr=5e-4)
        for i, g in enumerate(pairs(groups)[: r.c["route_train"]]):
            p = g[0]
            with t.no_grad():
                banks, _ = banks_for(r, enc, p)
                j = i % p.nseg
                values = {}
                for k in (2, 4, 8, 16, 32, 64):
                    m = [16] * p.nseg
                    m[j] = k
                    v = sum(
                        evaluate(r, enc, x, 1, plans=(m, m), banks=banks)["nll"]
                        for x in g
                    ) / len(g)
                    values[k] = t.tensor([v], device=r.device)
                ref = t.stack(
                    [
                        F.cross_entropy(
                            teacher(r, x), t.tensor(x.gold, device=r.device)
                        )
                        for x in g
                    ]
                ).mean()[None]
                features = kv(r, banks[0][j : j + 1])
            for eps in (0.01, 0.05, 0.1, 0.25):
                tolerance = t.tensor([eps], device=r.device)
                target = oracle(values, ref, tolerance, k_choices=sorted(values))
                logits = net(features, [64], tolerance)
                loss = bce(logits, [64], [target])
                opt.zero_grad()
                loss.backward()
                opt.step()
        save(dest, net.state_dict())

    @t.no_grad()
    def costs(z):
        logits = net(kv(r, z), [64], t.tensor(r.c["epsilon"], device=r.device))[0]
        survival = logp(logits)[0].exp().cumsum(-1)
        return -survival[:, [0, 1, 3, 7, 15, 31, 63]]

    return costs


def tune(r, base, training, samples, out, joint):
    enc = copy.deepcopy(base)
    t.manual_seed(817)
    head = Head(r.c["width"] * 2).to(r.device)
    opt = t.optim.AdamW(list(enc.parameters()) + list(head.parameters()), lr=5e-5)
    for group, (_, plans, values) in zip(pairs(training), samples):
        p = group[0]
        opt.zero_grad()
        paired(
            r, enc, p, uniform(len(p.docs[0]), enc.L, 8), "pair", r.c.get("beta", 1.0)
        )
        _, features = r.encode(enc, p.docs[0])
        y = t.tensor([v["loss"] for v in values], device=r.device)
        loss = F.huber_loss(
            predict(head, features if joint else features.detach(), plans), y
        )
        loss.backward()
        t.nn.utils.clip_grad_norm_(
            list(enc.parameters()) + list(head.parameters()), 1.0
        )
        opt.step()
    save(
        out / ("joint.pt" if joint else "detached.pt"),
        (enc.state_dict(), head.state_dict()),
    )
    return enc.eval(), head.eval()


def controls(r, enc, training, test, out, emit):
    samples = t.load(out / "cost_train.pt", weights_only=False)
    elastic_cost = elastic(r, enc, training, out)
    for joint in (False, True):
        tuned, head = tune(r, enc, training, samples, out, joint)
        with t.no_grad():
            for group in pairs(test):
                p = group[0]
                banks, h = banks_for(r, tuned, p)
                plan = exact_plan(head(h[0]), [enc.L] * p.nseg, len(p.docs[0]) // 8)
                for x in group:
                    row = evaluate(r, tuned, x, 8, plans=(plan, plan), banks=banks)
                    emit(
                        "scores",
                        dict(
                            row,
                            method="Joint" if joint else "Detached",
                            domain="test",
                            ratio=8,
                        ),
                    )
    with t.no_grad():
        for group in pairs(test):
            p = group[0]
            banks, _ = banks_for(r, enc, p)
            doc = r.emb(p.docs[0]).float().view(p.nseg, enc.L, -1)
            spread = doc.var(1).mean(-1)
            ladder = t.tensor([1, 2, 4, 8, 16, 32, 64], device=r.device)
            elastic_values = elastic_cost(banks[0])
            for ratio in (4, 8):
                budget = len(p.docs[0]) // ratio
                for x in group:
                    query = r.emb(x.prompt).float()
                    rel = (
                        (F.normalize(doc, dim=-1) @ F.normalize(query, dim=-1).T)
                        .amax(1)
                        .mean(-1)
                    )
                    for label, cost in [
                        ("MANTA-allocator", elastic_values),
                        ("Dispersion", spread[:, None] / ladder),
                        ("Query-aware", rel[:, None] / ladder),
                    ]:
                        plan = exact_plan(cost, [enc.L] * p.nseg, budget)
                        row = evaluate(
                            r, enc, x, ratio, plans=(plan, plan), banks=banks
                        )
                        emit(
                            "scores",
                            dict(
                                row,
                                method=label,
                                domain="oracle" if label == "Query-aware" else "test",
                                ratio=ratio,
                            ),
                        )
                    # Adaptive document-level cascade uses the question and pays for each pass.
                    for passes, k in enumerate((64, 32, 16, 8, 4, 2), 1):
                        plan = uniform(len(x.docs[0]), enc.L, k)
                        logits = t.stack(
                            [r.score(gather(bank, plan), x.prompt) for bank in banks]
                        )
                        if logits.softmax(-1).amax(-1).min() >= 0.8 or k == 2:
                            break
                    row = evaluate(r, enc, x, ratio, plans=(plan, plan), banks=banks)
                    if ratio == 8:
                        emit(
                            "scores",
                            dict(
                                row,
                                method="Confidence-cascade",
                                passes=passes,
                                domain="oracle",
                                ratio=k,
                            ),
                        )

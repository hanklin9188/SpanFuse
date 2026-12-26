import json
import random

import torch as t

from spc.train import save

from .encoder import Conditional, compress
from .geometry import confidence, response_loss


def build(r, arm, base):
    enc = r.encoder()
    if base:
        enc.load_state_dict(t.load(base, map_location="cpu", weights_only=True))
    if arm not in ("v1", "no_eos", "eos"):
        enc = Conditional(enc).to(r.device)
    return enc


def prompt(r, row):
    return r.tok("\n" + row["question"] + row.get("suffix", "\nAnswer:"))


def target(r, row, eos=True):
    ids = r.tok(" " + row["answers"][0])[:63]
    if not ids:
        raise ValueError("empty answer")
    return ids + ([r.tokenizer.eos_token_id % r.embed.num_embeddings] if eos else [])


def first_difference(answers):
    # Number answers often share the leading whitespace token.
    return next((i for i, vals in enumerate(zip(*answers)) if len(set(vals)) > 1), None)


def update(r, enc, group, ratio, arm, c):
    use_geo = arm in ("geometry", "rank1", "isotropic") and len(group) > 1
    answers = [target(r, x, arm != "no_eos") for x in group]
    docs = [r.tok(x["context"]) for x in group]
    questions = [prompt(r, x) for x in group]
    offset = first_difference(answers)
    audit = {}
    gradient = None

    def predict(i):
        a = answers[i]
        z = compress(enc, r.emb(docs[i]), ratio)
        return r.read(z, questions[i] + a[:-1], len(a))

    if use_geo and offset is not None:
        # Pass one uses no activation tape. Pass two propagates the exact response
        # gradient for each edit separately, keeping peak memory bounded.
        with t.no_grad():
            teacher = t.stack(
                [
                    r.read(r.emb(d), q + a[:offset])[0]
                    for d, q, a in zip(docs, questions, answers)
                ]
            )
            teacher = (teacher.log_softmax(-1) * 0.5).exp()
            samples = t.stack([predict(i)[offset] for i in range(len(group))])
        samples.requires_grad_(True)
        loss, audit = response_loss(samples, teacher, arm, c["energy"])
        weight = confidence(teacher, [a[offset] for a in answers])
        gradient = t.autograd.grad(c["weight"] * weight * loss, samples)[0]
        audit.update(
            weight=float(weight),
            geometry=float(loss.detach()),
            gradient=float(gradient.norm()),
        )
    ce = 0.0
    for i, a in enumerate(answers):
        logits = predict(i)
        loss = t.nn.functional.cross_entropy(
            logits, t.tensor(a, device=r.device)
        ) / len(group)
        ce += float(loss.detach())
        if gradient is not None:
            loss = loss + logits[offset] @ gradient[i]
        loss.backward()
    return dict(audit, ce=ce, ratio=ratio, edits=len(group) - 1)


def train(r, c, arm, base, trainset, edits, out):
    t.manual_seed(c["seed"])
    enc = build(r, arm, base)
    dest = out / (arm + ".pt")
    if dest.exists():
        enc.load_state_dict(t.load(dest, map_location="cpu", weights_only=True))
        return enc.eval()
    opt = t.optim.AdamW(enc.parameters(), lr=c["lr"])
    resume = dest.with_suffix(".resume")
    logs = []
    if resume.exists():
        state = t.load(resume, map_location="cpu", weights_only=True)
        enc.load_state_dict(state["encoder"])
        opt.load_state_dict(state["optimizer"])
        logs = state["logs"]
    for step in range(len(logs) + 1, c["steps"] + 1):
        group = (
            edits[step // c["edit_every"] - 1]
            if step % c["edit_every"] == 0
            else [trainset[step - 1]]
        )
        ratio = random.Random(c["seed"] + step).choice([4, 8, 8, 8])
        opt.zero_grad(set_to_none=True)
        metrics = update(r, enc, group, ratio, arm, c)
        metrics["grad"] = float(
            t.nn.utils.clip_grad_norm_(enc.parameters(), 1.0, error_if_nonfinite=True)
        )
        logs.append(dict(arm=arm, step=step, **metrics))
        opt.step()
        if step % 50 == 0 or step == c["steps"]:
            save(
                resume,
                dict(encoder=enc.state_dict(), optimizer=opt.state_dict(), logs=logs),
            )
            print("Training", arm, step, c["steps"], metrics, flush=True)
    (out / (arm + ".json")).write_text(json.dumps(logs, allow_nan=False))
    save(dest, enc.state_dict())
    resume.unlink(missing_ok=True)
    return enc.eval()

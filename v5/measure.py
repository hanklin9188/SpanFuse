import time

import torch as t

from spc.v3.study import document, metrics, prompt, target, tokens

from .engine import encode


@t.no_grad()
def predict(r, enc, policy, row, ratio, number=False):
    doc = document(r, row)
    z, meta = encode(r, enc, doc, ratio, policy, r.tok(row["question"]))
    q = prompt(r, row)
    answer = r.generate(z, q, steps=32)
    a = target(r, row, False)
    return dict(
        id=row["source_id"],
        answer=answer,
        nll=-float(r.logprob(z, q, a).mean()),
        tokens=len(doc),
        **metrics(answer, row["answers"], number),
        **meta,
    )


def assess(r, enc, policy, row, ratio, task):
    if task != "Edits":
        return predict(r, enc, policy, row, ratio, task in ("RULER", "Archive"))
    x, y = [predict(r, enc, policy, z, ratio) for z in row]
    return {
        "id": x["id"],
        "f1": x["em"] * y["em"],
        "em": x["em"] * y["em"],
        "recall": x["recall"] * y["recall"],
        "changed": int(tokens(x["answer"]) != tokens(y["answer"])),
        "nll": (x["nll"] + y["nll"]) / 2,
        "split": max(x.get("split", 0), y.get("split", 0)),
        "refund": x.get("refund", 0) + y.get("refund", 0),
        "before": x["answer"],
        "after": y["answer"],
        "tokens": x["tokens"] + y["tokens"],
        "slots": x["slots"] + y["slots"],
        "hard": x["hard"] + y["hard"],
        "complete": x["complete"] and y["complete"],
    }


@t.no_grad()
def timed(r, enc, policy, text, b, k):
    def clock():
        t.cuda.synchronize()
        return time.perf_counter()

    t.cuda.reset_peak_memory_stats()
    start = clock()
    inputs = []
    question = "What is the verification number?"
    for source in text if isinstance(text, list) else [text]:
        doc = r.tok(source)[:8192]
        if len(doc) != 8192:
            raise ValueError("timing length")
        z, m = encode(r, enc, doc, 8, policy, r.tok(question))
        if enc is not None and len(z) != 1024:
            raise ValueError("budget")
        inputs.append(
            t.cat((r.emb(r.sys), z, r.emb(r.tok("\n" + question + " Answer:"))))
        )
    x = t.stack(inputs).expand(b, -1, -1)
    ready = clock()
    cache = None
    for i in range(k):
        o = r.model(
            inputs_embeds=x, past_key_values=cache, use_cache=True, logits_to_keep=1
        )
        cache = o.past_key_values
        x = r.embed(o.logits[:, -1:].argmax(-1))
        if i == 0:
            first = clock()
    end = clock()
    return dict(
        **m,
        ms=1000 * (end - start),
        encode_ms=1000 * (ready - start),
        ttft=1000 * (first - start),
        tpot=1000 * (end - first) / (k - 1),
        tps=k * b / (end - start),
        peak=t.cuda.max_memory_allocated() / 2**30,
    )

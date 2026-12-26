def keep(length, budget):
    # Evenly distribute soft slots across the document, favoring earlier
    # learned queries in each segment. Allocation uses only integer arithmetic.
    total = sum(length)
    counts = []
    before = 0
    for m in length:
        counts.append((before + m) * budget // total - before * budget // total)
        before += m
    return [start + j for start, k in zip(_offsets(length), counts) for j in range(k)]


def _offsets(xs):
    offset = 0
    for x in xs:
        yield offset
        offset += x


def shape(text):
    """Coarse lexical class, never uses the evaluation question or gold."""
    s = text.strip()
    return (
        "blank"
        if not s
        else "decimal"
        if s.isdecimal()
        else "upper"
        if s.isupper()
        else "title"
        if s.istitle()
        else "word"
        if s.isalpha()
        else "other"
    )


def learn(r, schedule):
    from collections import Counter

    bg, fg = Counter(), Counter()
    for group in schedule:
        if len(group) != 2:
            continue
        for x in group:
            bg.update(r.tok(x["context"]))
            fg.update(r.tok(" " + x["answers"][0]))
    labels = [shape(r.tokenizer.decode([i])) for i in range(r.tokenizer.vocab_size)]

    def counts(c):
        out = Counter()
        for k, n in c.items():
            out[labels[k]] += n
        return out

    a, b = counts(fg), counts(bg)
    return [(a[k] + 1) / (b[k] + 1) for k in labels]

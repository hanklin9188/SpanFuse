import random

from .engine import layout, route


def check():
    rng = random.Random(817)
    for n in range(8, 220):
        ids = [rng.randrange(40) for _ in range(n)]
        q = list(range(10))
        k = n // 2
        a, b = route(ids, q, k, False)[0]
        for method in ["split", "refund", "guarded"]:
            ix, seg = layout(ids, q, k + (n + 15) // 16, 16, k, method)
            assert len(ix) == len(set(ix)) and ix == sorted(ix)
            assert set(q) & set(ids[a:b]) <= {ids[i] for i in ix}
            assert len(ix) + len(seg) == k + (n + 15) // 16
    assert len(route([1] + [0] * 30 + [2], [1, 2], 8, True)) == 2
    assert layout(list(range(20)), [0], 10, 8, 8, "refund")[0] == list(range(9))
    print("PASS evidence inclusion and budget")


if __name__ == "__main__":
    check()

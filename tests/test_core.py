import itertools
import math
import unittest

import torch as t

from spc.routing import K, allocate, risks, slack, solve
from spc.statistics import contrasts


class Core(unittest.TestCase):
    def test_dp(self):
        t.manual_seed(1)
        C = t.rand(4, 7).tolist()
        L = [128, 5, 9, 1]
        truth = {}
        for p in itertools.product(
            *[[k for k in K if k <= n and (k > 1 or n == 1)] for n in L]
        ):
            cost = sum(x[K.index(k)] for x, k in zip(C, p)) / 4
            truth[sum(p)] = min(truth.get(sum(p), (math.inf, ())), (cost, p))
        self.assertEqual(solve(C, L), truth)

    def test_cal(self):
        self.assertTrue(math.isinf(slack([0] * 18, 0.05)))
        self.assertEqual(slack([-0.1] * 19, 0.05), 0)
        self.assertIsNone(allocate([(0.5, [2])], 0.1, 0.1))
        self.assertEqual(allocate([(0.9, [2]), (0.05, [4]), (0.8, [8])], 0.0, 0.1), [4])

    def test_ties(self):
        x = t.zeros(2, 4)
        self.assertEqual(risks(x, x, t.tensor([1, 2]))["common"], 1.0)
        for _ in range(50):
            a = t.randn(2, 4)
            r = risks(a, a + t.randn_like(a) * 0.1, t.tensor([0, 1]))
            self.assertLessEqual(r["flip"], r["direct"])
            self.assertLessEqual(r["direct"], r["common"] + 1e-10)

    def test_group(self):
        rows = [
            dict(seed=s, domain="test", method=m, ratio=k, correct=1, gid="a", kind=j)
            for j in ["x", "y"]
            for s in [1, 2]
            for m, k in [("Pair", 8), ("Full", 1)]
        ]
        result = list(contrasts(rows, [], 10, 2))[0]
        self.assertEqual(result["groups"], 1)
        self.assertIsNone(result["quality_pass"])

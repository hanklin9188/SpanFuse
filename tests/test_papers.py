import unittest

import torch

from baselines.papers import calibrate, cascade, label, predictor, rouge1


class PaperTests(unittest.TestCase):
    def test_label(self):
        self.assertIsNone(label([0.0, 0.2, 0.3, 0.4]))
        self.assertEqual(label([0.7, 0.83, 0.77, 0.9]), 1)
        self.assertAlmostEqual(rouge1("Two blue fish", "blue fish"), 0.8)

    def test_cascade(self):
        rows = [
            dict(confidence=-1.0, f1=v, slots=2**k)
            for k, v in enumerate([0.0, 0.0, 1.0, 1.0])
        ]
        self.assertEqual(cascade(rows, calibrate([rows])), 2)
        self.assertEqual(cascade(rows, [0.0, 0.0, 0.0]), 3)

    def test_learned(self):
        self.assertIsNone(predictor([], [], 8))
        m = predictor(list(torch.eye(8)), [0, 1, 2, 3] * 2, 8)
        self.assertEqual(m(torch.ones(8)).shape, (4,))

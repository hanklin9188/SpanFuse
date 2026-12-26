import json
import unittest
from pathlib import Path

import torch

from spc.data import natural
from spc.evaluate import qa_eval
from spc.model import Reader
from spc.routing import Head
from spc.train import qa_loss


class ReaderCheck(unittest.TestCase):
    @unittest.skipUnless(
        Path("data/qa.jsonl").exists(), "Run prepare to test natural QA"
    )
    def test_qa_and_generation(self):
        torch.manual_seed(3)
        r = Reader(json.loads(Path("configs/check.json").read_text()), True)
        enc = r.encoder()
        item = natural()[0]
        loss = qa_loss(r, enc, item, 4)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(enc.down.weight.grad)
        self.assertTrue(all(x.grad is None for x in r.model.parameters()))
        row = next(qa_eval(r, enc, [item], 8, "DP-loss", Head(64)))
        self.assertEqual(row["status"], "ok")
        self.assertGreater(row["target"], 0)
        self.assertLessEqual(row["m"], row["n"])

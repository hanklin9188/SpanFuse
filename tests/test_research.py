import os
import sys
import unittest
from pathlib import Path

import torch as t

from spc.data import generate
from spc.routing import exact_plan, solve
from spc.systems import PrefillInput
from spc.train import objective


class ResearchChecks(unittest.TestCase):
    def test_tensor_dp(self):
        for lens in ([128] * 4, [128, 3, 8, 1], [8, 8, 8]):
            for c in [t.zeros(len(lens), 7), t.randint(0, 10, (len(lens), 7)).float()]:
                table = solve(c.tolist(), lens)
                for k, (optimum, expected) in list(table.items())[::5]:
                    got = exact_plan(c, lens, k)
                    self.assertAlmostEqual(
                        sum(float(c[i][v.bit_length() - 1]) for i, v in enumerate(got))
                        / len(lens),
                        optimum,
                    )
                    if not c.any():
                        self.assertEqual(got, expected)
        with self.assertRaises(ValueError):
            exact_plan(t.ones(3, 7), [128] * 3, 5)

    def test_long_positions(self):
        tok = lambda x: list(map(ord, x))
        ps = [next(generate(tok, "long-test", i, 64, 128)) for i in range(30)]
        for j in range(5):
            self.assertTrue({0, 63}.issubset({p.evidence for p in ps[j::5]}))
        self.assertEqual(len({x.gid for x in ps}), 30)

    def test_mismatch(self):
        a = t.tensor([[5.0, 0.0], [0.0, 5.0]])
        y = t.tensor([0, 1])
        self.assertGreater(
            objective(a, a, y, "wrong", 1, a.flip(0)), objective(a, a, y, "pair", 1)
        )

    @t.no_grad()
    def test_graph_warmup(self):
        root = Path.cwd().parent
        kv = root / "URTC"
        if not (root / "KVQuota/joint/backend.py").exists() or not kv.is_dir():
            self.skipTest("sibling checkout missing")
        os.environ.setdefault("OUT", str(kv / "artifacts/phase2-full"))
        sys.path[:0] = list(
            map(
                str,
                [
                    root / "KVQuota/v2",
                    root / "KVQuota",
                    kv / "experiments/transformer_pareto",
                    kv / "experiments/recoverable_kv",
                    kv,
                ],
            )
        )
        from joint.backend import Llama, Options, prepare
        from transformers import LlamaConfig, LlamaForCausalLM

        m = LlamaForCausalLM(
            LlamaConfig(
                vocab_size=512,
                hidden_size=48,
                num_attention_heads=6,
                intermediate_size=96,
                num_key_value_heads=2,
                num_hidden_layers=28,
                head_dim=8,
                tie_word_embeddings=True,
            )
        ).eval()
        prepare(m, {})
        embed = PrefillInput(m.model.embed_tokens)
        m.model.embed_tokens = embed
        for opt in [Options(16, "biased"), Options(8, "dual", w=3, p=2)]:
            e = Llama(m, opt, chunk=16, reserve=8, mode="A")
            for j in (0, 17):
                ids = t.arange(j, j + 16).view(1, 16)
                ref = e.batch_begin(ids)
                embed.x = embed.normal(ids)
                first = e.batch_begin(t.zeros_like(ids))
                t.testing.assert_close(first, ref)
                self.assertIsNone(embed.x)
                for _ in range(3):
                    first = e.advance(first.argmax(-1, keepdim=True))
                    self.assertEqual(first.shape, (1, 512))

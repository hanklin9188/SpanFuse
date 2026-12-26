import math

import torch as t
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    LlamaConfig,
    LlamaForCausalLM,
)


class Block(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.attn = nn.MultiheadAttention(h, 4, batch_first=True)
        self.a = nn.RMSNorm(h)
        self.ff = nn.Sequential(
            nn.RMSNorm(h), nn.Linear(h, h * 3), nn.GELU(), nn.Linear(h * 3, h)
        )

    def forward(self, x, mask):
        y = self.a(x)
        x = x + self.attn(y, y, y, key_padding_mask=mask, need_weights=False)[0]
        return x + self.ff(x)


class Encoder(nn.Module):
    def __init__(self, d, h, L, rms):
        super().__init__()
        self.L = L
        self.down = nn.Linear(d, h)
        self.pos = nn.Embedding(L, h)
        self.seg = nn.Embedding(256, h)
        self.blocks = nn.ModuleList(Block(h) for _ in range(2))
        self.query = nn.Parameter(t.randn(64, h) * 0.1)
        self.cross = nn.MultiheadAttention(h, 4, batch_first=True)
        self.out = nn.Linear(h, d, bias=False)
        self.gain = nn.Parameter(t.tensor(float(rms)))

    def forward(self, x, pool=False):
        n = len(x)
        L = self.L
        b = math.ceil(n / L)
        if not 1 <= b <= 256:
            raise ValueError("empty or too long")
        ix = t.arange(b * L, device=x.device).view(b, L)
        mask = ix >= n
        raw = F.pad(x.float(), (0, 0, 0, b * L - n)).view(b, L, -1)
        y = self.down(raw) + 0.05 * (self.pos(ix % L) + self.seg(ix // L))
        for layer in self.blocks:
            y = layer(y, mask)
        feat = t.cat(
            [
                (y.masked_fill(mask[..., None], 0)).sum(1)
                / (~mask).sum(1, keepdim=True),
                y.masked_fill(mask[..., None], -t.inf).amax(1),
            ],
            -1,
        )
        z = self.cross(
            self.query.expand(b, -1, -1),
            y,
            y,
            key_padding_mask=mask,
            need_weights=False,
        )[0]
        if pool:
            z = self.down(
                F.adaptive_avg_pool1d(raw.transpose(1, 2), 64).transpose(1, 2)
            )
        return (
            F.normalize(self.out(z).float(), dim=-1) * math.sqrt(x.size(1)) * self.gain
        ).to(x.dtype), feat.float()


def gather(bank, plan):
    if len(bank) != len(plan) or not all(1 <= m <= 64 for m in plan):
        raise ValueError("invalid quota")
    return t.cat([z[:m] for z, m in zip(bank, plan)])


class Reader:
    def __init__(self, c, tiny=False):
        self.c = c
        self.tiny = tiny
        self.device = "cpu" if tiny else "cuda"
        self.tokenizer = AutoTokenizer.from_pretrained(
            c["model"], local_files_only=True
        )
        if tiny:
            self.model = LlamaForCausalLM(
                LlamaConfig(
                    vocab_size=512,
                    hidden_size=32,
                    intermediate_size=64,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    num_hidden_layers=1,
                    head_dim=8,
                    tie_word_embeddings=True,
                )
            )
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                c["model"],
                local_files_only=True,
                dtype=t.bfloat16,
                attn_implementation="sdpa",
            ).cuda()
        self.model.eval().requires_grad_(False)

        # Keep the frozen reader in eval mode; checkpoint each decoder block.
        def wrap(fn):
            def forward(*args, **kwargs):
                if t.is_grad_enabled() and args and args[0].requires_grad:
                    return checkpoint(fn, *args, use_reentrant=False, **kwargs)
                return fn(*args, **kwargs)

            return forward

        for layer in self.model.model.layers:
            layer.forward = wrap(layer.forward)
        self.embed = self.model.get_input_embeddings()
        self.sys = self.tok("Read these records. Answer the question.\n")
        self.labels = [self.tok(" " + a) for a in "ABCD"]
        self.rms = self.embed.weight[:4096].float().square().mean().sqrt().item()

    def tok(self, x):
        ids = self.tokenizer.encode(x, add_special_tokens=False, verbose=False)
        return [i % 512 for i in ids] if self.tiny else ids

    def emb(self, x):
        return self.embed(t.tensor(x, device=self.device, dtype=t.long))

    def encoder(self):
        return Encoder(
            self.embed.weight.size(1), self.c["width"], self.c["span"], self.rms
        ).to(self.device)

    def read(self, z, prefix, rows=1, hidden=False):
        x = t.cat((self.emb(self.sys), z, self.emb(prefix)))[None]

        def run(x):
            return self.model.model(inputs_embeds=x, use_cache=False).last_hidden_state[
                0, -rows:
            ]

        h = run(x)
        return h.float() if hidden else self.model.lm_head(h).float()

    def score(self, z, prompt):
        if all(len(a) == 1 for a in self.labels):
            return self.read(z, prompt)[0, [a[0] for a in self.labels]]
        return t.stack([self.logprob(z, prompt, a).sum() for a in self.labels])

    def logprob(self, z, prompt, a):
        return self.read(z, prompt + a[:-1], len(a)).log_softmax(-1)[range(len(a)), a]

    def encode(self, enc, doc, pool=False):
        with t.autocast("cuda", dtype=t.bfloat16, enabled=not self.tiny):
            return enc(self.emb(doc), pool)

    @t.no_grad()
    def generate(self, z, q, steps=32, stop=True):
        x = t.cat((self.emb(self.sys), z, self.emb(q)))[None]
        cache = None
        ids = []
        for _ in range(steps):
            r = self.model(
                inputs_embeds=x, past_key_values=cache, use_cache=True, logits_to_keep=1
            )
            i = int(r.logits[0, -1].argmax())
            if stop and i == self.tokenizer.eos_token_id:
                break
            ids.append(i)
            cache = r.past_key_values
            x = self.emb([i])[None]
        return self.tokenizer.decode(ids, skip_special_tokens=True)

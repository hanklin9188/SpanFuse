"""Offline forward, backward and inference check on random tiny weights."""

import json
import tempfile
from pathlib import Path

import torch
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

from baselines.manta_qa import evaluate
from baselines.manta_worker import low_memory, trainer


def main():
    with tempfile.TemporaryDirectory() as d:
        tok = AutoTokenizer.from_pretrained(
            json.load(open("configs/all.json"))["model"], local_files_only=True
        )
        tok.save_pretrained(d)
        LlamaForCausalLM(
            LlamaConfig(
                hidden_size=16,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=1,
                vocab_size=len(tok),
                intermediate_size=32,
            )
        ).save_pretrained(d)
        for stage in [1, 2]:
            cfg = json.loads(
                Path(
                    f"data/vendor/manta/configs/manta_1b_stage{stage}.json"
                ).read_text()
            )
            task = cfg["pretrain_task_config" if stage == 1 else "sft_task_config"]
            trainer._merge_matryoshka_config(task, cfg["matryoshka_training_config"])
            m = low_memory(d, task, "cpu")
            inputs = dict(
                input_ids=torch.arange(64)[None],
                lm_targets=torch.arange(4)[None],
                instruction_target=torch.arange(4)[None, 1:],
            )
            o = m(inputs)
            o["loss"].backward()
            assert m.role_tokens.grad is not None and torch.isfinite(o["loss"])
        assert (
            len(
                evaluate(
                    m.eval(),
                    dict(
                        context="one two three " * 35,
                        question="How many?",
                        dataset="toy",
                        source_id="1",
                    ),
                )
            )
            == 3
        )
        print("MANTA bridge OK")


if __name__ == "__main__":
    main()

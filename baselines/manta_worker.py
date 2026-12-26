"""Single-GPU memory adaptations for the pinned upstream MANTA training entry."""

import sys
from pathlib import Path

import pyarrow.parquet as pq
import torch
from torch.utils.checkpoint import checkpoint

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data/vendor/manta"))
from model import get_model
from train import instruction_prepare_data, pre_prepare_data
from train import matryoshka_trainer as trainer


def local(repo, split, streaming=True):
    name = {"emozilla/pg19": "pg19", "mrqa": "mrqa"}[repo]
    paths = sorted((ROOT / "data/native" / name).glob(f"{split}-*.parquet"))
    assert len(paths) == (23 if name == "pg19" else 9 if split == "train" else 1), (
        name,
        split,
        len(paths),
    )
    columns = (
        ["text"] if name == "pg19" else ["context", "question", "answers", "subset"]
    )
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=32, columns=columns):
            yield from batch.to_pylist()


def low_memory(model_id, task, rank):
    m = get_model(model_id, task, rank)
    # The decoder and compressor have identical frozen tensors. Only encoder adapters train.
    frozen = dict(m.model.named_parameters())
    for name, p in m.decoder.named_parameters():
        src = frozen[name]
        if src.requires_grad or p.requires_grad or p.shape != src.shape:
            raise ValueError(name)
        p.data = src.data
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    def recompute(fn):
        def call(*args, **kwargs):
            if not torch.is_grad_enabled():
                return fn(*args, **kwargs)
            return checkpoint(fn, *args, **kwargs, use_reentrant=False)

        return call

    m.model.model.forward = recompute(m.model.model.forward)
    m._decoder_lm_loss_for_pkv = recompute(m._decoder_lm_loss_for_pkv)
    return m


if __name__ == "__main__":
    pre_prepare_data.load_dataset = instruction_prepare_data.load_dataset = local
    trainer.get_model = low_memory
    args = trainer.parse_args()
    assert torch.cuda.device_count() == 1
    trainer.train(0, args, 1)

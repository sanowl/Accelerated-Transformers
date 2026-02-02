"""
Data loading for TinyStories and OpenWebText.

Follows the paper (Appendix A.2):
  - GPT-2 byte-level BPE tokenizer (tiktoken, V=50257, padded to 50304)
  - Context length T=1024 with next-token prediction
  - EOT token appended between documents/stories
  - Epoch-based training over non-overlapping T-token blocks
  - Block boundaries shift by a seeded offset between epochs
  - Block order reshuffled between epochs (deterministic given seed)
"""

from pathlib import Path

import numpy as np
import tiktoken
import torch
from torch.utils.data import Dataset, DataLoader


def get_tokenizer():
    return tiktoken.get_encoding("gpt2")


def tokenize_and_save(dataset_name: str, data_dir: str, split: str = "train"):
    """Tokenize a dataset and save as a memory-mapped numpy array.

    Supports 'tinystories' and 'openwebtext'.
    """
    from datasets import load_dataset

    enc = get_tokenizer()
    eot = enc.eot_token
    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)
    out_path = data_path / f"{dataset_name}_{split}.bin"

    if out_path.exists():
        print(f"Tokenized data already exists at {out_path}")
        return out_path

    if dataset_name == "tinystories":
        ds = load_dataset("roneneldan/TinyStories", split=split)
        text_key = "text"
    elif dataset_name == "openwebtext":
        ds = load_dataset("Skylion007/openwebtext", split="train", trust_remote_code=True)
        text_key = "text"
        # deterministic 95/5 split for openwebtext
        ds = ds.train_test_split(test_size=0.05, seed=42)
        ds = ds["train"] if split == "train" else ds["test"]
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    # Tokenize in batches and write to file
    all_tokens = []
    for i, example in enumerate(ds):
        tokens = enc.encode_ordinary(example[text_key])
        tokens.append(eot)
        all_tokens.extend(tokens)
        if (i + 1) % 10000 == 0:
            print(f"  Tokenized {i+1} documents...")

    arr = np.array(all_tokens, dtype=np.uint16)
    print(f"Total tokens: {len(arr):,}")
    arr.tofile(out_path)
    print(f"Saved to {out_path}")
    return out_path


class TokenBlockDataset(Dataset):
    """Dataset of non-overlapping T-token blocks from a tokenized file.

    Supports epoch-based boundary shifting and reshuffling per the paper.
    """

    def __init__(
        self,
        data_path: str,
        block_size: int = 1024,
        seed: int = 42,
        epoch: int = 0,
    ):
        self.block_size = block_size
        self.seed = seed
        self.epoch = epoch

        # Memory-mapped for efficiency
        self.data = np.memmap(data_path, dtype=np.uint16, mode="r")
        self.n_tokens = len(self.data)

        # Shift block boundaries by epoch-dependent offset
        rng = np.random.RandomState(seed + epoch)
        self.offset = rng.randint(0, block_size) if epoch > 0 else 0

        effective_len = self.n_tokens - self.offset
        # +1 because we need block_size tokens for input + 1 for target
        self.n_blocks = effective_len // (block_size + 1)

        # Shuffle block indices deterministically
        self.indices = np.arange(self.n_blocks)
        rng.shuffle(self.indices)

    def __len__(self):
        return self.n_blocks

    def __getitem__(self, idx):
        block_idx = self.indices[idx]
        start = self.offset + block_idx * (self.block_size + 1)
        chunk = self.data[start : start + self.block_size + 1].astype(np.int64)
        x = torch.from_numpy(chunk[:-1])
        y = torch.from_numpy(chunk[1:])
        return x, y

    def set_epoch(self, epoch: int):
        """Update epoch for boundary shifting and reshuffling."""
        self.epoch = epoch
        rng = np.random.RandomState(self.seed + epoch)
        self.offset = rng.randint(0, self.block_size) if epoch > 0 else 0
        effective_len = self.n_tokens - self.offset
        self.n_blocks = effective_len // (self.block_size + 1)
        self.indices = np.arange(self.n_blocks)
        rng.shuffle(self.indices)


def create_dataloader(
    data_path: str,
    block_size: int = 1024,
    batch_size: int = 30,
    seed: int = 42,
    epoch: int = 0,
    num_workers: int = 4,
) -> DataLoader:
    dataset = TokenBlockDataset(data_path, block_size, seed, epoch)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,  # already shuffled internally
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )

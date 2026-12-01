"""Dataset de ventanas consecutivas para modelado causal."""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import Dataset
from tokenizers import Tokenizer


class CausalTextDataset(Dataset):
    def __init__(self, text_path: Path, tokenizer_path: Path, block_size: int) -> None:
        self.block_size = block_size
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        text = text_path.read_text(encoding="utf-8")
        encoded = tokenizer.encode(text).ids
        if len(encoded) <= block_size:
            raise ValueError(f"Se necesitan más de {block_size} tokens en {text_path}.")
        self.tokens = torch.tensor(encoded, dtype=torch.long)
        self.vocab_size = tokenizer.get_vocab_size()

    def __len__(self) -> int:
        return len(self.tokens) - self.block_size

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        window = self.tokens[index : index + self.block_size + 1]
        return window[:-1], window[1:]

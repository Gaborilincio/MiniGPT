"""Dataset de ventanas sobre un binario uint32 mapeado en disco."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class MemmapTokenDataset(Dataset):
    def __init__(self, path: Path, block_size: int) -> None:
        self.block_size = block_size
        self.tokens = np.memmap(path, dtype=np.uint32, mode="r")
        if len(self.tokens) <= block_size:
            raise ValueError(f"{path} no contiene más de {block_size} tokens")

    def __len__(self) -> int:
        return len(self.tokens) - self.block_size

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        values = np.asarray(self.tokens[index : index + self.block_size + 1], dtype=np.int64).copy()
        return torch.from_numpy(values[:-1]), torch.from_numpy(values[1:])

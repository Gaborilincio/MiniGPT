"""Dataset SFT con pérdida únicamente sobre tokens de assistant."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from tokenizers import Tokenizer
from torch.utils.data import Dataset


class SFTDataset(Dataset):
    def __init__(self, path: Path, tokenizer_path: Path, block_size: int) -> None:
        self.examples = []
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        pad_id = tokenizer.token_to_id("<|unk|>")
        eot_id = tokenizer.token_to_id("<|eot|>")
        user_id = tokenizer.token_to_id("<|user|>")
        if pad_id is None or eot_id is None or user_id is None:
            raise ValueError("El tokenizer v2 debe incluir <|unk|>, <|eot|> y <|user|>")
        with path.open(encoding="utf-8") as file:
            for line in file:
                record = json.loads(line)
                input_ids, labels = [], []
                for message in record["messages"]:
                    role = message["role"]
                    prefix = tokenizer.encode(f"<|{role}|>\n", add_special_tokens=False).ids
                    content = tokenizer.encode(str(message["content"]).strip(), add_special_tokens=False).ids
                    suffix = tokenizer.encode("\n", add_special_tokens=False).ids
                    input_ids.extend(prefix)
                    labels.extend([-100] * len(prefix))
                    content_start = len(input_ids)
                    input_ids.extend(content)
                    labels.extend([-100] * len(content))
                    if role == "assistant" and content:
                        # Causal LM: el token anterior predice el primer token
                        # de la respuesta; el último predice <|eot|>.
                        labels[content_start - 1] = content[0]
                        for offset in range(1, len(content)):
                            labels[content_start - 1 + offset] = content[offset]
                        labels[content_start + len(content) - 1] = eot_id
                        input_ids.append(eot_id)
                        labels.append(-100)
                    input_ids.extend(suffix)
                    labels.extend([-100] * len(suffix))
                input_ids = input_ids[-block_size:]
                labels = labels[-block_size:]
                # Sin marca de usuario el recorte dejó solo texto de respuesta:
                # el modelo aprendería a responder sin pregunta.
                if user_id not in input_ids:
                    continue
                if not any(label != -100 for label in labels):
                    continue
                padding = block_size - len(input_ids)
                self.examples.append((input_ids + [pad_id] * padding, labels + [-100] * padding))

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        inputs, labels = self.examples[index]
        return torch.tensor(inputs, dtype=torch.long), torch.tensor(labels, dtype=torch.long)

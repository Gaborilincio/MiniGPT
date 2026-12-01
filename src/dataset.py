import json
from pathlib import Path

import torch
from tokenizers import Tokenizer
from torch.utils.data import Dataset


class CuentosDataset(Dataset):
    def __init__(self, archivo_jsonl: str, contexto: int = 256):
        self.contexto = contexto
        tokenizer = Tokenizer.from_file("tokenizer/tokenizer.json")
        fin_cuento = tokenizer.token_to_id("<|endoftext|>")

        if fin_cuento is None:
            raise ValueError("Falta <|endoftext|> en el tokenizador")

        ids = []
        with Path(archivo_jsonl).open(encoding="utf-8") as archivo:
            for linea in archivo:
                cuento = json.loads(linea)["text"]
                ids.extend(tokenizer.encode(cuento).ids)
                ids.append(fin_cuento)

        self.tokens = torch.tensor(ids, dtype=torch.long)

    def __len__(self):
        return max(0, (len(self.tokens) - 1) // self.contexto)

    def __getitem__(self, indice):
        inicio = indice * self.contexto
        fragmento = self.tokens[inicio : inicio + self.contexto + 1]

        x = fragmento[:-1]  # Tokens que recibe el modelo
        y = fragmento[1:]  # Token siguiente que debe predecir
        return x, y

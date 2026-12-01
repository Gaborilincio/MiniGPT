"""Entrena el tokenizer v2 únicamente con el split de entrenamiento."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


def texts(path: Path):
    with path.open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            if row.get("text"):
                yield row["text"] + "<|endoftext|>"


def train(input_path: Path, output_path: Path, vocab_size: int = 16_384) -> int:
    tokenizer = Tokenizer(models.BPE(unk_token="<|unk|>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=["<|unk|>", "<|endoftext|>", "<|system|>", "<|user|>", "<|assistant|>", "<|eot|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tokenizer.train_from_iterator(texts(input_path), trainer=trainer)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(output_path))
    return tokenizer.get_vocab_size()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/pretraining/fineweb2_train.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("tokenizer/tokenizer_v2.json"))
    parser.add_argument("--vocab-size", type=int, default=16_384)
    args = parser.parse_args()
    print(f"Vocabulario: {train(args.input, args.output, args.vocab_size)}")


if __name__ == "__main__":
    main()

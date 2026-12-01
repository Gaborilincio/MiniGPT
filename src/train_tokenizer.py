"""Entrena un tokenizador BPE sobre los cuentos procesados."""

from __future__ import annotations

import argparse
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers


def train_tokenizer(data_dir: Path, output: Path, vocab_size: int = 4096) -> None:
    files = [str(path) for path in (data_dir / "train.txt", data_dir / "val.txt") if path.exists()]
    if not files:
        raise FileNotFoundError(f"No hay train.txt/val.txt en {data_dir}.")

    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
    tokenizer.normalizer = normalizers.Sequence([normalizers.NFKC(), normalizers.Strip()])
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=["[PAD]", "[UNK]", "[BOS]", "[EOS]"],
    )
    tokenizer.train(files, trainer)
    output.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(output))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--vocab-size", type=int, default=4096)
    args = parser.parse_args()
    train_tokenizer(args.data_dir, args.output, args.vocab_size)
    print(f"Tokenizador guardado en {args.output}.")


if __name__ == "__main__":
    main()

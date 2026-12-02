"""Convierte JSONL a binarios uint32 por escritura incremental."""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

from tokenizers import Tokenizer


def tokenize(input_path: Path, output_path: Path, tokenizer_path: Path) -> int:
    if output_path.exists():
        raise FileExistsError(f"La salida ya existe: {output_path}")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    end_id = tokenizer.token_to_id("<|endoftext|>")
    if end_id is None:
        raise ValueError("El tokenizer no define <|endoftext|>")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with input_path.open(encoding="utf-8") as source, output_path.open("wb") as target:
        for line in source:
            text = json.loads(line)["text"]
            ids = tokenizer.encode(text).ids + [end_id]
            target.write(struct.pack(f"<{len(ids)}I", *ids))
            count += len(ids)
    output_path.with_suffix(".meta.json").write_text(json.dumps({"dtype": "uint32", "tokens": count}) + "\n", encoding="utf-8")
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, default=Path("tokenizer/tokenizer_v2.json"))
    args = parser.parse_args()
    print(f"Tokens escritos: {tokenize(args.input, args.output, args.tokenizer)}")


if __name__ == "__main__":
    main()

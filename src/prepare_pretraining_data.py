"""Explora y guarda una muestra reproducible de FineWeb2 en español.

No descarga el dataset al importar. Usa streaming y escribe JSONL por registro.
La separación se decide por hash del texto normalizado para evitar filtraciones
entre train y validación, incluso si el orden remoto cambia.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from datasets import load_dataset

DATASET_ID = "HuggingFaceFW/fineweb-2"
CONFIG = "spa_Latn"
SPLIT = "train"


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def stable_bucket(text: str) -> int:
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16) % 1000


def collect(limit: int, output_dir: Path, val_per_mille: int = 20) -> dict:
    if limit < 2 or not 0 < val_per_mille < 500:
        raise ValueError("limit debe ser >= 2 y val_per_mille debe estar entre 1 y 499")

    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"La salida ya contiene archivos: {output_dir}")
    dataset = load_dataset(DATASET_ID, CONFIG, split=SPLIT, streaming=True)
    dataset = dataset.shuffle(seed=42, buffer_size=min(10_000, limit * 4))
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {"train": output_dir / "fineweb2_train.jsonl", "val": output_dir / "fineweb2_val.jsonl"}
    counts = Counter()
    duplicates_removed = 0
    seen = set()
    lengths = Counter()

    with paths["train"].open("w", encoding="utf-8") as train_file, paths["val"].open("w", encoding="utf-8") as val_file:
        for row in dataset:
            text = normalize_text(str(row.get("text", "")))
            if len(text) < 80:
                continue
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if digest in seen:
                duplicates_removed += 1
                continue
            seen.add(digest)
            split = "val" if stable_bucket(text) < val_per_mille else "train"
            record = {"text": text, "id": row.get("id"), "url": row.get("url"), "date": row.get("date"), "sha256": digest}
            target = val_file if split == "val" else train_file
            target.write(json.dumps(record, ensure_ascii=False) + "\n")
            counts[split] += 1
            lengths[split] += len(text)
            if sum(counts.values()) >= limit:
                break

    stats = {
        "dataset": DATASET_ID,
        "config": CONFIG,
        "source_split": SPLIT,
        "requested_limit": limit,
        "counts": dict(counts),
        "characters": dict(lengths),
        "duplicates_removed": duplicates_removed,
        "val_per_mille": val_per_mille,
    }
    (output_dir / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return stats


def preview(limit: int) -> None:
    dataset = load_dataset(DATASET_ID, CONFIG, split=SPLIT, streaming=True)
    for index, row in enumerate(dataset.take(limit)):
        print(json.dumps({"index": index, "text": normalize_text(str(row.get("text", "")))[:1000], "url": row.get("url")}, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    sample = subparsers.add_parser("sample", help="muestra ejemplos sin guardarlos")
    sample.add_argument("--limit", type=int, default=5)
    write = subparsers.add_parser("write", help="guarda una muestra separada")
    write.add_argument("--limit", type=int, default=10_000)
    write.add_argument("--output-dir", type=Path, default=Path("data/pretraining"))
    write.add_argument("--val-per-mille", type=int, default=20)
    args = parser.parse_args()
    if args.command == "sample":
        preview(args.limit)
    else:
        print(json.dumps(collect(args.limit, args.output_dir, args.val_per_mille), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

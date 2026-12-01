"""Limpia cuentos y crea divisiones train/val."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


SPANISH_MARKERS = re.compile(
    r"\b(el|la|los|las|un|una|que|con|por|para|era|había|dijo|niño|niña)\b|[áéíóúñ¿¡]",
    re.IGNORECASE,
)


def _texts_from_file(path: Path) -> list[str]:
    if path.suffix.lower() in {".txt", ".text"}:
        return [part for part in re.split(r"\n\s*\n", path.read_text(encoding="utf-8")) if part.strip()]

    value = json.loads(path.read_text(encoding="utf-8"))
    records = value if isinstance(value, list) else [value]
    texts = []
    for record in records:
        if isinstance(record, str):
            texts.append(record)
        elif isinstance(record, dict) and isinstance(record.get("text"), str):
            texts.append(record["text"])
    return texts


def clean_story(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def prepare_data(input_dir: Path, output_dir: Path, validation_ratio: float = 0.1) -> tuple[int, int]:
    stories = []
    for path in sorted(input_dir.iterdir()):
        if path.suffix.lower() not in {".txt", ".text", ".json", ".jsonl"}:
            continue
        if path.suffix.lower() == ".jsonl":
            texts = []
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    record = json.loads(line)
                    texts.append(record.get("text", "") if isinstance(record, dict) else str(record))
        else:
            texts = _texts_from_file(path)
        stories.extend(clean_story(text) for text in texts)

    stories = list(dict.fromkeys(text for text in stories if len(text) >= 20 and SPANISH_MARKERS.search(text)))
    if not stories:
        raise ValueError("No se encontraron cuentos en español con al menos 20 caracteres.")

    split_at = max(1, len(stories) - max(1, round(len(stories) * validation_ratio)))
    train, val = stories[:split_at], stories[split_at:]
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "train.txt").write_text("\n\n".join(train) + "\n", encoding="utf-8")
    (output_dir / "val.txt").write_text("\n\n".join(val) + "\n", encoding="utf-8")
    return len(train), len(val)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--validation-ratio", type=float, default=0.1)
    args = parser.parse_args()
    train_count, val_count = prepare_data(args.input_dir, args.output_dir, args.validation_ratio)
    print(f"Guardados {train_count} cuentos de train y {val_count} de val.")


if __name__ == "__main__":
    main()

"""Descarga, valida y separa SFT-General-Spanish-50K sin cargarlo completo."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from datasets import load_dataset

DATASET_ID = "OysterCoreAI/SFT-General-Spanish-50K"


def validate_messages(messages) -> bool:
    if not isinstance(messages, list) or len(messages) < 2:
        return False
    roles = [message.get("role") for message in messages if isinstance(message, dict)]
    return len(roles) == len(messages) and roles[0] == "system" and "user" in roles and "assistant" in roles


def prepare(output_dir: Path, limit_per_split: int | None = None, preview: int = 0) -> dict:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"La salida ya contiene archivos: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    seen = set()
    stats = {"dataset": DATASET_ID, "splits": {}, "duplicates_removed": 0, "invalid_removed": 0}
    for split in ("train", "validation", "test"):
        dataset = load_dataset(DATASET_ID, split=split, streaming=True)
        output = output_dir / f"{split}.jsonl"
        kept = 0
        with output.open("w", encoding="utf-8") as file:
            for row in dataset:
                messages = row.get("messages")
                if not validate_messages(messages):
                    stats["invalid_removed"] += 1
                    continue
                normalized = json.dumps(messages, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
                if digest in seen:
                    stats["duplicates_removed"] += 1
                    continue
                seen.add(digest)
                record = {"id": row.get("id"), "messages": messages, "metadata": row.get("metadata", {})}
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
                kept += 1
                if preview and kept <= preview:
                    print(json.dumps(record, ensure_ascii=False))
                if limit_per_split and kept >= limit_per_split:
                    break
        stats["splits"][split] = {"kept": kept}
    (output_dir / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/sft"))
    parser.add_argument("--limit-per-split", type=int)
    parser.add_argument("--preview", type=int, default=0)
    args = parser.parse_args()
    print(json.dumps(prepare(args.output_dir, args.limit_per_split, args.preview), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

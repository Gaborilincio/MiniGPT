"""Prepara una copia SFT con menos respuestas templadas y sin fugas entre splits."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path


def normalize(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"\d+(?:[.,]\d+)?", "<num>", text)
    return re.sub(r"\s+", " ", text)


def signature(record: dict) -> str:
    assistant = "\n".join(str(m["content"]) for m in record["messages"] if m.get("role") == "assistant")
    normalized = normalize(assistant)
    # Conserva contenido específico, pero agrupa plantillas con cambios menores.
    key = normalized[:240] + "|" + normalized[-240:]
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def conversation_hash(record: dict) -> str:
    value = json.dumps(record["messages"], ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def quality_reason(record: dict) -> str | None:
    messages = record.get("messages", [])
    assistants = [str(m.get("content", "")).strip() for m in messages if m.get("role") == "assistant"]
    if not assistants or any(len(answer) < 40 for answer in assistants):
        return "short_assistant_answer"
    for answer in assistants:
        normalized = normalize(answer)
        if len(normalized.split()) >= 40 and len(set(normalized.split())) / len(normalized.split()) < 0.28:
            return "repetitive_assistant_answer"
    return None


def prepare(input_dir: Path, output_dir: Path, max_per_template: int = 4) -> dict:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"La salida ya contiene archivos: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    seen_conversations: set[str] = set()
    template_counts: Counter = Counter()
    counters = Counter()
    # Se priorizan validation y test; train no puede duplicar sus respuestas.
    for split in ("validation", "test", "train"):
        source = input_dir / f"{split}.jsonl"
        target = output_dir / f"{split}.jsonl"
        with source.open(encoding="utf-8") as source_file, target.open("w", encoding="utf-8") as target_file:
            for line in source_file:
                record = json.loads(line)
                reason = quality_reason(record)
                if reason:
                    counters[f"rejected_{reason}"] += 1
                    continue
                conv_hash = conversation_hash(record)
                if conv_hash in seen_conversations:
                    counters["rejected_duplicate_conversation"] += 1
                    continue
                template_hash = signature(record)
                if template_counts[template_hash] >= max_per_template:
                    counters["rejected_duplicate_response_template"] += 1
                    continue
                seen_conversations.add(conv_hash)
                template_counts[template_hash] += 1
                target_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                counters[f"accepted_{split}"] += 1
    stats = {
        "source": str(input_dir),
        "output": str(output_dir),
        "counts": dict(counters),
        "train": sum(1 for _ in (output_dir / "train.jsonl").open(encoding="utf-8")),
        "validation": sum(1 for _ in (output_dir / "validation.jsonl").open(encoding="utf-8")),
        "test": sum(1 for _ in (output_dir / "test.jsonl").open(encoding="utf-8")),
        "deduplication": "conversation SHA-256 plus normalized assistant prefix/suffix signature",
        "max_per_template": max_per_template,
    }
    (output_dir / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("data/sft_real"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/sft_real_diverse"))
    parser.add_argument("--max-per-template", type=int, default=4)
    args = parser.parse_args()
    print(json.dumps(prepare(args.input_dir, args.output_dir, args.max_per_template), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

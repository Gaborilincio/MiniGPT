"""Prepara una copia SFT con menos respuestas templadas y sin fugas entre splits."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import random
from collections import Counter, defaultdict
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
    if max_per_template < 1:
        raise ValueError("max_per_template debe ser positivo")
    seen_conversations: set[str] = set()
    groups = defaultdict(list)
    counters = Counter()
    for split in ("train", "validation", "test"):
        source = input_dir / f"{split}.jsonl"
        with source.open(encoding="utf-8") as source_file:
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
                seen_conversations.add(conv_hash)
                groups[signature(record)].append(record)
    rng = random.Random(42)
    families = defaultdict(list)
    for key, records in sorted(groups.items()):
        family = records[0].get("metadata", {}).get("task_family", "unknown")
        families[family].append(key)
    outputs = {split: [] for split in ("train", "validation", "test")}
    for family, keys in sorted(families.items()):
        rng.shuffle(keys)
        heldout = max(1, round(len(keys) * 0.1)) if len(keys) >= 3 else 0
        for index, key in enumerate(keys):
            split = "validation" if index < heldout else "test" if index < 2 * heldout else "train"
            records = groups[key]
            rng.shuffle(records)
            selected = records[:max_per_template]
            counters["rejected_duplicate_response_template"] += len(records) - len(selected)
            for record in selected:
                record["metadata"] = {**record.get("metadata", {}), "split": split}
            outputs[split].extend(selected)
    coverage = {
        family: {split: sum(r["metadata"]["task_family"] == family for r in rows) for split, rows in outputs.items()}
        for family in families
    }
    for split, records in outputs.items():
        rng.shuffle(records)
        counters[f"accepted_{split}"] = len(records)
        with (output_dir / f"{split}.jsonl").open("w", encoding="utf-8") as target:
            for record in records:
                target.write(json.dumps(record, ensure_ascii=False) + "\n")
    stats = {
        "source": str(input_dir),
        "output": str(output_dir),
        "counts": dict(counters),
        "train": sum(1 for _ in (output_dir / "train.jsonl").open(encoding="utf-8")),
        "validation": sum(1 for _ in (output_dir / "validation.jsonl").open(encoding="utf-8")),
        "test": sum(1 for _ in (output_dir / "test.jsonl").open(encoding="utf-8")),
        "deduplication": "conversation SHA-256 plus normalized assistant prefix/suffix signature",
        "max_per_template": max_per_template,
        "split_policy": "seed 42; 80/10/10 template groups stratified by task_family",
        "family_counts": coverage,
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

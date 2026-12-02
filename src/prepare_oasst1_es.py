"""Convierte OpenAssistant/oasst1 en conversaciones SFT en español."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from datasets import load_dataset

DATASET_ID = "OpenAssistant/oasst1"
FIELDS = ("message_id", "parent_id", "text", "role", "lang", "rank", "deleted", "review_result", "synthetic", "message_tree_id")


def helpfulness(row: dict) -> float | None:
    labels = row.get("labels") or {}
    names = labels.get("name") or []
    if "helpfulness" not in names:
        return None
    return float(labels["value"][names.index("helpfulness")])


def build_path(message_id: str, by_id: dict, max_turns: int = 8) -> list[dict] | None:
    """Sube hasta la raíz y devuelve la conversación si el hilo es válido."""
    path = []
    current = message_id
    while current is not None:
        row = by_id.get(current)
        if row is None or row["deleted"] or row["lang"] != "es" or row["review_result"] is False:
            return None
        path.append(row)
        current = row["parent_id"]
        if len(path) > max_turns:
            return None
    path.reverse()
    if not path or path[0]["role"] != "prompter" or path[-1]["role"] != "assistant":
        return None
    for index, row in enumerate(path):
        if row["role"] != ("prompter" if index % 2 == 0 else "assistant"):
            return None
    return [{"role": "user" if row["role"] == "prompter" else "assistant", "content": row["text"].strip()} for row in path]


def stable_split(text: str) -> str:
    bucket = int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16) % 100
    return "train" if bucket < 90 else "validation" if bucket < 95 else "test"


def prepare(output_dir: Path, min_helpfulness: float = 0.5) -> dict:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"La salida ya contiene archivos: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    by_id = {}
    for row in load_dataset(DATASET_ID, split="train", streaming=True):
        by_id[row["message_id"]] = {key: row.get(key) for key in FIELDS}
    counters = Counter()
    seen: set[str] = set()
    splits = {"train": [], "validation": [], "test": []}
    for message_id, row in by_id.items():
        if row["role"] != "assistant" or row["lang"] != "es" or row["rank"] != 0:
            continue
        if row["deleted"] or row["review_result"] is False or row["synthetic"]:
            counters["rejected_message_flags"] += 1
            continue
        score = helpfulness(row)
        if score is not None and score < min_helpfulness:
            counters["rejected_low_helpfulness"] += 1
            continue
        messages = build_path(message_id, by_id)
        if messages is None:
            counters["rejected_invalid_thread"] += 1
            continue
        if any(len(message["content"]) < 2 for message in messages):
            counters["rejected_empty_turn"] += 1
            continue
        normalized = re.sub(r"\s+", " ", " ".join(message["content"] for message in messages)).lower()
        digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        if digest in seen:
            counters["rejected_duplicate_conversation"] += 1
            continue
        seen.add(digest)
        split = stable_split(digest)
        splits[split].append({
            "id": message_id,
            "messages": messages,
            "metadata": {"source": DATASET_ID, "license": "apache-2.0", "tree_id": row["message_tree_id"], "helpfulness": score},
        })
        counters[f"accepted_{split}"] += 1
    for split, records in splits.items():
        with (output_dir / f"{split}.jsonl").open("w", encoding="utf-8") as file:
            for record in records:
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
    turns = [len(record["messages"]) for record in splits["train"]]
    stats = {
        "dataset": DATASET_ID,
        "license": "apache-2.0",
        "counts": dict(counters),
        "train": len(splits["train"]),
        "validation": len(splits["validation"]),
        "test": len(splits["test"]),
        "avg_turns_train": round(sum(turns) / len(turns), 2) if turns else 0,
        "split_policy": "sha256(conversation) 90/5/5",
        "min_helpfulness": min_helpfulness,
    }
    (output_dir / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/sft_oasst1_es"))
    parser.add_argument("--min-helpfulness", type=float, default=0.5)
    args = parser.parse_args()
    print(json.dumps(prepare(args.output_dir, args.min_helpfulness), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

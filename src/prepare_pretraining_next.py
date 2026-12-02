"""Prepara un corpus español deduplicado para la siguiente corrida.

Lee FineWeb2 en streaming, cuenta tokens con el tokenizer existente y escribe
documentos inmediatamente. ``target_tokens`` significa tokens producidos por
documentos únicos, no IDs distintos del vocabulario.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

from datasets import load_dataset
from tokenizers import Tokenizer

DATASET_ID = "HuggingFaceFW/fineweb-2"
DATASET_CONFIG = "spa_Latn"
SOURCE_SPLIT = "train"
HTML_RE = re.compile(r"<\s*/?\s*(html|body|script|style|div|p|br|a)\b", re.I)
BOILERPLATE_RE = re.compile(r"cookie|privacidad|javascript|todos los derechos reservados|iniciar sesión|iniciar sesion", re.I)


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def rejection_reason(text: str) -> str | None:
    if len(text) < 120:
        return "too_short"
    if HTML_RE.search(text):
        return "html"
    if BOILERPLATE_RE.search(text):
        return "boilerplate"
    words = text.split()
    if len(words) < 30:
        return "too_few_words"
    short_lines = [line.strip() for line in text.splitlines() if line.strip()]
    list_lines = sum(bool(re.match(r"^(?:[-*•]|\d+[.)])\s+", line)) for line in short_lines)
    if short_lines and list_lines / len(short_lines) > 0.7:
        return "broken_list"
    if len(set(words)) / len(words) < 0.08:
        return "repeated_text"
    return None


def prepare(target_tokens: int, output_dir: Path, tokenizer_path: Path, val_per_mille: int = 20, preview: int = 10, seed: int = 42) -> dict:
    if target_tokens < 1_000_000:
        raise ValueError("Usa al menos 1.000.000 para una prueba; el objetivo recomendado es 100.000.000")
    if not 0 < val_per_mille < 500:
        raise ValueError("val_per_mille debe estar entre 1 y 499")

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"La salida ya contiene archivos: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    train_path, val_path = output_dir / "train.jsonl", output_dir / "val.jsonl"
    counters = Counter()
    seen: set[str] = set()
    train_tokens = val_tokens = 0
    rng = random.Random(seed)
    reservoir: list[dict] = []
    dataset = load_dataset(DATASET_ID, DATASET_CONFIG, split=SOURCE_SPLIT, streaming=True)
    dataset = dataset.shuffle(seed=seed, buffer_size=10_000)

    with train_path.open("w", encoding="utf-8") as train_file, val_path.open("w", encoding="utf-8") as val_file:
        for row in dataset:
            raw_text = str(row.get("text", ""))
            text = normalize(raw_text)
            reason = rejection_reason(raw_text)
            if reason:
                counters[f"rejected_{reason}"] += 1
                continue
            text_hash = digest(text)
            if text_hash in seen:
                counters["rejected_duplicate"] += 1
                continue
            seen.add(text_hash)
            token_count = len(tokenizer.encode(text).ids) + 1
            split = "val" if int(text_hash[:8], 16) % 1000 < val_per_mille else "train"
            record = {"text": text, "id": row.get("id"), "url": row.get("url"), "date": row.get("date"), "sha256": text_hash, "token_count": token_count}
            (val_file if split == "val" else train_file).write(json.dumps(record, ensure_ascii=False) + "\n")
            counters[f"accepted_{split}_documents"] += 1
            if split == "val":
                val_tokens += token_count
            else:
                train_tokens += token_count
                if train_tokens >= target_tokens:
                    break
            if len(reservoir) < preview:
                reservoir.append({"split": split, "tokens": token_count, "text": text[:500], "url": row.get("url")})
            elif preview and rng.randrange(counters["accepted_train_documents"] + counters["accepted_val_documents"]) < preview:
                reservoir[rng.randrange(preview)] = {"split": split, "tokens": token_count, "text": text[:500], "url": row.get("url")}

    stats = {
        "dataset": DATASET_ID,
        "config": DATASET_CONFIG,
        "source_split": SOURCE_SPLIT,
        "tokenizer": str(tokenizer_path),
        "target_train_tokens": target_tokens,
        "train_tokens": train_tokens,
        "tokens_from_unique_train_documents": train_tokens,
        "val_tokens": val_tokens,
        "train_documents": counters["accepted_train_documents"],
        "val_documents": counters["accepted_val_documents"],
        "duplicates_removed": counters["rejected_duplicate"],
        "rejections": {key: value for key, value in counters.items() if key.startswith("rejected_") and key != "rejected_duplicate"},
        "preview": reservoir,
        "seed": seed,
        "val_per_mille": val_per_mille,
    }
    (output_dir / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output_dir / "preview.jsonl").write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in reservoir), encoding="utf-8")
    return stats


def sample_examples(count: int, seed: int = 42) -> None:
    dataset = load_dataset(DATASET_ID, DATASET_CONFIG, split=SOURCE_SPLIT, streaming=True)
    dataset = dataset.shuffle(seed=seed, buffer_size=10_000)
    accepted = 0
    for row in dataset:
        raw_text = str(row.get("text", ""))
        text = normalize(raw_text)
        if rejection_reason(raw_text):
            continue
        print(json.dumps({"text": text[:1000], "url": row.get("url")}, ensure_ascii=False))
        accepted += 1
        if accepted >= count:
            return


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-tokens", type=int, default=100_000_000)
    parser.add_argument("--output-dir", type=Path, default=Path("data/pretraining_next"))
    parser.add_argument("--tokenizer", type=Path, default=Path("tokenizer/tokenizer_v2.json"))
    parser.add_argument("--val-per-mille", type=int, default=20)
    parser.add_argument("--preview", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--preview-only", action="store_true", help="inspecciona ejemplos sin escribir datos")
    args = parser.parse_args()
    if args.preview_only:
        sample_examples(args.preview, args.seed)
    else:
        print(json.dumps(prepare(args.target_tokens, args.output_dir, args.tokenizer, args.val_per_mille, args.preview, args.seed), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

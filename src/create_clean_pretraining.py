"""Crea una copia limpia usando solo reglas de alta confianza.

Nunca escribe sobre ``data/pretraining_next``. La validación se copia sin
alteraciones para conservar una referencia comparable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

try:
    from .audit_clean_pretraining_next import fragment, high_confidence_classify
except ImportError:
    from audit_clean_pretraining_next import fragment, high_confidence_classify


SOURCE_ROOT = Path("data/pretraining_next")
OUTPUT_ROOT = Path("data/pretraining_next_clean")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def create(source_root: Path = SOURCE_ROOT, output_root: Path = OUTPUT_ROOT) -> dict:
    if source_root.resolve() == output_root.resolve():
        raise ValueError("La salida debe estar en una ruta distinta al corpus original")
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"La salida ya contiene archivos: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)
    train_source = source_root / "train.jsonl"
    val_source = source_root / "val.jsonl"
    train_output = output_root / "train.jsonl"
    excluded_output = output_root / "excluded_high_confidence.jsonl"

    accepted_documents = accepted_tokens = rejected_documents = rejected_tokens = 0
    rejection_counts: dict[str, int] = {}
    rejection_tokens: dict[str, int] = {}
    with train_source.open(encoding="utf-8") as source, train_output.open("w", encoding="utf-8") as clean, excluded_output.open("w", encoding="utf-8") as excluded:
        for line_number, line in enumerate(source, 1):
            row = json.loads(line)
            rules = high_confidence_classify(row)
            token_count = int(row.get("token_count", 0))
            if rules:
                rejected_documents += 1
                rejected_tokens += token_count
                for rule in rules:
                    rejection_counts[rule] = rejection_counts.get(rule, 0) + 1
                    rejection_tokens[rule] = rejection_tokens.get(rule, 0) + token_count
                excluded.write(json.dumps({
                    "source_line": line_number,
                    "url": row.get("url"),
                    "sha256": row.get("sha256"),
                    "tokens": token_count,
                    "characters": len(str(row.get("text", ""))),
                    "rules": rules,
                    "fragment": fragment(str(row.get("text", ""))),
                }, ensure_ascii=False) + "\n")
            else:
                clean.write(line)
                accepted_documents += 1
                accepted_tokens += token_count

    val_output = output_root / "val.jsonl"
    shutil.copyfile(val_source, val_output)
    report = {
        "source": str(source_root),
        "output": str(output_root),
        "train_source_sha256": sha256(train_source),
        "validation_source_sha256": sha256(val_source),
        "validation_copy_sha256": sha256(val_output),
        "accepted_train_documents": accepted_documents,
        "accepted_train_tokens": accepted_tokens,
        "excluded_train_documents": rejected_documents,
        "excluded_train_tokens": rejected_tokens,
        "excluded_by_rule_documents": rejection_counts,
        "excluded_by_rule_tokens": rejection_tokens,
        "validation_copied_unchanged": sha256(val_source) == sha256(val_output),
        "tokenizer": "tokenizer/tokenizer_v2.json",
        "tokenization_done": False,
    }
    (output_root / "stats.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE_ROOT)
    parser.add_argument("--output", type=Path, default=OUTPUT_ROOT)
    args = parser.parse_args()
    print(json.dumps(create(args.source, args.output), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

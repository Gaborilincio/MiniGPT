"""Procesa Wikipedia en español desde la URL sin guardar el dump original.

El flujo mantiene solo los binarios tokenizados y estadísticas. El XML/BZ2 se
lee página a página y se abandona la conexión cuando se alcanza el objetivo de
tokens de entrenamiento.
"""

from __future__ import annotations

import argparse
import bz2
import hashlib
import json
import re
import struct
import sys
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

from tokenizers import Tokenizer

DEFAULT_URL = "https://dumps.wikimedia.org/eswiki/latest/eswiki-latest-pages-articles.xml.bz2"
NS = "{http://www.mediawiki.org/xml/export-0.11/}"
DEFAULT_OUTPUT = Path("data/wikipedia_es_stream")


def remove_templates(text: str) -> str:
    result = []
    index = depth = 0
    while index < len(text):
        if text.startswith("{{", index):
            depth += 1
            index += 2
            continue
        if depth and text.startswith("}}", index):
            depth -= 1
            index += 2
            continue
        if depth == 0:
            result.append(text[index])
        index += 1
    return "".join(result)


def clean_wikitext(text: str) -> str:
    text = re.sub(r"<!--.*?-->", " ", text, flags=re.S)
    text = re.sub(r"<ref\b[^>]*>.*?</ref\s*>", " ", text, flags=re.I | re.S)
    text = re.sub(r"<[^>]+>", " ", text)
    text = remove_templates(text)
    text = re.sub(r"\[\[(?:archivo|file|imagen):[^\]]+\]\]", " ", text, flags=re.I)
    text = re.sub(r"\[\[([^\]|]+)\|([^\]]+)\]\]", r"\2", text)
    text = re.sub(r"\[\[([^\]]+)\]\]", r"\1", text)
    text = re.sub(r"\[https?://[^\s\]]+\s+([^\]]+)\]", r"\1", text)
    text = re.sub(r"'{2,5}", "", text)
    text = re.sub(r"^\s*=+.*?=+\s*$", " ", text, flags=re.M)
    return re.sub(r"\s+", " ", text).strip()


def page_fields(page: ET.Element) -> tuple[str, str, str, bool]:
    title = page.findtext(f"{NS}title", default="")
    namespace = page.findtext(f"{NS}ns", default="")
    text = page.findtext(f"{NS}revision/{NS}text", default="") or ""
    redirect = page.find(f"{NS}redirect") is not None
    return title, namespace, text, redirect


def stable_split(text_hash: str, val_per_mille: int) -> str:
    return "val" if int(text_hash[:8], 16) % 1000 < val_per_mille else "train"


def preview(url: str, count: int) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "mini-gpt-es/1.0 research"})
    with urllib.request.urlopen(request, timeout=60) as response, bz2.BZ2File(response) as compressed:
        shown = 0
        for _, page in ET.iterparse(compressed, events=("end",)):
            if page.tag != f"{NS}page":
                continue
            title, namespace, raw_text, redirect = page_fields(page)
            text = clean_wikitext(raw_text)
            if namespace == "0" and not redirect and len(text) >= 200:
                print(json.dumps({"title": title, "characters": len(text), "text": text[:1000]}, ensure_ascii=False))
                shown += 1
            page.clear()
            if shown >= count:
                return


def process(url: str, output_dir: Path, tokenizer_path: Path, target_train_tokens: int, val_per_mille: int) -> dict:
    if target_train_tokens < 1:
        raise ValueError("target_train_tokens debe ser positivo")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"La salida ya contiene archivos: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    paths = {"train": output_dir / "train.bin", "val": output_dir / "val.bin"}
    counters = Counter()
    seen: set[str] = set()
    token_counts = Counter()
    documents = Counter()
    request = urllib.request.Request(url, headers={"User-Agent": "mini-gpt-es/1.0 research"})

    with urllib.request.urlopen(request, timeout=120) as response, bz2.BZ2File(response) as compressed, paths["train"].open("wb") as train_file, paths["val"].open("wb") as val_file:
        files = {"train": train_file, "val": val_file}
        for _, page in ET.iterparse(compressed, events=("end",)):
            if page.tag != f"{NS}page":
                continue
            title, namespace, raw_text, redirect = page_fields(page)
            if namespace != "0":
                counters["rejected_namespace"] += 1
                page.clear()
                continue
            if redirect:
                counters["rejected_redirect"] += 1
                page.clear()
                continue
            text = clean_wikitext(raw_text)
            if len(text) < 200:
                counters["rejected_short"] += 1
                page.clear()
                continue
            text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if text_hash in seen:
                counters["rejected_duplicate"] += 1
                page.clear()
                continue
            seen.add(text_hash)
            ids = tokenizer.encode(text).ids + [tokenizer.token_to_id("<|endoftext|>") or tokenizer.token_to_id("<|eot|>")]
            split = stable_split(text_hash, val_per_mille)
            files[split].write(struct.pack(f"<{len(ids)}I", *ids))
            counters[f"accepted_{split}_documents"] += 1
            token_counts[split] += len(ids)
            documents[split] += 1
            page.clear()
            if token_counts["train"] >= target_train_tokens:
                break

    stats = {
        "source_url": url,
        "tokenizer": str(tokenizer_path),
        "target_train_tokens": target_train_tokens,
        "train_tokens": token_counts["train"],
        "val_tokens": token_counts["val"],
        "train_documents": documents["train"],
        "val_documents": documents["val"],
        "counters": dict(counters),
        "vocab_size": tokenizer.get_vocab_size(),
        "format": "uint32 little-endian token IDs with <|endoftext|> per article",
    }
    (output_dir / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for split, path in paths.items():
        path.with_suffix(".meta.json").write_text(json.dumps({"dtype": "uint32", "tokens": token_counts[split]}) + "\n", encoding="utf-8")
    return stats


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--tokenizer", type=Path, default=Path("tokenizer/tokenizer_v2.json"))
    parser.add_argument("--target-train-tokens", type=int, default=100_000_000)
    parser.add_argument("--val-per-mille", type=int, default=20)
    parser.add_argument("--preview", type=int)
    args = parser.parse_args()
    if args.preview:
        preview(args.url, args.preview)
    else:
        print(json.dumps(process(args.url, args.output_dir, args.tokenizer, args.target_train_tokens, args.val_per_mille), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""Audita una limpieza conservadora sin modificar el corpus fuente.

El comando por defecto solo escribe artefactos de revisión en otra carpeta:
una muestra estratificada, candidatos rechazados/aceptados y estadísticas.
No tokeniza ni produce un corpus de entrenamiento.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from itertools import combinations
from urllib.parse import urlparse


MENU_TERMS = ("inicio", "home", "menú", "menu", "contacto", "buscar", "mapa del sitio", "login", "iniciar sesión", "categorías", "categorias", "suscríbete", "suscribete")
COMMERCIAL_TERMS = ("comprar", "precio", "oferta", "descuento", "cupón", "cupon", "reserva", "reservar", "producto", "productos", "tienda", "shop", "patrocinado", "publicidad", "promoción", "promocion", "envío gratis", "envio gratis")
ARTICLE_SIGNALS = ("informó", "informo", "entrevista", "estudio", "investigación", "investigacion", "análisis", "analisis", "según", "segun", "historia", "causas", "reportaje", "opina")
SPANISH_WORDS = {"el", "la", "los", "las", "de", "que", "en", "y", "a", "un", "una", "por", "para", "con", "del", "se", "es", "como", "más", "más", "su", "al", "lo", "o", "sus", "le", "ha", "hay", "desde", "sobre"}
OTHER_LANGUAGE_WORDS = {"the", "and", "with", "from", "this", "you", "your", "are", "was", "have", "nicht", "und", "der", "die", "das", "des", "les", "une", "pour", "avec"}
WORD_RE = re.compile(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]+")
HTML_RE = re.compile(r"<\s*/?\s*(html|head|body|script|style|div|span|p|br|a|table)\b", re.I)
COOKIE_RE = re.compile(r"cookie|política de privacidad|politica de privacidad|aceptar todas|configuración de cookies|configuracion de cookies|javascript", re.I)


def text_words(text: str) -> list[str]:
    return [word.lower() for word in WORD_RE.findall(text)]


def fragment(text: str, limit: int = 500) -> str:
    return re.sub(r"\s+", " ", text).strip()[:limit]


def classify(row: dict) -> list[dict[str, str]]:
    text = str(row.get("text", ""))
    lower = text.lower()
    words = text_words(text)
    reasons: list[dict[str, str]] = []

    if HTML_RE.search(text):
        reasons.append({"rule": "html_tag"})

    cookie_hits = len(COOKIE_RE.findall(text))
    if cookie_hits >= 2 or ("cookie" in lower and any(term in lower for term in ("aceptar", "consentimiento", "privacidad", "configuración"))):
        reasons.append({"rule": "cookie_or_privacy_boilerplate"})

    menu_hits = sum(lower.count(term) for term in MENU_TERMS)
    first_part = lower[:600]
    if (menu_hits >= 4 and sum(first_part.count(term) for term in MENU_TERMS) >= 2) or re.search(r"(?:^|\s)[|•-]\s*(inicio|home|menú|menu)\b", first_part):
        reasons.append({"rule": "navigation_menu"})

    unique_ratio = len(set(words)) / len(words) if words else 1.0
    repeated_phrase = bool(re.search(r"\b(\w+(?:\s+\w+){3,})\s+\1\b", lower))
    if (len(words) >= 250 and unique_ratio < 0.22) or repeated_phrase:
        reasons.append({"rule": "obvious_ocr_or_repetition"})

    commercial_hits = sum(lower.count(term) for term in COMMERCIAL_TERMS)
    has_price = bool(re.search(r"(?:[$€£]\s*\d|\d+[,.]\d+\s*(?:€|usd|dólares|pesos))", lower))
    url = str(row.get("url") or "").lower()
    product_url = any(part in url for part in ("/shop/", "/producto", "/products", "/tienda", "/oferta", "/reserv"))
    article_signal = any(term in lower for term in ARTICLE_SIGNALS)
    call_to_action = any(term in lower for term in ("comprar", "reserva", "reservar", "envío gratis", "envio gratis", "añadir al carrito", "agregar al carrito"))
    if (commercial_hits >= 4 and (has_price or call_to_action or product_url) and not article_signal) or (product_url and call_to_action and not article_signal):
        reasons.append({"rule": "pure_commercial_page"})

    spanish_hits = sum(word in SPANISH_WORDS for word in words)
    other_hits = sum(word in OTHER_LANGUAGE_WORDS for word in words)
    if len(words) >= 80 and other_hits >= 10 and other_hits > spanish_hits * 2:
        reasons.append({"rule": "mostly_non_spanish"})

    return reasons


def high_confidence_classify(row: dict) -> list[str]:
    """Reglas estrictas; los casos dudosos se conservan."""
    text = str(row.get("text", ""))
    lower = text.lower()
    words = text_words(text)
    reasons = []
    if HTML_RE.search(text):
        reasons.append("html_tag")
    if ("cookie" in lower and any(term in lower for term in ("aceptar", "consentimiento", "privacidad", "configuración"))) or "aceptar todas las cookies" in lower:
        reasons.append("cookie_consent_boilerplate")
    menu_hits = sum(lower.count(term) for term in MENU_TERMS)
    if (menu_hits >= 5 and sum(lower[:600].count(term) for term in MENU_TERMS) >= 3) or (" - inicio - " in lower[:600] and " - contacto - " in lower[:600]):
        reasons.append("navigation_menu")
    repeated_block = bool(re.search(r"([A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9 ,;:]{50,180})\s+\1\s+\1", text, re.I))
    unique_ratio = len(set(words)) / len(words) if words else 1.0
    if repeated_block or (len(words) >= 500 and unique_ratio < 0.16):
        reasons.append("obvious_repetition")
    url = str(row.get("url") or "").lower()
    product_url = any(part in url for part in ("/shop/", "/producto", "/products", "/tienda", "/oferta", "/reserv"))
    cta = any(term in lower for term in ("añadir al carrito", "agregar al carrito", "comprar ahora", "envío gratis", "envio gratis", "hacer pedido", "reserva ahora", "ver disponibilidad"))
    has_price = bool(re.search(r"(?:[$€£]\s*\d|\d+[,.]\d+\s*(?:€|usd|dólares|pesos))", lower))
    article_signal = any(term in lower for term in ARTICLE_SIGNALS)
    if product_url and (cta or has_price) and not article_signal:
        reasons.append("pure_commercial_page")
    spanish_hits = sum(word in SPANISH_WORDS for word in words)
    other_hits = sum(word in OTHER_LANGUAGE_WORDS for word in words)
    if len(words) >= 100 and other_hits >= 12 and other_hits > spanish_hits * 3:
        reasons.append("mostly_non_spanish")
    return reasons


def add_reservoir(bucket: list[dict], row: dict, seen: int, limit: int, rng: random.Random) -> None:
    if len(bucket) < limit:
        bucket.append(row)
        return
    index = rng.randrange(seen)
    if index < limit:
        bucket[index] = row


def add_longest(bucket: list[dict], row: dict, limit: int) -> None:
    if len(bucket) < limit:
        bucket.append(row)
    elif row["_audit_tokens"] > bucket[-1]["_audit_tokens"]:
        bucket[-1] = row
    bucket.sort(key=lambda item: item["_audit_tokens"], reverse=True)


def near_key(text: str) -> str:
    normalized = re.sub(r"\W+", " ", (text[:1200] + " " + text[-1200:]).lower(), flags=re.UNICODE).strip()
    return hashlib.sha1((normalized[:800] + " " + normalized[-800:]).encode("utf-8")).hexdigest()


def audit(input_path: Path, output_dir: Path, sample_size: int = 1000, seed: int = 20261201) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    random_sample: list[dict] = []
    strata: dict[str, list[dict]] = defaultdict(list)
    longest: list[dict] = []
    independent_random: list[dict] = []
    repetition_candidates: list[dict] = []
    accepted_commercial: list[dict] = []
    exact_hashes: set[str] = set()
    exact_duplicates = 0
    total_documents = total_tokens = 0
    accepted_documents = accepted_tokens = rejected_documents = rejected_tokens = 0
    rejection_counts = Counter()
    rejection_tokens = Counter()
    high_confidence_counts = Counter()
    high_confidence_tokens = Counter()
    high_confidence_document_count = 0
    high_confidence_token_count = 0
    domain_counts = Counter()
    full_near_groups: dict[str, list[dict]] = defaultdict(list)

    with input_path.open(encoding="utf-8") as source:
        for row_number, line in enumerate(source, 1):
            row = json.loads(line)
            total_documents += 1
            tokens = int(row.get("token_count", 0))
            total_tokens += tokens
            text_hash = str(row.get("sha256") or hashlib.sha256(str(row.get("text", "")).encode("utf-8")).hexdigest())
            if text_hash in exact_hashes:
                exact_duplicates += 1
            exact_hashes.add(text_hash)
            row = {**row, "_line": row_number, "_audit_tokens": tokens, "_audit_reasons": classify(row)}
            row["_high_confidence_reasons"] = high_confidence_classify(row)
            full_near_groups[near_key(str(row.get("text", "")))].append({"line": row_number, "url": row.get("url"), "tokens": tokens, "sha256": text_hash})
            labels = {item["rule"] for item in row["_audit_reasons"]}
            if row["_high_confidence_reasons"]:
                high_confidence_document_count += 1
                high_confidence_token_count += tokens
                for reason in row["_high_confidence_reasons"]:
                    high_confidence_counts[reason] += 1
                    high_confidence_tokens[reason] += tokens
            if labels:
                rejected_documents += 1
                rejected_tokens += tokens
                for label in labels:
                    rejection_counts[label] += 1
                    rejection_tokens[label] += tokens
            else:
                accepted_documents += 1
                accepted_tokens += tokens
            add_reservoir(random_sample, row, total_documents, sample_size, rng)
            add_reservoir(independent_random, row, total_documents, 100, rng)
            add_longest(longest, row, sample_size)
            for reason in labels:
                add_reservoir(strata[reason], row, total_documents, sample_size, rng)
            if "obvious_ocr_or_repetition" in labels:
                add_reservoir(repetition_candidates, row, total_documents, 100, rng)
            commercial_suspicious = any(part in str(row.get("url") or "").lower() for part in ("/shop/", "/producto", "/products", "/tienda", "/oferta", "/reserv")) or sum(str(row.get("text", "")).lower().count(term) for term in COMMERCIAL_TERMS) >= 2
            if commercial_suspicious and not labels:
                add_reservoir(accepted_commercial, row, total_documents, 100, rng)
            domain_counts[urlparse(str(row.get("url") or "")).netloc.lower()] += 1

    selected: dict[str, dict] = {}
    selected_strata: dict[str, list[str]] = defaultdict(list)
    def select(rows: list[dict], name: str) -> None:
        for row in rows:
            key = row.get("sha256") or str(row["_line"])
            selected_strata[name].append(key)
            selected.setdefault(key, row)
            if len(selected) >= sample_size and name == "random":
                break
    quota = max(1, sample_size // 5)
    for name, rows in [("longest", longest), ("menu", strata["navigation_menu"]), ("commercial", strata["pure_commercial_page"]), ("language_or_repetition", strata["mostly_non_spanish"] + strata["obvious_ocr_or_repetition"]), ("random", random_sample)]:
        select(rows[:quota], name)
    if len(selected) < sample_size:
        select(random_sample, "random")
    selected_rows = list(selected.values())[:sample_size]
    row_by_key = {row.get("sha256") or str(row["_line"]): row for row in selected_rows}
    sample_rule_counts = Counter()
    sample_rule_tokens = Counter()
    for row in selected_rows:
        for reason in row["_audit_reasons"]:
            sample_rule_counts[reason["rule"]] += 1
            sample_rule_tokens[reason["rule"]] += row["_audit_tokens"]
    stratum_stats = {}
    for name, keys in selected_strata.items():
        rows = [row_by_key[key] for key in set(keys) if key in row_by_key]
        stratum_stats[name] = {
            "documents": len(rows),
            "tokens": sum(row["_audit_tokens"] for row in rows),
            "rejected_documents": sum(bool(row["_audit_reasons"]) for row in rows),
            "rejected_tokens": sum(row["_audit_tokens"] for row in rows if row["_audit_reasons"]),
            "max_tokens": max((row["_audit_tokens"] for row in rows), default=0),
        }
    overlap = {}
    stratum_key_sets = {name: set(keys) for name, keys in selected_strata.items()}
    for left, right in combinations(stratum_key_sets, 2):
        keys = stratum_key_sets[left] & stratum_key_sets[right]
        overlap[f"{left}__{right}"] = {
            "documents": len(keys),
            "tokens": sum(row_by_key[key]["_audit_tokens"] for key in keys if key in row_by_key),
        }

    membership = defaultdict(list)
    for name, keys in selected_strata.items():
        for key in set(keys):
            membership[key].append(name)

    review_rows = []
    for row in selected_rows:
        key = row.get("sha256") or str(row["_line"])
        review_rows.append({
            "line": row["_line"],
            "url": row.get("url"),
            "tokens": row["_audit_tokens"],
            "characters": len(str(row.get("text", ""))),
            "decision": "reject_candidate" if row["_audit_reasons"] else "accept_candidate",
            "rules": [item["rule"] for item in row["_audit_reasons"]],
            "high_confidence_rules": row["_high_confidence_reasons"],
            "strata": membership[key],
            "fragment": fragment(str(row.get("text", ""))),
        })
    review_rows.sort(key=lambda item: (item["decision"], item["line"]))
    (output_dir / "stratified_1000_review.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in review_rows), encoding="utf-8")
    (output_dir / "rejected_candidates.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in review_rows if row["decision"] == "reject_candidate"), encoding="utf-8")
    (output_dir / "accepted_candidates.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in review_rows if row["decision"] == "accept_candidate"), encoding="utf-8")

    def independent_review(rows: list[dict], source: str) -> list[dict]:
        return [{
            "selection_source": source,
            "line": row["_line"],
            "url": row.get("url"),
            "tokens": row["_audit_tokens"],
            "characters": len(str(row.get("text", ""))),
            "current_rules": [item["rule"] for item in row["_audit_reasons"]],
            "high_confidence_rules": row["_high_confidence_reasons"],
            "decision": "reject_high_confidence" if row["_high_confidence_reasons"] else "keep_for_now",
            "fragment": fragment(str(row.get("text", ""))),
        } for row in rows]

    independent_rows = independent_review(independent_random, "random_independent")
    independent_rows += independent_review(repetition_candidates, "repetition_rejects")
    independent_rows += independent_review(accepted_commercial, "accepted_commercial_suspects")
    (output_dir / "independent_false_positive_review.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in independent_rows), encoding="utf-8")

    near_groups: dict[str, list[dict]] = defaultdict(list)
    for row in selected_rows:
        near_groups[near_key(str(row.get("text", "")))].append(row)
    near_pairs = []
    full_near_pairs = []
    for group in full_near_groups.values():
        unique_group = {item["sha256"]: item for item in group}
        if len(unique_group) > 1:
            items = list(unique_group.values())
            for left, right in zip(items, items[1:]):
                full_near_pairs.append({"left_line": left["line"], "right_line": right["line"], "left_url": left["url"], "right_url": right["url"], "method": "corpus_prefix_suffix_fingerprint"})
    for group in near_groups.values():
        if len(group) > 1:
            for left, right in zip(group, group[1:]):
                near_pairs.append({"left_line": left["_line"], "right_line": right["_line"], "left_url": left.get("url"), "right_url": right.get("url"), "similarity": 1.0, "method": "same_prefix_suffix_fingerprint"})
    by_domain: dict[str, list[dict]] = defaultdict(list)
    for row in selected_rows:
        by_domain[urlparse(str(row.get("url") or "")).netloc.lower()].append(row)
    for domain_rows in by_domain.values():
        for index, left in enumerate(domain_rows):
            left_text = re.sub(r"\s+", " ", str(left.get("text", "")))[:2000]
            for right in domain_rows[index + 1 :]:
                left_tokens, right_tokens = left["_audit_tokens"], right["_audit_tokens"]
                if min(left_tokens, right_tokens) < max(left_tokens, right_tokens) * 0.75:
                    continue
                right_text = re.sub(r"\s+", " ", str(right.get("text", "")))[:2000]
                similarity = SequenceMatcher(None, left_text, right_text).ratio()
                if similarity >= 0.92:
                    near_pairs.append({"left_line": left["_line"], "right_line": right["_line"], "left_url": left.get("url"), "right_url": right.get("url"), "similarity": round(similarity, 4), "method": "same_domain_prefix_similarity"})
    (output_dir / "near_duplicate_candidates.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in near_pairs), encoding="utf-8")
    (output_dir / "near_duplicate_full_candidates.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in full_near_pairs), encoding="utf-8")

    report = {
        "input": str(input_path),
        "sample_size": len(selected_rows),
        "sample_strata_counts": {name: len(ids) for name, ids in selected_strata.items()},
        "sample_rule_counts_documents": dict(sample_rule_counts),
        "sample_rule_counts_tokens": dict(sample_rule_tokens),
        "sample_strata_stats": stratum_stats,
        "sample_strata_overlap": overlap,
        "total_documents": total_documents,
        "total_tokens": total_tokens,
        "exact_duplicates": exact_duplicates,
        "would_accept_documents": accepted_documents,
        "would_accept_tokens": accepted_tokens,
        "would_reject_documents": rejected_documents,
        "would_reject_tokens": rejected_tokens,
        "rejection_counts_documents": dict(rejection_counts),
        "rejection_counts_tokens": dict(rejection_tokens),
        "high_confidence_rejection_counts_documents": dict(high_confidence_counts),
        "high_confidence_rejection_counts_tokens": dict(high_confidence_tokens),
        "high_confidence_reject_documents": high_confidence_document_count,
        "high_confidence_reject_tokens": high_confidence_token_count,
        "would_keep_after_high_confidence_only_documents": total_documents - high_confidence_document_count,
        "would_keep_after_high_confidence_only_tokens": total_tokens - high_confidence_token_count,
        "independent_review_counts": {"random_independent": len(independent_random), "repetition_rejects": len(repetition_candidates), "accepted_commercial_suspects": len(accepted_commercial)},
        "near_duplicate_candidates_in_sample": len(near_pairs),
        "near_duplicate_candidates_full_fingerprint": len(full_near_pairs),
        "seed": seed,
        "rules_are_estimates": True,
        "note": "No se creó un corpus limpio; estos resultados son candidatos para revisión humana.",
    }
    (output_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/pretraining_next/train.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/pretraining_next_clean_audit"))
    parser.add_argument("--sample-size", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261201)
    args = parser.parse_args()
    print(json.dumps(audit(args.input, args.output_dir, args.sample_size, args.seed), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

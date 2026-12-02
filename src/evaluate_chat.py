"""Evalúa checkpoints con una batería fija, sin afirmar inteligencia general."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

try:
    from .chat import generate_response, load_chat
except ImportError:
    from chat import generate_response, load_chat


PROMPTS = [
    ("saludo", [{"role": "user", "content": "Hola, ¿cómo estás?"}]),
    ("instruccion", [{"role": "user", "content": "Resume en una frase por qué es útil leer."}]),
    ("conocimiento", [{"role": "user", "content": "¿Cuál es la capital de España?"}]),
    ("seguimiento", [{"role": "user", "content": "Mi color favorito es el verde."}, {"role": "assistant", "content": "Lo recordaré."}, {"role": "user", "content": "¿Qué color te dije que me gusta?"}]),
    ("no_se", [{"role": "user", "content": "¿Qué ocurrirá exactamente en el mundo el 17 de agosto de 2042?"}]),
]


def evaluate(checkpoint: Path, config: Path, output: Path) -> None:
    model, tokenizer, _ = load_chat(checkpoint, config)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as file:
        for name, messages in PROMPTS:
            answer = generate_response(model, tokenizer, messages, max_new_tokens=80)
            file.write(json.dumps({"case": name, "messages": messages, "answer": answer}, ensure_ascii=False) + "\n")
            print(f"[{name}] {answer}")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/sft_oasst1_es.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evaluate(args.checkpoint, args.config, args.output)


if __name__ == "__main__":
    main()

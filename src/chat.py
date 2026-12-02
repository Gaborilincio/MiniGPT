"""CLI de chat local con historial acotado a la ventana del modelo."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import yaml
from tokenizers import Tokenizer

try:
    from .model_factory import build_model
except ImportError:
    from model_factory import build_model


def format_messages(messages: list[dict[str, str]]) -> str:
    return "".join(f"<|{message['role']}|>\n{message['content'].strip()}\n" + ("<|eot|>\n" if message["role"] == "assistant" else "") for message in messages)


def assistant_prompt(messages: list[dict[str, str]]) -> str:
    # El turno vacío del asistente no debe cerrarse con <|eot|>: el modelo
    # continúa justo después de la marca, como en el entrenamiento.
    return format_messages(messages) + "<|assistant|>\n"


def load_chat(checkpoint_path: Path, config_path: Path):
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    tokenizer = Tokenizer.from_file(str(config["data"]["tokenizer"]))
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    requested = config.get("training", {}).get("device", "auto")
    device = torch.device("cuda" if requested == "cuda" and torch.cuda.is_available() else "cpu")
    model = build_model(config["model"]).to(device).eval()
    model.load_state_dict(checkpoint["model"])
    return model, tokenizer, config


def generate_response(model, tokenizer, messages, max_new_tokens=120, temperature=0.8, top_k=50) -> str:
    prompt = assistant_prompt(messages)
    ids = tokenizer.encode(prompt).ids
    device = next(model.parameters()).device
    prompt_ids = ids[-model.contexto :]
    generated = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    prompt_length = generated.shape[1]
    eot_id = tokenizer.token_to_id("<|eot|>")
    with torch.inference_mode():
        for _ in range(max_new_tokens):
            logits, _ = model(generated[:, -model.contexto :])
            values, indices = torch.topk(logits[:, -1] / max(temperature, 1e-5), min(top_k, logits.shape[-1]))
            next_id = indices.gather(-1, torch.multinomial(torch.softmax(values, dim=-1), 1))
            generated = torch.cat((generated, next_id), dim=1)
            if eot_id is not None and int(next_id.item()) == eot_id:
                break
    return tokenizer.decode(generated[0, prompt_length:].tolist(), skip_special_tokens=True).strip()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/sft_oasst1_es.yaml"))
    parser.add_argument("--max-new-tokens", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    args = parser.parse_args()
    model, tokenizer, _ = load_chat(args.checkpoint, args.config)
    history: list[dict[str, str]] = []
    print("Chat listo. Escribe /salir para terminar.")
    while True:
        user_text = input("Tú: ").strip()
        if user_text == "/salir":
            break
        if not user_text:
            continue
        history.append({"role": "user", "content": user_text})
        answer = generate_response(model, tokenizer, history, args.max_new_tokens, args.temperature, args.top_k)
        history.append({"role": "assistant", "content": answer})
        print(f"GPT: {answer}")


if __name__ == "__main__":
    main()

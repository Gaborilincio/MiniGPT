import argparse
from pathlib import Path

import torch
from tokenizers import Tokenizer

from model import MiniGPT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", default="Había una vez")
    parser.add_argument("--tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--checkpoint", default="checkpoints/best.pt")
    args = parser.parse_args()

    if args.tokens < 1 or args.temperature <= 0 or args.top_k < 1:
        parser.error("tokens, temperature y top-k deben ser mayores que cero")

    ruta = Path(args.checkpoint)
    if not ruta.exists():
        raise FileNotFoundError(
            "Falta checkpoints/best.pt. Ejecuta primero src/train.py"
        )

    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = Tokenizer.from_file("tokenizer/tokenizer.json")
    checkpoint = torch.load(ruta, map_location="cpu", weights_only=True)

    if checkpoint["vocab_size"] != tokenizer.get_vocab_size():
        raise ValueError("El tokenizador no coincide con el checkpoint")

    modelo = MiniGPT(
        vocab_size=checkpoint["vocab_size"],
        contexto=checkpoint["contexto"],
    ).to(dispositivo)

    modelo.load_state_dict(checkpoint["modelo"])
    modelo.eval()

    ids = tokenizer.encode(args.prompt).ids
    if not ids:
        raise ValueError("El prompt no produjo tokens")

    fin_cuento = tokenizer.token_to_id("<|endoftext|>")

    with torch.inference_mode():
        for _ in range(args.tokens):
            entrada = torch.tensor(
                [ids[-modelo.contexto :]],
                dtype=torch.long,
                device=dispositivo,
            )

            logits, _ = modelo(entrada)
            logits = logits[0, -1] / args.temperature

            mejores_valores, mejores_ids = torch.topk(
                logits, k=min(args.top_k, logits.numel())
            )
            probabilidades = torch.softmax(mejores_valores, dim=-1)
            posicion = torch.multinomial(probabilidades, num_samples=1)
            siguiente = mejores_ids[posicion].item()

            if siguiente == fin_cuento:
                break

            ids.append(siguiente)

    print(tokenizer.decode(ids, skip_special_tokens=True))


if __name__ == "__main__":
    main()

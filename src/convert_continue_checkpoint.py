"""Exporta el checkpoint local de continuación a un formato de inferencia seguro."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


DEFAULT_INPUT = Path("checkpoints/pretrain_100m_continue/best.pt")
DEFAULT_OUTPUT = Path("checkpoints/pretrain_100m_continue/best_inference.pt")


def convert(input_path: Path, output_path: Path) -> dict:
    if input_path.resolve() != DEFAULT_INPUT.resolve():
        raise ValueError("Por seguridad, solo se acepta checkpoints/pretrain_100m_continue/best.pt")

    # Este archivo fue creado por nuestro entrenamiento local; no aplicar esto
    # a checkpoints descargados o de origen desconocido.
    checkpoint = torch.load(input_path, map_location="cpu", weights_only=False)
    config = checkpoint.get("config", {})
    model_config = config.get("model", {})
    state_dict = checkpoint.get("model")
    if not model_config or not isinstance(state_dict, dict):
        raise ValueError("El checkpoint no contiene config.model y model válidos")
    if not all(isinstance(value, torch.Tensor) for value in state_dict.values()):
        raise TypeError("model debe contener únicamente tensores")

    metadata = {
        "checkpoint_type": "pretrain_100m_inference",
        "model_config": model_config,
        "vocab_size": int(model_config["vocab_size"]),
        "contexto": int(model_config["contexto"]),
        "tokenizer": config["data"]["tokenizer"],
        "step": int(checkpoint["step"]),
        "tokens_processed": int(checkpoint["tokens_processed"]),
        "best_val_loss": float(checkpoint["best_val_loss"]),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": state_dict, **metadata}, output_path)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    metadata = convert(args.input, args.output)
    safe = torch.load(args.output, map_location="cpu", weights_only=True)
    print(f"Exportado: {args.output}")
    print(f"Paso: {metadata['step']} | vocab_size: {metadata['vocab_size']} | claves: {list(safe)}")


if __name__ == "__main__":
    main()

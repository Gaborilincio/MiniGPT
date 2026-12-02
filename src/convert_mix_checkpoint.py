"""Exporta el mejor checkpoint mixto FP32 local para inferencia segura."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


DEFAULT_INPUT = Path("checkpoints/pretrain_100m_mix_fp32/best.pt")
DEFAULT_OUTPUT = Path("checkpoints/pretrain_100m_mix_fp32/best_inference.pt")


def convert(input_path: Path, output_path: Path) -> dict:
    if input_path.resolve() != DEFAULT_INPUT.resolve():
        raise ValueError("Por seguridad, solo se acepta el best.pt mixto FP32 local")
    checkpoint = torch.load(input_path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    state_dict = checkpoint["model"]
    if not all(isinstance(value, torch.Tensor) for value in state_dict.values()):
        raise TypeError("El state_dict contiene valores no tensoriales")
    metadata = {
        "checkpoint_type": "pretrain_100m_inference",
        "model_config": config["model"],
        "vocab_size": int(config["model"]["vocab_size"]),
        "contexto": int(config["model"]["contexto"]),
        "tokenizer": config["data"]["tokenizer"],
        "step": int(checkpoint["step"]),
        "tokens_processed": int(checkpoint["tokens_processed"]),
        "best_val_loss": float(checkpoint["best_val_loss"]),
        "val_losses": checkpoint.get("config", {}).get("validation_losses"),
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
    print(f"Paso: {metadata['step']} | val loss: {metadata['best_val_loss']} | claves: {list(safe)}")


if __name__ == "__main__":
    main()

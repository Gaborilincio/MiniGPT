"""Crea un checkpoint seguro para inferencia a partir del checkpoint local.

Solo se permite convertir el checkpoint local indicado por defecto. No uses
este conversor con archivos descargados o no confiables.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


DEFAULT_INPUT = Path("checkpoints/pretrain_100m/last.pt")
DEFAULT_OUTPUT = Path("checkpoints/pretrain_100m/inference.pt")


def convert(input_path: Path, output_path: Path) -> dict:
    if input_path.resolve() != DEFAULT_INPUT.resolve():
        raise ValueError("Por seguridad, solo se acepta checkpoints/pretrain_100m/last.pt")
    # Permitido únicamente porque el archivo fue generado por nuestro entrenamiento local.
    checkpoint = torch.load(input_path, map_location="cpu", weights_only=False)
    required = {"model", "config", "step", "tokens_processed"}
    if not required.issubset(checkpoint) or "model" not in checkpoint["config"]:
        raise ValueError("El checkpoint no tiene el formato de preentrenamiento esperado")
    state_dict = checkpoint["model"]
    if not all(isinstance(value, torch.Tensor) for value in state_dict.values()):
        raise TypeError("El state_dict contiene valores que no son tensores")
    metadata = {
        "checkpoint_type": "pretrain_100m_inference",
        "model_config": checkpoint["config"]["model"],
        "tokenizer": checkpoint["config"]["data"]["tokenizer"],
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
    convert(args.input, args.output)
    safe = torch.load(args.output, map_location="cpu", weights_only=True)
    print(f"Checkpoint de inferencia creado: {args.output}")
    print(f"Paso: {safe['step']} | tokens: {safe['tokens_processed']:,} | claves: {list(safe)}")


if __name__ == "__main__":
    main()

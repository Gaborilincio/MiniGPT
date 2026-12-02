"""Exporta checkpoints locales de preentrenamiento a un formato de inferencia.

Solo acepta rutas producidas por este proyecto: `weights_only=False` queda
limitado a archivos generados por el entrenamiento local.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

ALLOWED_INPUTS = {
    Path("checkpoints/pretrain_100m/last.pt"): Path("checkpoints/pretrain_100m/inference.pt"),
    Path("checkpoints/pretrain_100m_continue/best.pt"): Path("checkpoints/pretrain_100m_continue/best_inference.pt"),
    Path("checkpoints/pretrain_100m_mix_fp32/best.pt"): Path("checkpoints/pretrain_100m_mix_fp32/best_inference.pt"),
}


def default_output(input_path: Path) -> Path:
    for allowed, output in ALLOWED_INPUTS.items():
        if allowed.resolve() == input_path.resolve():
            return output
    raise ValueError("Por seguridad, solo se aceptan checkpoints locales de este proyecto")


def convert(input_path: Path, output_path: Path | None = None) -> dict:
    default = default_output(input_path)  # valida la ruta incluso si se pasa --output
    output_path = output_path or default
    if output_path.exists():
        raise FileExistsError(f"La salida ya existe: {output_path}")
    checkpoint = torch.load(input_path, map_location="cpu", weights_only=False)
    config = checkpoint.get("config") or {}
    model_config = config.get("model")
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
        "tokenizer": config.get("data", {}).get("tokenizer", "tokenizer/tokenizer_v2.json"),
        "step": int(checkpoint["step"]),
        "tokens_processed": int(checkpoint["tokens_processed"]),
        "best_val_loss": float(checkpoint["best_val_loss"]),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": state_dict, **metadata}, output_path)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("checkpoints/pretrain_100m_mix_fp32/best.pt"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or default_output(args.input)
    metadata = convert(args.input, output)
    safe = torch.load(output, map_location="cpu", weights_only=True)
    print(f"Exportado: {output}")
    print(f"Paso: {metadata['step']} | val loss: {metadata['best_val_loss']} | claves: {list(safe)}")


if __name__ == "__main__":
    main()

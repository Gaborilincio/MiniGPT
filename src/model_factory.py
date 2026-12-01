"""Construcción reproducible del modelo nuevo sin afectar el modelo legado."""

from __future__ import annotations

try:
    from .model import MiniGPT
except ImportError:
    from model import MiniGPT


def build_model(model_config: dict, vocab_size: int | None = None) -> MiniGPT:
    config = dict(model_config)
    if vocab_size is not None:
        config["vocab_size"] = vocab_size
    return MiniGPT(**config)


def count_parameters(model: MiniGPT) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)

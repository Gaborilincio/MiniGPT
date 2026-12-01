"""Evalúa un checkpoint en validaciones independientes, sin entrenar."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

try:
    from .memmap_dataset import MemmapTokenDataset
    from .model_factory import build_model
except ImportError:
    from memmap_dataset import MemmapTokenDataset
    from model_factory import build_model


def loader_for(path: Path, block_size: int, batch_size: int, windows: int) -> DataLoader:
    dataset = MemmapTokenDataset(path, block_size)
    if windows >= len(dataset):
        indices = range(len(dataset))
    else:
        step = max(1, len(dataset) // windows)
        indices = list(range(0, len(dataset), step))[:windows]
    return DataLoader(Subset(dataset, indices), batch_size=batch_size, shuffle=False, num_workers=0)


def evaluate(model, loader, device, amp_enabled: bool) -> dict:
    losses = []
    model.eval()
    with torch.inference_mode():
        for inputs, targets in loader:
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                logits, _ = model(inputs.to(device), targets.to(device))
            losses.append(float(torch.nn.functional.cross_entropy(logits.flatten(0, 1), targets.to(device).flatten()).item()))
    return {"loss": sum(losses) / len(losses), "batches": len(losses), "min_batch_loss": min(losses), "max_batch_loss": max(losses)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/pretrain_100m_continue/best_inference.pt"))
    parser.add_argument("--tokenizer", type=Path, default=Path("tokenizer/tokenizer_v2.json"))
    parser.add_argument("--web-val", type=Path, default=Path("data/pretraining_next_clean/val.bin"))
    parser.add_argument("--wikipedia-val", type=Path, default=Path("data/wikipedia_es_stream/val.bin"))
    parser.add_argument("--block-size", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--windows", type=int, default=256)
    parser.add_argument("--output", type=Path, default=Path("outputs/pretrain_100m_two_validation_baseline.json"))
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = build_model(checkpoint["model_config"])
    model.load_state_dict(checkpoint["model"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    amp_enabled = device.type == "cuda"
    result = {"checkpoint": str(args.checkpoint), "step": checkpoint.get("step"), "best_val_loss": checkpoint.get("best_val_loss"), "validations": {}}
    for name, path in (("web", args.web_val), ("wikipedia", args.wikipedia_val)):
        result["validations"][name] = {"path": str(path), **evaluate(model, loader_for(path, args.block_size, args.batch_size, args.windows), device, amp_enabled)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

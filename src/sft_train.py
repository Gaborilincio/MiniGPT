"""Ajuste supervisado desde un checkpoint v2, con pérdida assistant-only."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

try:
    from .model_factory import build_model, count_parameters
    from .sft_dataset import SFTDataset
except ImportError:
    from model_factory import build_model, count_parameters
    from sft_dataset import SFTDataset


def evaluate(model, loader, device, amp_enabled, limit):
    model.eval()
    losses = []
    with torch.inference_mode():
        for index, (inputs, labels) in enumerate(loader):
            if index >= limit:
                break
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                logits, _ = model(inputs.to(device))
                losses.append(torch.nn.functional.cross_entropy(logits.flatten(0, 1), labels.to(device).flatten(), ignore_index=-100).item())
    model.train()
    return float(np.mean(losses)) if losses else float("inf")


def train(config_path: Path, pretrained: Path, steps_override: int | None = None) -> Path:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    data, training = config["data"], config["training"]
    random.seed(training["seed"])
    np.random.seed(training["seed"])
    torch.manual_seed(training["seed"])
    device = torch.device(training.get("device", "cuda"))
    amp_enabled = bool(training.get("amp", True) and device.type == "cuda")
    train_data = SFTDataset(Path(data["train_jsonl"]), Path(data["tokenizer"]), data["block_size"])
    val_data = SFTDataset(Path(data["val_jsonl"]), Path(data["tokenizer"]), data["block_size"])
    train_loader = DataLoader(train_data, batch_size=data["batch_size"], shuffle=True, num_workers=data.get("num_workers", 0), pin_memory=amp_enabled)
    val_loader = DataLoader(val_data, batch_size=data["batch_size"], shuffle=False, num_workers=data.get("num_workers", 0), pin_memory=amp_enabled)
    model = build_model(config["model"]).to(device)
    checkpoint = torch.load(pretrained, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"])
    print(f"Parámetros cargados desde cero: {count_parameters(model):,}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=training["learning_rate"], weight_decay=training["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    output_dir = Path(training["checkpoint_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = Path(training["log_path"])
    log_path.parent.mkdir(parents=True, exist_ok=True)
    iterator = iter(train_loader)
    best_val = float("inf")
    start = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    total_steps = steps_override or training["steps"]
    for step in range(1, total_steps + 1):
        train_loss = 0.0
        for _ in range(training["grad_accum_steps"]):
            try:
                inputs, labels = next(iterator)
            except StopIteration:
                iterator = iter(train_loader)
                inputs, labels = next(iterator)
            inputs, labels = inputs.to(device), labels.to(device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                logits, _ = model(inputs)
                loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), labels.flatten(), ignore_index=-100) / training["grad_accum_steps"]
            scaler.scale(loss).backward()
            train_loss += loss.item()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), training["grad_clip"])
        scaler.step(optimizer)
        scaler.update()
        if step % training["eval_every"] == 0 or step == total_steps:
            val_loss = evaluate(model, val_loader, device, amp_enabled, training["eval_batches"])
            metrics = {"step": step, "train_loss": train_loss, "val_loss": val_loss, "seconds": time.perf_counter() - start}
            with log_path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(metrics) + "\n")
            print(f"Paso {step} | train={train_loss:.4f} | val={val_loss:.4f}")
            payload = {"model": model.state_dict(), "config": config["model"], "source_pretrain": str(pretrained), "step": step, "val_loss": val_loss}
            torch.save(payload, output_dir / "last.pt")
            if val_loss < best_val:
                best_val = val_loss
                torch.save(payload, output_dir / "best.pt")
    return output_dir / "last.pt"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/sft_100m.yaml"))
    parser.add_argument("--pretrained", type=Path, required=True)
    parser.add_argument("--steps", type=int)
    args = parser.parse_args()
    print(f"Checkpoint SFT: {train(args.config, args.pretrained, args.steps)}")


if __name__ == "__main__":
    main()

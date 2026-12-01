"""Entrena y valida el mini GPT."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

try:
    from .dataset import CausalTextDataset
    from .model import GPTConfig, MiniGPT
except ImportError:  # Permite ejecutar `python src/train.py` desde la raíz.
    from dataset import CausalTextDataset
    from model import GPTConfig, MiniGPT


def _device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(value)


def evaluate(model: MiniGPT, loader: DataLoader, device: torch.device, batches: int) -> float:
    model.eval()
    losses = []
    with torch.no_grad():
        for index, (inputs, targets) in enumerate(loader):
            if index >= batches:
                break
            logits = model(inputs.to(device))
            losses.append(nn.functional.cross_entropy(logits.flatten(0, 1), targets.to(device).flatten()).item())
    model.train()
    return sum(losses) / len(losses) if losses else float("inf")


def train(config_path: Path) -> Path:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    seed = config["training"]["seed"]
    random.seed(seed)
    torch.manual_seed(seed)

    data_config = config["data"]
    model_config = config["model"]
    train_data = CausalTextDataset(Path(data_config["train_path"]), Path(data_config["tokenizer_path"]), model_config["block_size"])
    val_data = CausalTextDataset(Path(data_config["val_path"]), Path(data_config["tokenizer_path"]), model_config["block_size"])
    loader_args = {"batch_size": data_config["batch_size"], "num_workers": data_config.get("num_workers", 0), "shuffle": True}
    train_loader = DataLoader(train_data, **loader_args)
    val_loader = DataLoader(val_data, **loader_args)

    gpt_config = GPTConfig(**{**model_config, "vocab_size": train_data.vocab_size})
    device = _device(config["training"].get("device", "auto"))
    model = MiniGPT(gpt_config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"],
    )
    checkpoint_dir = Path(config["training"]["checkpoint_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / "latest.pt"

    for epoch in range(config["training"]["epochs"]):
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            loss = nn.functional.cross_entropy(model(inputs).flatten(0, 1), targets.flatten())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        val_loss = evaluate(model, val_loader, device, config["training"]["eval_batches"])
        print(f"epoch={epoch + 1} train_loss={loss.item():.4f} val_loss={val_loss:.4f}")
        torch.save({"model": model.state_dict(), "config": gpt_config.__dict__, "val_loss": val_loss}, checkpoint_path)
    return checkpoint_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    args = parser.parse_args()
    print(f"Checkpoint guardado en {train(args.config)}")


if __name__ == "__main__":
    main()

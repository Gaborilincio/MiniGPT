"""Preentrenamiento desde cero del modelo v2 de ~98M de parámetros."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import ConcatDataset, DataLoader, Subset

try:
    from .memmap_dataset import MemmapTokenDataset
    from .model_factory import build_model, count_parameters
except ImportError:
    from memmap_dataset import MemmapTokenDataset
    from model_factory import build_model, count_parameters


def get_device(value: str) -> torch.device:
    if value == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("La configuración pide CUDA, pero torch.cuda.is_available() es False")
    return torch.device("cuda" if value == "cuda" else "cpu")


def make_scaler(enabled: bool):
    return torch.amp.GradScaler("cuda", enabled=enabled)


def evaluate(model, loader, device, amp_enabled, batches, return_details=False):
    model.eval()
    losses = []
    with torch.inference_mode():
        for index, (inputs, targets) in enumerate(loader):
            if index >= batches:
                break
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                _, loss = model(inputs.to(device), targets.to(device))
            losses.append(loss.item())
    model.train()
    details = {
        "loss": float(np.mean(losses)) if losses else float("inf"),
        "batch_losses": losses,
        "batch_count": len(losses),
    }
    if not losses:
        return details if return_details else float("inf")
    return details if return_details else details["loss"]


def representative_loader(dataset, batch_size, windows, num_workers, pin_memory):
    if not windows or windows >= len(dataset):
        indices = range(len(dataset))
    else:
        indices = np.linspace(0, len(dataset) - 1, windows, dtype=np.int64).tolist()
    return DataLoader(Subset(dataset, indices), batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)


def scheduled_learning_rate(training, relative_step):
    base = training["learning_rate"]
    warmup = training.get("warmup_steps", 0)
    decay_steps = max(training.get("decay_steps", 1), warmup + 1)
    if warmup and relative_step <= warmup:
        return base * relative_step / warmup
    progress = min(1.0, max(0.0, (relative_step - warmup) / (decay_steps - warmup)))
    return base * (training.get("min_lr_ratio", 0.1) + (1.0 - training.get("min_lr_ratio", 0.1)) * (1.0 - progress))


def save_checkpoint(path, model, optimizer, scaler, step, tokens, run_tokens, best_val, config):
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "step": step,
        "tokens_processed": tokens,
        "run_tokens_processed": run_tokens,
        "best_val_loss": best_val,
        "config": config,
        "python_rng": random.getstate(),
        "numpy_rng": np.random.get_state(),
        "torch_rng": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        payload["cuda_rng"] = torch.cuda.get_rng_state_all()
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def train(config_path: Path, steps_override: int | None = None, resume: bool = False, reset_optimizer: bool = False) -> Path:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    training = config["training"]
    data = config["data"]
    model_config = config["model"]
    seed = training["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = get_device(training.get("device", "cuda"))
    amp_enabled = bool(training.get("amp", True) and device.type == "cuda")

    train_paths = [Path(path) for path in (data["train_bins"] if "train_bins" in data else [data["train_bin"]])]
    val_paths = [Path(path) for path in (data["val_bins"] if "val_bins" in data else [data["val_bin"]])]
    train_parts = [MemmapTokenDataset(path, data["block_size"]) for path in train_paths]
    val_parts = [MemmapTokenDataset(path, data["block_size"]) for path in val_paths]
    train_data = train_parts[0] if len(train_parts) == 1 else ConcatDataset(train_parts)
    train_token_capacity = sum(len(part.tokens) for part in train_parts)
    train_loader = DataLoader(train_data, batch_size=data["batch_size"], shuffle=True, num_workers=data.get("num_workers", 0), pin_memory=amp_enabled)
    val_loaders = [representative_loader(part, data["batch_size"], data.get("eval_windows", training.get("eval_batches", 20)), data.get("num_workers", 0), amp_enabled) for part in val_parts]
    model = build_model(model_config).to(device)
    print(f"Parámetros entrenables: {count_parameters(model):,}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=training["learning_rate"], weight_decay=training["weight_decay"])
    scaler = make_scaler(amp_enabled)
    output_dir = Path(training["checkpoint_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = Path(training["log_path"])
    log_path.parent.mkdir(parents=True, exist_ok=True)
    start_step, tokens_processed, run_tokens_processed, best_val = 0, 0, 0, float("inf")

    if resume:
        checkpoint_path = Path(resume) if isinstance(resume, (str, Path)) else output_dir / "last.pt"
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"No existe {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if checkpoint["config"]["model"] != config["model"]:
            raise ValueError("La configuración del modelo no coincide con el checkpoint")
        model.load_state_dict(checkpoint["model"])
        if not reset_optimizer:
            optimizer.load_state_dict(checkpoint["optimizer"])
            scaler.load_state_dict(checkpoint["scaler"])
        start_step = checkpoint["step"]
        tokens_processed = checkpoint["tokens_processed"]
        run_tokens_processed = checkpoint.get("run_tokens_processed", 0)
        best_val = checkpoint["best_val_loss"]
        random.setstate(checkpoint["python_rng"])
        np.random.set_state(checkpoint["numpy_rng"])
        torch.set_rng_state(checkpoint["torch_rng"])
        if torch.cuda.is_available() and "cuda_rng" in checkpoint:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
        message = f"Reanudando en paso {start_step}, tokens={tokens_processed:,}"
        if reset_optimizer:
            message += "; optimizador/scaler reiniciados"
        print(message)

    total_steps = steps_override or training["steps"]
    accumulation = training["grad_accum_steps"]
    iterator = iter(train_loader)
    optimizer.zero_grad(set_to_none=True)
    model.train()
    started = time.perf_counter()
    last_log = started
    for step in range(start_step + 1, total_steps + 1):
        learning_rate = scheduled_learning_rate(training, step - start_step)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        loss_value = 0.0
        for _ in range(accumulation):
            try:
                inputs, targets = next(iterator)
            except StopIteration:
                iterator = iter(train_loader)
                inputs, targets = next(iterator)
            inputs, targets = inputs.to(device, non_blocking=amp_enabled), targets.to(device, non_blocking=amp_enabled)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                _, loss = model(inputs, targets)
                loss = loss / accumulation
            scaler.scale(loss).backward()
            loss_value += loss.item()
            tokens_processed += inputs.numel()
            run_tokens_processed += inputs.numel()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), training["grad_clip"])
        scaler.step(optimizer)
        scaler.update()
        now = time.perf_counter()
        if step == 1 or step % 25 == 0 or step == total_steps:
            tokens_per_second = tokens_processed / max(now - started, 1e-6)
            memory = torch.cuda.max_memory_allocated() / 1024**3 if device.type == "cuda" else 0.0
            print(f"Paso {step}/{total_steps} | loss={loss_value:.4f} | tokens/s={tokens_per_second:.1f} | GPU GiB={memory:.2f}")
        if step % training["eval_every"] == 0 or step == total_steps:
            validations = {
                name: evaluate(model, loader, device, amp_enabled, training["eval_batches"], return_details=True)
                for name, loader in zip(("web", "wikipedia") if len(val_loaders) == 2 else ("validation",), val_loaders)
            }
            val_loss = float(np.mean([result["loss"] for result in validations.values()]))
            validation = {"batch_losses": [loss for result in validations.values() for loss in result["batch_losses"]], "batch_count": sum(result["batch_count"] for result in validations.values())}
            elapsed = now - started
            metrics = {"step": step, "tokens_processed": tokens_processed, "run_tokens_processed": run_tokens_processed, "corpus_passes": run_tokens_processed / train_token_capacity, "train_loss": loss_value, "val_loss": val_loss, "val_losses": {name: result["loss"] for name, result in validations.items()}, "val_batch_losses": validation["batch_losses"], "val_batch_count": validation["batch_count"], "tokens_per_second": run_tokens_processed / max(elapsed, 1e-6), "learning_rate": learning_rate, "gpu_memory_gib": torch.cuda.max_memory_allocated() / 1024**3 if device.type == "cuda" else 0.0}
            with log_path.open("a", encoding="utf-8") as log:
                log.write(json.dumps(metrics) + "\n")
            print(f"Validación: loss={val_loss:.10f} separadas={metrics['val_losses']} batches={validation['batch_count']} lr={learning_rate:.8f}")
            if val_loss < best_val:
                best_val = val_loss
                save_checkpoint(output_dir / "best.pt", model, optimizer, scaler, step, tokens_processed, run_tokens_processed, best_val, config)
            save_checkpoint(output_dir / "last.pt", model, optimizer, scaler, step, tokens_processed, run_tokens_processed, best_val, config)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
    return output_dir / "last.pt"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/pretrain_100m.yaml"))
    parser.add_argument("--steps", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--reset-optimizer", action="store_true")
    args = parser.parse_args()
    if args.steps is not None and args.steps < 1:
        parser.error("--steps debe ser positivo")
    resume = args.resume_from if args.resume_from else args.resume
    print(f"Checkpoint final: {train(args.config, args.steps, resume, args.reset_optimizer)}")


if __name__ == "__main__":
    main()

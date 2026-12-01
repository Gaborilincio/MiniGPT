"""Genera texto a partir de una frase inicial."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml
from tokenizers import Tokenizer

try:
    from .model import GPTConfig, MiniGPT
except ImportError:  # Permite ejecutar `python src/generate.py` desde la raíz.
    from model import GPTConfig, MiniGPT


def generate(config_path: Path, prompt: str, checkpoint: Path | None = None) -> str:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    tokenizer = Tokenizer.from_file(config["data"]["tokenizer_path"])
    checkpoint = checkpoint or Path(config["training"]["checkpoint_dir"]) / "latest.pt"
    saved = torch.load(checkpoint, map_location="cpu")
    model = MiniGPT(GPTConfig(**saved["config"]))
    model.load_state_dict(saved["model"])
    model.eval()

    tokens = torch.tensor([tokenizer.encode(prompt).ids], dtype=torch.long)
    generation = config["generation"]
    with torch.no_grad():
        for _ in range(generation["max_new_tokens"]):
            context = tokens[:, -model.config.block_size :]
            logits = model(context)[:, -1, :] / max(generation["temperature"], 1e-5)
            top_k = min(generation["top_k"], logits.shape[-1])
            values, indices = torch.topk(logits, top_k)
            probabilities = torch.softmax(values, dim=-1)
            next_token = indices.gather(-1, torch.multinomial(probabilities, 1))
            tokens = torch.cat((tokens, next_token), dim=1)
    return tokenizer.decode(tokens[0].tolist())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--prompt", default="Había una vez")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs/samples.txt"))
    args = parser.parse_args()
    text = generate(args.config, args.prompt, args.checkpoint)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

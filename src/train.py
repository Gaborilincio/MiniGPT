import argparse
from itertools import islice
from pathlib import Path

import torch
from tokenizers import Tokenizer
from torch.utils.data import DataLoader

try:
    from .dataset import CuentosDataset
    from .model import MiniGPT
except ImportError:
    from dataset import CuentosDataset
    from model import MiniGPT

CONTEXTO = 512
CHECKPOINTS = Path("checkpoints/v2_contexto512")


def evaluar(modelo, cargador, dispositivo, usar_amp):
    modelo.eval()
    perdidas = []

    with torch.no_grad():
        for x, y in islice(cargador, 20):
            x = x.to(dispositivo, non_blocking=usar_amp)
            y = y.to(dispositivo, non_blocking=usar_amp)

            with torch.autocast("cuda", enabled=usar_amp):
                _, loss = modelo(x, y)

            perdidas.append(loss.item())

    modelo.train()
    return sum(perdidas) / len(perdidas)


def guardar(ruta, modelo, optimizador, escalador, paso, mejor_val, vocab_size):
    checkpoint = {
        "modelo": modelo.state_dict(),
        "optimizador": optimizador.state_dict(),
        "escalador": escalador.state_dict(),
        "paso": paso,
        "mejor_val": mejor_val,
        "vocab_size": vocab_size,
        "contexto": CONTEXTO,
    }

    temporal = ruta.with_suffix(".tmp")
    torch.save(checkpoint, temporal)
    temporal.replace(ruta)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if args.steps < 1 or args.batch_size < 1 or args.eval_every < 1:
        parser.error("steps, batch-size y eval-every deben ser mayores que cero")

    CHECKPOINTS.mkdir(parents=True, exist_ok=True)

    usar_amp = torch.cuda.is_available()
    dispositivo = torch.device("cuda" if usar_amp else "cpu")
    print(f"Dispositivo: {dispositivo}")

    tokenizer = Tokenizer.from_file("tokenizer/tokenizer.json")
    vocab_size = tokenizer.get_vocab_size()

    train_data = CuentosDataset("data/processed/train.jsonl", CONTEXTO)
    val_data = CuentosDataset("data/processed/val.jsonl", CONTEXTO)

    if len(train_data) == 0 or len(val_data) == 0:
        raise ValueError("No hay suficientes tokens para crear secuencias")

    print(f"Secuencias: entrenamiento={len(train_data)}, validación={len(val_data)}")

    train_loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=usar_amp,
    )
    val_loader = DataLoader(
        val_data,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=usar_amp,
    )

    modelo = MiniGPT(vocab_size=vocab_size, contexto=CONTEXTO).to(dispositivo)
    optimizador = torch.optim.AdamW(
        modelo.parameters(),
        lr=3e-4,
        weight_decay=0.1,
    )
    escalador = torch.amp.GradScaler("cuda", enabled=usar_amp)

    paso_inicial = 0
    mejor_val = float("inf")

    if args.resume:
        ruta = CHECKPOINTS / "last.pt"
        if not ruta.exists():
            raise FileNotFoundError(f"No existe {ruta} para reanudar")

        checkpoint = torch.load(ruta, map_location="cpu", weights_only=True)

        if checkpoint["vocab_size"] != vocab_size:
            raise ValueError("El vocabulario cambió desde el checkpoint")

        modelo.load_state_dict(checkpoint["modelo"])
        optimizador.load_state_dict(checkpoint["optimizador"])
        escalador.load_state_dict(checkpoint["escalador"])
        paso_inicial = checkpoint["paso"]
        mejor_val = checkpoint["mejor_val"]
        print(f"Reanudando desde el paso {paso_inicial}")

    modelo.train()
    iterador = iter(train_loader)

    for paso in range(paso_inicial + 1, args.steps + 1):
        try:
            x, y = next(iterador)
        except StopIteration:
            iterador = iter(train_loader)
            x, y = next(iterador)

        x = x.to(dispositivo, non_blocking=usar_amp)
        y = y.to(dispositivo, non_blocking=usar_amp)

        optimizador.zero_grad(set_to_none=True)

        with torch.autocast("cuda", enabled=usar_amp):
            _, loss = modelo(x, y)

        escalador.scale(loss).backward()
        escalador.unscale_(optimizador)
        torch.nn.utils.clip_grad_norm_(modelo.parameters(), max_norm=1.0)
        escalador.step(optimizador)
        escalador.update()

        if paso == 1 or paso % 25 == 0:
            print(f"Paso {paso}/{args.steps} | train loss: {loss.item():.4f}")

        if paso % args.eval_every == 0 or paso == args.steps:
            val_loss = evaluar(modelo, val_loader, dispositivo, usar_amp)
            print(f"Paso {paso} | val loss: {val_loss:.4f}")

            if val_loss < mejor_val:
                mejor_val = val_loss
                guardar(
                    CHECKPOINTS / "best.pt",
                    modelo,
                    optimizador,
                    escalador,
                    paso,
                    mejor_val,
                    vocab_size,
                )
                print(f"Guardado: {CHECKPOINTS / 'best.pt'}")

            guardar(
                CHECKPOINTS / "last.pt",
                modelo,
                optimizador,
                escalador,
                paso,
                mejor_val,
                vocab_size,
            )

    print("Entrenamiento terminado.")


if __name__ == "__main__":
    main()

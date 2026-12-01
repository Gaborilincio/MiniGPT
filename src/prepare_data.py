import json
from pathlib import Path

from datasets import load_dataset

DATASET = "igorshilov/tinystories_spanish"
DESTINO = Path("data/processed")
DESTINO.mkdir(parents=True, exist_ok=True)


def guardar_cuentos(split: str, cantidad: int, archivo: str) -> None:
    datos = load_dataset(DATASET, split=split, streaming=True)
    guardados = 0

    with (DESTINO / archivo).open("w", encoding="utf-8") as salida:
        for registro in datos:
            cuento = registro["text_es"].strip()
            if not cuento:
                continue

            salida.write(json.dumps({"text": cuento}, ensure_ascii=False) + "\n")
            guardados += 1

            if guardados >= cantidad:
                break

    print(f"{archivo}: {guardados} cuentos guardados")


guardar_cuentos("train", 30_000, "train.jsonl")
guardar_cuentos("validation", 1_000, "val.jsonl")

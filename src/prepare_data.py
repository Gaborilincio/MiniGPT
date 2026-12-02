import json
from pathlib import Path

from datasets import load_dataset

DATASET = "igorshilov/tinystories_spanish"
DESTINO = Path("data/processed")


def guardar_cuentos(split: str, cantidad: int, archivo: str) -> None:
    destino = DESTINO / archivo
    if destino.exists():
        raise FileExistsError(f"Ya existe {destino}; no se sobrescribe")
    DESTINO.mkdir(parents=True, exist_ok=True)
    datos = load_dataset(DATASET, split=split, streaming=True)
    guardados = 0

    with destino.open("w", encoding="utf-8") as salida:
        for registro in datos:
            cuento = registro["text_es"].strip()
            if not cuento:
                continue

            salida.write(json.dumps({"text": cuento}, ensure_ascii=False) + "\n")
            guardados += 1

            if guardados >= cantidad:
                break

    print(f"{archivo}: {guardados} cuentos guardados")


def main() -> None:
    guardar_cuentos("train", 30_000, "train.jsonl")
    guardar_cuentos("validation", 1_000, "val.jsonl")


if __name__ == "__main__":
    main()

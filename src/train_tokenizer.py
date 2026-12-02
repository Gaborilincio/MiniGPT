import json
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

TRAIN_PATH = Path("data/processed/train.jsonl")
OUTPUT_PATH = Path("tokenizer/tokenizer.json")


def leer_cuentos():
    with TRAIN_PATH.open(encoding="utf-8") as archivo:
        for linea in archivo:
            cuento = json.loads(linea)["text"]
            yield cuento + "<|endoftext|>"


def main() -> None:
    if OUTPUT_PATH.exists():
        raise FileExistsError(f"Ya existe {OUTPUT_PATH}; no se sobrescribe")

    tokenizer = Tokenizer(models.BPE(unk_token="<|unk|>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=8192,
        min_frequency=2,
        special_tokens=["<|unk|>", "<|endoftext|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )

    tokenizer.train_from_iterator(leer_cuentos(), trainer=trainer)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(OUTPUT_PATH))

    ejemplo = "Había una vez un pequeño robot."
    ids = tokenizer.encode(ejemplo).ids
    print("Vocabulario:", tokenizer.get_vocab_size())
    print("Texto:", ejemplo)
    print("Tokens numéricos:", ids)
    print("Reconstruido:", tokenizer.decode(ids))
    print("Guardado en:", OUTPUT_PATH)


if __name__ == "__main__":
    main()

# mini-gpt-es

Mini GPT educativo para generar cuentos cortos en español a partir de una
muestra de TinyStories. El proyecto separa los datos originales de los datos
procesados, el tokenizador, los checkpoints y las muestras generadas.

## Instalación

Requiere Python 3.10 o superior.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Coloca la muestra original en `data/raw/` sin modificarla. Se aceptan archivos
de texto, JSON o JSONL; para JSON/JSONL el campo recomendado es `text`.

## Flujo de uso

Ejecuta los comandos desde la raíz del proyecto:

```bash
python src/prepare_data.py --input-dir data/raw --output-dir data/processed
python src/train_tokenizer.py --data-dir data/processed --output tokenizer/tokenizer.json
python src/train.py --config config.yaml
python src/generate.py --config config.yaml --prompt "Había una vez"
```

Los cuentos limpios quedan en `data/processed/train.txt` y `val.txt`, los
pesos en `checkpoints/` y las muestras en `outputs/samples.txt`.

## Línea conversacional v2 (desde cero)

La línea nueva es paralela a la de cuentos y no sobrescribe sus checkpoints ni
su tokenizer. Usa `configs/pretrain_100m.yaml`: 12 capas, dimensión 768, 12
cabezas, contexto 512 y vocabulario BPE objetivo de 16.384 tokens. La
arquitectura tiene 98.032.128 parámetros entrenables.

```powershell
# 1. Revisar ejemplos antes de descargar la muestra
python src/prepare_pretraining_data.py sample --limit 5

# 2. Guardar una muestra; no carga todos los documentos en RAM
python src/prepare_pretraining_data.py write --limit 10000
python src/train_tokenizer_v2.py
python src/tokenize_corpus.py --input data/pretraining/fineweb2_train.jsonl --output data/pretraining/train.bin
python src/tokenize_corpus.py --input data/pretraining/fineweb2_val.jsonl --output data/pretraining/val.bin
python src/convert_pretrain_checkpoint.py  # después de crear last.pt

# 3. Smoke test y benchmark de 100 pasos (no inicia una corrida larga)
python src/pretrain.py --config configs/pretrain_100m.yaml --steps 2
python src/pretrain.py --config configs/pretrain_100m.yaml --steps 100

# 4. Preparar y revisar el dataset conversacional
python src/prepare_sft_data.py --limit-per-split 1000 --preview 3

# 5. Ajuste supervisado sobre un checkpoint preentrenado elegido
python src/sft_train.py --config configs/sft_100m.yaml --pretrained checkpoints/pretrain_100m/best.pt --steps 2
python src/sft_train.py --config configs/sft_100m.yaml --pretrained checkpoints/pretrain_100m/best.pt

# 6. Evaluación y chat
python src/evaluate_chat.py --checkpoint checkpoints/sft_100m/best.pt --output outputs/eval_sft.jsonl
python src/chat.py --checkpoint checkpoints/sft_100m/best.pt

# Generar desde el checkpoint preentrenado convertido
python src/generate.py --checkpoint checkpoints/pretrain_100m/inference.pt --prompt "La inteligencia artificial" --tokens 80 --temperature 0.8 --top-k 40
```

El benchmark de 100 pasos debe usarse para decidir el número de tokens y pasos
de una corrida larga. El código registra pérdida, tokens procesados, tokens/s y
memoria GPU en `outputs/*_metrics.jsonl`; `last.pt` permite reanudar con
`--resume`. La pérdida no es una prueba de inteligencia general.

La procedencia, licencia y limitaciones de los datasets están en
[`DATASETS.md`](DATASETS.md).

## Siguiente corrida preparada, no iniciada

La preparación paralela está documentada en
[`docs/pretrain_100m_next.md`](docs/pretrain_100m_next.md). Para ejecutarla
cuando decidas hacerlo:

```powershell
python src/prepare_pretraining_next.py --target-tokens 100000000
python src/tokenize_corpus.py --input data/pretraining_next/train.jsonl --output data/pretraining_next/train.bin
python src/tokenize_corpus.py --input data/pretraining_next/val.jsonl --output data/pretraining_next/val.bin
python src/pretrain.py --config configs/pretrain_100m_continue.yaml --steps 9854 --resume-from checkpoints/pretrain_100m/best.pt
```

El último comando no se ha ejecutado. Los nuevos checkpoints no utilizan ni
sobrescriben `checkpoints/pretrain_100m/last.pt`, `best.pt` ni sus archivos de
inferencia.

## Corpus limpio preparado

La copia limpia de alta confianza se crea sin tocar `data/pretraining_next`:

```powershell
python src/create_clean_pretraining.py
python src/tokenize_corpus.py --input data/pretraining_next_clean/train.jsonl --output data/pretraining_next_clean/train.bin --tokenizer tokenizer/tokenizer_v2.json
python src/tokenize_corpus.py --input data/pretraining_next_clean/val.jsonl --output data/pretraining_next_clean/val.bin --tokenizer tokenizer/tokenizer_v2.json
```

La ejecución actual produjo 130.819 documentos y 98.204.603 tokens de train;
la validación se copió sin cambios y contiene 2.250.222 tokens. Todavía no se
ha iniciado entrenamiento con esta copia.

## Wikipedia en español por streaming

El dump español se puede procesar sin guardar el XML/BZ2 original. El parser
lee la URL comprimida página a página, limpia wikitexto y conserva solo los
binarios tokenizados:

```powershell
# Prueba pequeña: no escribe el dump ni archivos del corpus
python src/prepare_wikipedia_es_stream.py --preview 3

# Procesamiento completo: objetivo inicial de 100M tokens
python src/prepare_wikipedia_es_stream.py `
  --target-train-tokens 100000000 `
  --output-dir data/wikipedia_es_stream `
  --tokenizer tokenizer/tokenizer_v2.json
```

La ejecución completa conserva aproximadamente 400 MB por cada 100M tokens en
`uint32`, más estadísticas y metadatos; el dump original de varios GB no se
guarda localmente. Este paso no inicia entrenamiento.

La auditoría y línea base de Wikipedia están en
[`docs/wikipedia_mix_audit.md`](docs/wikipedia_mix_audit.md). La configuración
preparada para mezclar Wikipedia y web, sin iniciar entrenamiento, es
`configs/pretrain_100m_mix.yaml`.

Cuando decidas iniciarlo, la continuación prevista sería:

```powershell
python src/pretrain.py `
  --config configs/pretrain_100m_mix.yaml `
  --steps 19854 `
  --resume-from checkpoints/pretrain_100m_continue/best.pt
```

Este comando no se ha ejecutado.

Para continuar en **FP32 puro** durante 5.000 pasos nuevos desde el mejor
checkpoint mixto:

```powershell
python src/pretrain.py `
  --config configs/pretrain_100m_mix_fp32.yaml `
  --steps 15250 `
  --resume-from checkpoints/pretrain_100m_mix/best.pt `
  --reset-optimizer
```

`--reset-optimizer` conserva los pesos, pero descarta el optimizador y el
GradScaler inválido de la corrida anterior. Los nuevos checkpoints se guardan
en `checkpoints/pretrain_100m_mix_fp32/`.

## Resultados

El tamaño del modelo, el vocabulario, las secuencias y los parámetros de
entrenamiento se controlan desde `config.yaml`. Los valores iniciales son
pequeños para poder probar el flujo en CPU; no representan un modelo listo
para producción.

## Estructura

- `data/raw/`: fuente original, solo lectura para este proyecto.
- `data/processed/`: cuentos separados en entrenamiento y validación.
- `tokenizer/`: tokenizador BPE entrenado.
- `src/`: preparación, dataset, modelo, entrenamiento y generación.
- `checkpoints/`: pesos guardados durante el entrenamiento.
- `outputs/`: texto generado para comparar avances.

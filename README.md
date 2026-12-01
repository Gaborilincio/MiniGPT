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

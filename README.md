# mini-gpt-es

Modelo de experimentación e integración: un LLM implementado desde cero
(arquitectura, tokenizer, preentrenamiento, SFT e inferencia) para estudiar el
comportamiento real de un modelo de 98M de parámetros en hardware de consumo.

**No es un asistente.** Escribe español con formato de diálogo, pero no responde
preguntas de conocimiento ni mantiene el contexto de forma fiable. El objetivo
del proyecto es la implementación y la medición, no el producto.

- Arquitectura, bucle de entrenamiento, dataset y evaluación: código propio.
- `datasets` y `tokenizers`: solo descarga y tokenización de corpus.
- Sin pesos preentrenados, sin Llama, sin Ollama, sin APIs externas.

## El modelo

| Componente | Valor |
|---|---|
| Parámetros entrenables | 98.032.128 |
| Capas / dimensión / cabezas | 12 / 768 / 12 |
| Contexto | 512 tokens |
| Vocabulario | 16.384 (BPE propio) |
| Embeddings | atados (`token_embedding` = `salida`) |
| Precisión | FP32 |

El `state_dict` suma 110.615.040 tensores porque cuenta dos veces la matriz de
embeddings atada; la diferencia es exactamente 16.384 × 768.

## Datos

| Corpus | Uso | Tokens | Licencia |
|---|---|---|---|
| FineWeb2 `spa_Latn` | preentrenamiento web | 98.204.603 | ODC-By |
| Wikipedia es (dump) | preentrenamiento enciclopédico | 100.006.252 | CC BY-SA 3.0 / GFDL |
| OpenAssistant `oasst1` (es) | SFT conversacional | 4.715 conversaciones | Apache 2.0 |

Total único de preentrenamiento: **198.210.855 tokens**. Procedencia, filtros y
limitaciones en [`DATASETS.md`](DATASETS.md).

## Entrenamiento

Preentrenamiento mixto, 15.250 pasos, FP32:

```text
16.384 tokens/paso   (batch 2 × acumulación 16 × contexto 512)
249.856.000 tokens procesados (1,26 pasadas sobre el corpus)
22.497 tokens/s · ~3 h · 2,3 GiB de VRAM
lr 1e-4 con warmup 200 y decay 5.000 · weight decay 0,1
val 3,529  (web 3,857 · Wikipedia 3,202)
```

SFT sobre ese checkpoint, 400 pasos, FP32:

```text
4.268 ejemplos de train y 244 de validación (tras recortar a 512 tokens)
batch efectivo 32 · lr 2e-5 · val 3,26 → 2,85
```

## Resultados

| Caso | Resultado |
|---|---|
| «Hola» | «Hola, ¿en qué puedo ayudarte?» |
| Instrucción simple | formato correcto, contenido pobre |
| Pregunta factual | falla (capital de Francia) |
| Seguimiento de contexto | falla (no recuerda el color) |
| Respuestas largas | repite y alucina con seguridad |

La pérdida baja no es evidencia de inteligencia: mide ajuste al corpus. La
batería de evaluación son cinco prompts, no un benchmark. Transcripciones
completas, sin editar, en [`docs/salidas_reales.md`](docs/salidas_reales.md).

## Por qué no es un asistente

La regla de Chinchilla pide ~20 tokens por parámetro: para 98M, unos 2.000M de
tokens. Se entrenaron 250M, un 12 % de esa referencia. Con ese presupuesto se
aprende ortografía, gramática y estilo; no hechos ni razonamiento.

Además: contexto de 512 tokens, corpus web de 98M (una porción mínima del
español disponible) y Wikipedia sesgada al inicio del dump, no una muestra
aleatoria.

## Bugs silenciosos corregidos

Cada uno hacía bajar la pérdida sin que el modelo aprendiera:

- `GradScaler` en FP16 congeló los pesos (el paso quedó clavado en 10080).
- Etiquetas SFT desfasadas un token: pérdida 0,0005 y generación degenerada.
- `<|eot|>` incluido en el prompt de generación: el modelo continuaba después
  del cierre del turno.
- Gradientes limpiados una vez por corrida en vez de por paso.
- Split de deduplicación con fugas entre train y validación.

## Reproducir

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# Datos de SFT (descarga y filtros)
python src/prepare_oasst1_es.py

# SFT desde el checkpoint base
python src/sft_train.py `
  --config configs/sft_oasst1_es.yaml `
  --pretrained checkpoints/pretrain_100m_mix_fp32/best_inference.pt

# Evaluación y chat
python src/evaluate_chat.py `
  --checkpoint checkpoints/sft_oasst1_es/best.pt `
  --config configs/sft_oasst1_es.yaml `
  --output outputs/eval_sft_oasst1_es.jsonl
python src/chat.py --checkpoint checkpoints/sft_oasst1_es/best.pt --config configs/sft_oasst1_es.yaml

# Pruebas
python -m unittest discover -s tests -q
```

Pipeline de preentrenamiento completo: `prepare_pretraining_next.py` →
`create_clean_pretraining.py` → `tokenize_corpus.py` → `prepare_wikipedia_es_stream.py`
→ `pretrain.py` con `configs/pretrain_100m_mix_fp32.yaml`. Detalle en
[`docs/pretrain_100m_next.md`](docs/pretrain_100m_next.md) y
[`docs/wikipedia_mix_audit.md`](docs/wikipedia_mix_audit.md).

## Estructura

```text
src/            preparación, modelo, preentrenamiento, SFT, inferencia
configs/        configuraciones activas (`configs/archive/`: corridas descartadas)
tests/          pruebas unitarias del pipeline
docs/           auditorías y resultados
tokenizer/      tokenizer v2 (generado por train_tokenizer_v2.py; no versionado)
data/           corpus (no versionado)
checkpoints/    pesos (no versionado)
outputs/        métricas y evaluaciones (no versionado)
```

`data/`, `checkpoints/`, `outputs/` y los tokenizers están en `.gitignore`: el
repositorio contiene el código y la documentación, no los artefactos.

## Línea legacy

La primera versión generaba cuentos cortos con un modelo pequeño entrenado sobre
TinyStories. Sus checkpoints y su tokenizer siguen siendo compatibles con
`generate.py` y su propia configuración; la línea v2 no los sobrescribe.

## Documentación

- [`DATASETS.md`](DATASETS.md): procedencia, licencias y filtros.
- [`docs/salidas_reales.md`](docs/salidas_reales.md): transcripciones del modelo
  base y del SFT, sin editar.
- [`docs/sft_oasst1_es.md`](docs/sft_oasst1_es.md): resultados del SFT y
  experimentos descartados.
- [`docs/pretrain_100m_next.md`](docs/pretrain_100m_next.md): corpus limpio.
- [`docs/wikipedia_mix_audit.md`](docs/wikipedia_mix_audit.md): sesgo y solape
  de Wikipedia.

## Siguiente paso, si se escala

1-2B de tokens únicos de preentrenamiento (~12-25 h a la velocidad medida) y
repetir el SFT. Eso da un generador de texto pequeño decente; sigue sin ser un
asistente. No se ha ejecutado.

# Siguiente corrida de preentrenamiento

Esta corrida queda preparada pero **no iniciada**.

## Punto de partida

- Pesos: `checkpoints/pretrain_100m/best.pt`, paso 3.750.
- Val loss: `4.5339285135269165`.
- Arquitectura: 12 capas, dimensión 768, 12 cabezas, contexto 512.
- Tokenizer: `tokenizer/tokenizer_v2.json`, vocabulario 16.384.
- Checkpoints nuevos: `checkpoints/pretrain_100m_continue/`.

El tokenizer no se reentrena. El corpus nuevo se tokeniza con el mismo archivo
para que los pesos sean compatibles.

## Datos

`src/prepare_pretraining_next.py` usa FineWeb2 `spa_Latn` en streaming y:

- elimina documentos cortos, HTML, avisos de cookies/privacidad, JavaScript,
  listados rotos y texto con repetición extrema;
- elimina duplicados exactos por SHA-256;
- separa validación por hash estable, antes de entrenar;
- cuenta tokens de documentos únicos sin mantenerlos todos en RAM;
- guarda `stats.json` y `preview.jsonl` con ejemplos inspeccionables.

El objetivo de `100.000.000` se refiere a tokens producidos por documentos
únicos de entrenamiento, no a 100 millones de IDs de vocabulario distintos.

## Validación y LR

La validación de esta corrida toma 256 ventanas distribuidas uniformemente por
todo `val.bin`, no solo el inicio. El log guarda la pérdida global y la pérdida
de cada batch para detectar valores repetidos o evaluaciones vacías.

La continuación usa:

- `learning_rate` base: `1e-4`;
- warmup relativo de 200 pasos;
- reducción lineal hasta el 10% del LR base;
- gradient accumulation 16;
- `best.pt` y `last.pt` en una carpeta nueva.

El LR se registra en cada evaluación y `tokens_processed` permite calcular
vueltas al corpus de la nueva corrida mediante `run_tokens_processed /
train_tokens`; el contador histórico queda separado.

## Recuento de parámetros

El modelo tiene 98.032.128 parámetros entrenables porque los pesos de entrada y
salida están compartidos. `state_dict()` conserva dos claves para ese mismo
tensor (`token_embedding.weight` y `salida.weight`), por lo que suma
110.615.040 valores: la diferencia es `16.384 × 768 = 12.582.912`.

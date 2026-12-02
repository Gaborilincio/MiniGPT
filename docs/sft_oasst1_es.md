# SFT conversacional con OpenAssistant/oasst1 (español)

## Configuración

- Base: `checkpoints/pretrain_100m_mix_fp32/best_inference.pt` (paso 15250, val 3.52938).
- Datos: `data/sft_oasst1_es/` (4.268 train y 244 validación tras el recorte a 512 tokens).
- Config: `configs/sft_oasst1_es.yaml`; 400 pasos, lr 2e-5, batch efectivo 32, FP32.
- Salida: `checkpoints/sft_oasst1_es/best.pt` (paso 400, val 2.8475).
- Log: `outputs/sft_oasst1_es_metrics.jsonl`.

## Pérdida

De 3.26 (paso 25) a 2.8475 (paso 400), sin subida de validación. La pérdida baja
no demuestra inteligencia general; mide ajuste al formato y estilo del corpus.

## Qué mejora

- Responde en español con formato de diálogo y se detiene al terminar el turno.
- Saludos y peticiones simples: «Hola» → «Hola, ¿en qué puedo ayudarte?».
- Ya no reproduce plantillas editoriales del corpus anterior.

## Qué no funciona

- Conocimiento factual: «¿Cuál es la capital de Francia?» no la acierta.
- Seguimiento de contexto: no recuerda el color indicado dos turnos antes.
- Repetición en respuestas largas y respuestas inventadas con seguridad.

## Experimentos descartados

- `checkpoints/sft_100m_real_fp32/`: máscara de etiquetas desalineada (token actual
  en vez del siguiente). Generación degenerada.
- `checkpoints/sft_100m_real_fp32_fixed/` y `checkpoints/sft_100m_diverse_fp32/`:
  el corpus `SFT-General-Spanish-50K` es una plantilla con palabras intercambiadas;
  el modelo aprende a rellenarla. La validación baja no era evidencia de calidad.
- `checkpoints/sft_100m_diverse_v3/`: split correcto por plantillas, pero el corpus
  sigue siendo el mismo. Reproduce la plantilla y falla fuera de distribución.

## Límite real

El modelo tiene 98M parámetros y ~250M tokens de preentrenamiento. El SFT arregla
el formato conversacional, no aporta conocimiento que la base no tenga. Mejorar
las respuestas factuales requiere más y mejores datos de preentrenamiento, no más
pasos de SFT sobre este modelo.

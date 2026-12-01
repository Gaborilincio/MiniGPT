# Plan de implementación: mini-gpt-es

## Resumen

Construir la base ejecutable de un mini GPT en Python, manteniendo los datos
crudos separados de los artefactos generados y centralizando la configuración.

## Decisiones de arquitectura

- PyTorch para el modelo y el entrenamiento.
- `tokenizers` para entrenar y guardar un BPE en `tokenizer/tokenizer.json`.
- YAML para configuración; los scripts reciben rutas/configuración mediante CLI
  y no ejecutan trabajo al importarse.
- Modelo causal pequeño con embeddings, bloques Transformer y una cabeza de
  vocabulario.
- Datos procesados en archivos de texto separados para train/val.

## Tareas

### Fase 1: Fundación

- [ ] Tarea 1: Crear estructura, documentación, dependencias y configuración.
- [ ] Tarea 2: Implementar preparación de datos y entrenamiento del tokenizador.

### Checkpoint: Fundación

- [ ] La estructura coincide con la especificación.
- [ ] Los módulos compilan y sus CLI muestran ayuda.

### Fase 2: Datos y modelo

- [ ] Tarea 3: Implementar dataset causal y arquitectura del mini GPT.
- [ ] Tarea 4: Implementar entrenamiento, validación y guardado de checkpoints.

### Checkpoint: Flujo de entrenamiento

- [ ] Prueba sintética de dataset, forward y un paso de entrenamiento pasa.

### Fase 3: Generación y cierre

- [ ] Tarea 5: Implementar generación y escritura de muestras.
- [ ] Tarea 6: Verificar el flujo completo con datos sintéticos y actualizar resultados/documentación.

### Checkpoint: Completo

- [ ] Todos los criterios de aceptación de `SPEC.md` se cumplen.
- [ ] No se modifican datos crudos.

## Riesgos y mitigaciones

| Riesgo | Impacto | Mitigación |
|---|---|---|
| Formato de TinyStories no definido | Medio | Aceptar JSONL, JSON y texto plano con extracción conservadora. |
| Entrenamiento pesado en CPU | Medio | Valores pequeños por defecto y prueba sintética corta. |
| Dependencias opcionales ausentes | Medio | Validar errores en CLI con mensajes claros. |

## Preguntas abiertas

- La fuente exacta de los cuentos se mantiene pendiente y no bloquea la
  estructura inicial.

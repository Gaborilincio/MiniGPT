# Tareas: mini-gpt-es

- [x] Tarea 1: Crear estructura, documentación, dependencias y configuración.
  - Aceptación: existen los archivos y carpetas solicitados; README, requirements y config son utilizables.
  - Verificación: inspección de estructura y parseo de YAML.
  - Archivos: README.md, requirements.txt, config.yaml, carpetas de datos/artefactos.

- [x] Tarea 2: Implementar preparación de datos y entrenamiento del tokenizador.
  - Aceptación: CLI produce train/val sin tocar raw y guarda un tokenizer BPE.
  - Verificación: prueba con corpus sintético.
  - Archivos: src/prepare_data.py, src/train_tokenizer.py.

- [x] Tarea 3: Implementar dataset causal y arquitectura del mini GPT.
  - Aceptación: dataset devuelve pares entrada/objetivo y el modelo produce logits con forma correcta.
  - Verificación: prueba sintética de importación y forward.
  - Archivos: src/dataset.py, src/model.py.

- [x] Tarea 4: Implementar entrenamiento, validación y checkpoints.
  - Aceptación: un entrenamiento mínimo calcula pérdida, valida y guarda pesos.
  - Verificación: ejecución con corpus sintético.
  - Archivos: src/train.py.

- [x] Tarea 5: Implementar generación y muestras.
  - Aceptación: una frase inicial produce texto y se puede guardar en outputs/samples.txt.
  - Verificación: generación con checkpoint sintético.
  - Archivos: src/generate.py.

- [x] Tarea 6: Verificación final y documentación.
  - Aceptación: módulos importan sin efectos secundarios y el flujo documentado es coherente.
  - Verificación: compilación Python y prueba mínima end-to-end.
  - Archivos: README.md, outputs/samples.txt si corresponde.

## Checkpoints

- [x] Fundación verificada después de Tareas 1-2.
- [x] Módulos y CLI verificados por compilación después de Tareas 3-5.
- [ ] Flujo completo ejecutado con dependencias instaladas.

# Tareas: mini-gpt-es

- [ ] Tarea 1: Crear estructura, documentación, dependencias y configuración.
  - Aceptación: existen los archivos y carpetas solicitados; README, requirements y config son utilizables.
  - Verificación: inspección de estructura y parseo de YAML.
  - Archivos: README.md, requirements.txt, config.yaml, carpetas de datos/artefactos.

- [ ] Tarea 2: Implementar preparación de datos y entrenamiento del tokenizador.
  - Aceptación: CLI produce train/val sin tocar raw y guarda un tokenizer BPE.
  - Verificación: prueba con corpus sintético.
  - Archivos: src/prepare_data.py, src/train_tokenizer.py.

- [ ] Tarea 3: Implementar dataset causal y arquitectura del mini GPT.
  - Aceptación: dataset devuelve pares entrada/objetivo y el modelo produce logits con forma correcta.
  - Verificación: prueba sintética de importación y forward.
  - Archivos: src/dataset.py, src/model.py.

- [ ] Tarea 4: Implementar entrenamiento, validación y checkpoints.
  - Aceptación: un entrenamiento mínimo calcula pérdida, valida y guarda pesos.
  - Verificación: ejecución con corpus sintético.
  - Archivos: src/train.py.

- [ ] Tarea 5: Implementar generación y muestras.
  - Aceptación: una frase inicial produce texto y se puede guardar en outputs/samples.txt.
  - Verificación: generación con checkpoint sintético.
  - Archivos: src/generate.py.

- [ ] Tarea 6: Verificación final y documentación.
  - Aceptación: módulos importan sin efectos secundarios y el flujo documentado es coherente.
  - Verificación: compilación Python y prueba mínima end-to-end.
  - Archivos: README.md, outputs/samples.txt si corresponde.

## Checkpoints

- [ ] Fundación verificada después de Tareas 1-2.
- [ ] Flujo de entrenamiento verificado después de Tareas 3-4.
- [ ] Flujo completo verificado después de Tareas 5-6.

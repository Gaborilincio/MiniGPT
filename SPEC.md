# Especificación: mini-gpt-es

## Objetivo

Crear la estructura inicial de un mini GPT en Python para trabajar con cuentos
en español: preparar datos, entrenar un tokenizador BPE, entrenar/validar un
modelo pequeño y generar muestras de texto.

## Alcance de esta primera versión

- Crear la estructura de carpetas y archivos solicitada.
- Documentar en `README.md` el objetivo, instalación y resultados.
- Dejar `data/raw/` reservado para la muestra original de TinyStories, sin
  modificarla.
- Dejar `data/processed/`, `checkpoints/` y `outputs/` preparados para los
  artefactos generados.
- Implementar los seis scripts de `src/` con una interfaz CLI sencilla.

## Supuestos

1. El proyecto usará Python 3.10 o superior.
2. El entrenamiento usará PyTorch y el tokenizador BPE de Hugging Face
   `tokenizers`.
3. `data/raw/` será provisto por el usuario; no se descarga ni se incluye el
   dataset en el repositorio.
4. Los valores concretos de arquitectura y entrenamiento vivirán en
   `config.yaml` y tendrán valores pequeños por defecto para ejecución local.
5. Los archivos binarios grandes (`tokenizer.json`, checkpoints y datasets)
   no se generan como parte de esta inicialización.

## Estructura

```text
mini-gpt-es/
├── README.md
├── requirements.txt
├── config.yaml
├── data/raw/
├── data/processed/
├── tokenizer/tokenizer.json
├── src/
│   ├── prepare_data.py
│   ├── train_tokenizer.py
│   ├── dataset.py
│   ├── model.py
│   ├── train.py
│   └── generate.py
├── checkpoints/
└── outputs/samples.txt
```

## Criterios de aceptación

- Las carpetas solicitadas existen y los archivos indicados están creados.
- `README.md` explica instalación, flujo de uso y dónde se guardan los
  resultados.
- `config.yaml` contiene parámetros separados para modelo, datos y
  entrenamiento.
- Los scripts pueden importarse sin ejecutar entrenamiento automáticamente.
- El flujo documentado permite preparar datos, entrenar tokenizador, entrenar
  el modelo y generar una muestra.
- Los artefactos generados quedan fuera del código fuente y no se sobrescriben
  datos crudos.

## Verificación

- Comprobar la estructura de archivos.
- Ejecutar una comprobación de sintaxis/importación de los módulos.
- Ejecutar una prueba mínima con datos sintéticos para validar dataset,
  forward del modelo y generación.

## Fuera de alcance

- Descargar o redistribuir TinyStories.
- Entrenar el modelo con un dataset real durante esta inicialización.
- Interfaz web, API, GPU distribuida o seguimiento avanzado de experimentos.

## Preguntas abiertas

- ¿Qué fuente/formato exacto tendrá la muestra de TinyStories en español?
- ¿Qué tamaño máximo de modelo y presupuesto de entrenamiento se desea?

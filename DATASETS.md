# Procedencia y revisión de datos

## Preentrenamiento: FineWeb2

- Repositorio: [HuggingFaceFW/fineweb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2)
- Configuración usada: `spa_Latn`; split remoto: `train`.
- Campos observados: `text`, `id`, `url`, `date`, `language_score`, `token_count`
  y metadatos de Common Crawl.
- Licencia declarada: ODC-By.
- Acceso: `datasets.load_dataset(..., streaming=True)`; el proyecto primero
  permite `sample` y solo después `write`.
- El pipeline normaliza espacios, descarta textos muy cortos, elimina
  duplicados por SHA-256, separa por hash estable y guarda estadísticas.

La licencia del dataset no convierte automáticamente cada documento de la web
en libre de derechos. Revisa la procedencia y condiciones de uso antes de una
redistribución o uso comercial.

## Ajuste conversacional: SFT-General-Spanish-50K

- Repositorio: [OysterCoreAI/SFT-General-Spanish-50K](https://huggingface.co/datasets/OysterCoreAI/SFT-General-Spanish-50K)
- Registros: 50.413; splits declarados: `train` (48.4k), `validation` (1.01k)
  y `test` (1.01k).
- Campos: `id`, `messages` y `metadata`; cada conversación contiene roles
  explícitos `system`, `user` y `assistant`.
- Licencia declarada: CC BY 4.0.
- La tarjeta declara contenido editorial sintético original y no scraping; el
  pipeline valida esa estructura, deduplica y conserva los tres splits.

## Limitaciones

La revisión automática comprueba formato, duplicados y muestras, no garantiza
veracidad factual, ausencia de sesgos ni seguridad perfecta del contenido.

## Wikipedia en español

- Dump oficial: [eswiki latest](https://dumps.wikimedia.org/eswiki/latest/)
- Archivo de artículos: `eswiki-latest-pages-articles.xml.bz2`.
- El archivo observado ronda 5,25 GB comprimido; el pipeline lo lee por
  streaming y no lo guarda en disco.
- Licencia del contenido: CC BY-SA 3.0 y GFDL, según las condiciones de
  Wikimedia; conservar atribución y revisar términos antes de redistribuir.
- El procesador genera binarios `uint32` con el tokenizer v2, separando train y
  validation por hash estable.

## Ajuste conversacional alternativo: OpenAssistant/oasst1

- Repositorio: [OpenAssistant/oasst1](https://huggingface.co/datasets/OpenAssistant/oasst1)
- Licencia declarada: Apache 2.0.
- Contenido: conversaciones humanas multirrespuesta anotadas por voluntarios,
  con etiquetas de calidad (`helpfulness`) y campo `lang`.
- Uso previsto: sustituir `SFT-General-Spanish-50K` como fuente de SFT, porque
  ese corpus resulto ser una plantilla editorial con palabras intercambiadas.
- Filtros del pipeline: solo `lang == "es"`, mensajes no borrados ni sinteticos,
  `review_result` no falso, respuesta con `rank == 0` y `helpfulness >= 0.5`,
  hilos alternando usuario/asistente, deduplicacion por SHA-256 y split estable
  90/5/5.
- Limitaciones: las respuestas son de voluntarios, no verificadas por expertos;
  pueden contener errores, sesgos o datos personales. El pipeline no garantiza
  veracidad ni seguridad.

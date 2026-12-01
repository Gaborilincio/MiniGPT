# Auditoría de Wikipedia y mezcla propuesta

## Fuente y corte

Fuente: `eswiki-latest-pages-articles.xml.bz2`, procesada por streaming con el
tokenizer v2.

```text
Wikipedia train: 100.006.252 tokens, 31.254 artículos
Wikipedia val:     1.910.142 tokens,    662 artículos
```

El proceso se detuvo al alcanzar 100M tokens de train. Por tanto, no es una
muestra aleatoria de toda Wikipedia: es un prefijo del orden del dump. Los
deciles de train contienen, respectivamente, 17,99M; 11,98M; 6,44M; 8,08M;
9,56M; 10,77M; 9,55M; 8,55M; 8,65M y 8,41M tokens. El primer decil está
sobrerrepresentado.

Los ejemplos del inicio/mitad/final fueron Andorra, El origen de las especies y
Eurovisión Junior. La limpieza elimina plantillas y referencias básicas, pero
puede dejar artefactos como `miniaturadeimagen`, tablas convertidas en texto o
campos vacíos; se debe mejorar antes de considerar Wikipedia como corpus limpio.

## Solapamiento con el corpus web limpio

Se compararon secuencias completas de IDs y huellas de los primeros/últimos
128 tokens.

| Wikipedia | Web | Exactos | Candidatos cercanos |
|---|---|---:|---:|
| train | train | 0 | 0 |
| train | val | 0 | 0 |
| val | train | 0 | 0 |
| val | val | 0 | 0 |

Esto no prueba ausencia de paráfrasis o artículos copiados con limpieza
distinta, pero no hay coincidencias tokenizadas exactas ni huellas cercanas.

## Línea base del checkpoint actual

Checkpoint: `checkpoints/pretrain_100m_continue/best_inference.pt`, paso 9854.
Con 256 ventanas representativas por validación:

```text
web loss:       3.9586944580
Wikipedia loss: 3.8688812256
```

Resultados guardados en:

```text
outputs/pretrain_100m_two_validation_baseline.json
```

## Configuración propuesta

`configs/pretrain_100m_mix.yaml` mezcla ambos `train.bin` mediante un
`ConcatDataset`, aproximadamente 50/50 por tokens, y conserva validaciones
separadas. La métrica `val_loss` agregada se usa para `best.pt`, mientras que
`val_losses.web` y `val_losses.wikipedia` quedan registradas por separado.

Todavía no se ejecutó esa configuración.

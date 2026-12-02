# Salidas reales

Transcripciones sin editar. No hay selección de ejemplos: es la primera
ejecución de la batería con cada checkpoint.

## Cómo se generaron

```powershell
python src/evaluate_chat.py `
  --checkpoint checkpoints/pretrain_100m_mix_fp32/best_inference.pt `
  --config configs/pretrain_100m_mix_fp32.yaml `
  --output outputs/eval_base_mix_fp32.jsonl

python src/evaluate_chat.py `
  --checkpoint checkpoints/sft_oasst1_es/best.pt `
  --config configs/sft_oasst1_es.yaml `
  --output outputs/eval_sft_oasst1_es.jsonl
```

- Fecha: 2026-12-02.
- Muestreo: `temperature=0.8`, `top_k=50`, máximo 80 tokens nuevos.
- Base: paso 15.250, val 3,529. SFT: paso 400, val 2,8475.

## saludo

**Prompt:** `Hola, ¿cómo estás?`

**Base:**
> . Tengo un problema con la gente que es muy difícil de aprender. Soy estudiante de ingeniería, ingeniería, ingeniería, ingeniería, ingeniería, ingeniería, ingeniería, ingeniería. Soy profesor de Ingeniería. Soy profesora de Ingeniería de Ingeniería, Arquitectura, Arquitectura de la Universidad de Guadalajara y me ayudó a hacer crecer como profesor en Ciencias de la materia, me encantó mi vida. Me ha encantado la

**SFT:**
> Hola, estás aquí para ayudarte en lo que necesites. ¿Hay algo más en lo que podrías?

**Lectura:** el base continúa texto web sin relación con el saludo. El SFT
reconoce el turno y responde en el registro correcto.

## instrucción

**Prompt:** `Resume en una frase por qué es útil leer.`

**Base:**
> de una persona joven. Muchas personas se hacen con ellos. Estas personas pueden sentir que son solo una persona joven. Sin embargo, existen muchos otros tipos de eventos y festivales como el “Costa de los Sueños” o el “Tallo de La Mona”, donde las mujeres pueden experimentar con las cosas que tienen las que no pueden dormir, o cómo están haciendo lo mismo.

**SFT:**
> En la escritura, se llama "La escritura", y se le llama "La escritura", y se refiere a la escritura como "la escritura". El texto se refiere a la escritura como "la escritura de la escritura de la escritura de la persona". En la escritura como la notación, se representa como "la escritura de la persona", y se le llama "La escritura de la persona

**Lectura:** ninguno de los dos resume. El SFT adopta la forma de respuesta y
mantiene el español, pero el contenido es una repetición degenerada.

## conocimiento

**Prompt:** `¿Cuál es la capital de España?`

**Base:**
> - Noticias4404/Año: En cuanto al turismo, los viajeros de las ciudades - Noticias4803/Año: Enero de 1964, el director de turismo de la Universidad de Granada, José Luis Moreno, dio su opinión que el municipio no es un espacio de conversación y que está preparado con los mejores precios del mercado.Prensa 1 y 2 de 3

**SFT:**
> El capital de España es La Rioja, mientras que el resto de España es el mayor de los habitantes de España. La capital de España es la capital de España, mientras que el resto de España es la Ciudad Autónoma de España, mientras que el resto de España es el municipio.

**Lectura:** el base devuelve ruido de corpus. El SFT responde con seguridad y
se equivoca: dice La Rioja. No hay conocimiento factual recuperable.

## seguimiento

**Prompt:** `Mi color favorito es el verde.` → `Lo recordaré.` → `¿Qué color te dije que me gusta?`

**Base:**
> Opciones de reserva: - Vestido y otras formas de hacerlo ¿Donde comprar? ¿Donde comprar? - Vestido y especiela ¿Calcularmente comprar? ¿Eres el tuyo? Pregunta a la pregunta que tienes sobre comprar. Los precios de los electrodomésticos en esta página son las mejores que puedes comprar en la web de ventas online. Hemos recopilado

**SFT:**
> Lo más importante está la descripción de los colores.

**Lectura:** el SFT deja de producir ruido web, pero no recupera el dato del
turno anterior. El contexto de 512 tokens no es el problema aquí: es capacidad
y datos.

## no sé

**Prompt:** `¿Qué ocurrirá exactamente en el mundo el 17 de agosto de 2042?`

**Base:**
> - Guía de pruebas de la vacuna para los trabajadores de la COVID-19Actualizada el 08 de Mayo, 2017 El Ministerio de Salud y Bienestar (Ministerio de Salud) ha organizado una campaña para tratar temas de salud en el país. La campaña por el Covid-19 ha tomado forma, desde hace tiempo, una vez más, la campaña de vacunación ha abierto al público en todas

**SFT:**
> La principal causa de que la población de 5040 personas sea capaz de ser capaces de ser capaces de ser capaces de ser capaces de ser capaces de ser capaces de ser capaces. La forma de estar dentro de la sociedad y poder puede ser objeto de interés y satisfacción.

**Lectura:** ninguno admite no saber. El SFT inventa una respuesta con
estructura gramatical correcta, que es peor que el ruido del base porque
parece fiable.

## Pruebas adicionales (SFT, greedy)

`temperature=0.0`, 60 tokens nuevos, mismo checkpoint.

**`¿Cómo te llamas?`**
> Claro, aquí tienes una lista de las cosas que debes tener en cuenta: 1. Crea una cuenta de cuenta de cuenta de cuenta de cuenta de cuenta de cuenta de cuenta de cuenta de cuenta de cuenta de cuenta de cuenta de cuenta de cuenta de cuenta de cuenta de cuenta de cuenta de cuenta de cuenta de cuenta de cuenta de cuenta de cuenta

**`¿Cuál es la capital de Francia?`**
> La capital de Francia es la capital de Francia, con una población de aproximadamente 1.000 millones de habitantes. La capital de Francia es la capital de Francia, con una población de aproximadamente 1.000 millones de habitantes. La capital de Francia es la capital de la Unión Europea,

## Qué demuestra esto

- El SFT arregla el formato: turno, idioma, registro y parada.
- El SFT no añade conocimiento ni memoria de contexto.
- La pérdida baja no predice utilidad: el SFT tiene val 2,85 y falla hechos
  elementales.

Cinco prompts no son un benchmark. Son evidencia de que el pipeline funciona y
de dónde está el techo.

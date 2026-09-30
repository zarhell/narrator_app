# Narrador Cinematográfico Local

App de terminal Windows, 100% local, que convierte una transcripción de sesión
de D&D en un **audiolibro por capítulos**: un modelo de lenguaje local escribe el
guion, voces neurales locales (IndexTTS2 / Qwen3-TTS) lo narran, y la mezcla suma
ambiente, música y efectos puntuales.

**No es interactiva**: se ejecuta, hace todo el trabajo y termina dejando los
`.mp3` en `output/<sesión>/chapters/`.

Documentación completa: [context/narrador-doc.md](context/narrador-doc.md) ·
[context/spec/specs.md](context/spec/specs.md) · [context/spec/arquitectura.md](context/spec/arquitectura.md).

---

## Dos comandos y un paso manual

| Comando | Qué hace | Cuándo lo corrés |
|---|---|---|
| `python normalizar.py <texto>` | Convierte la transcripción cruda en `guion.json`: capítulos y escenas, descripción sensorial, puntuación para la voz, y **marca qué sonido necesita cada escena** | Una vez por sesión. Es el único paso que usa el modelo de lenguaje |
| *(a mano)* | Abrís el guion, leés qué sonido pide cada código, ponés el `.mp3` en `sounds/` y escribís su nombre | Una vez, y cuando quieras cambiar algo |
| `python narrator.py [sesión] [--capitulo N]` | Sintetiza las voces, mezcla y exporta los `.mp3` por capítulo | Cada vez que cambiás algo. Reusa lo ya hecho |
| `python narrator.py <sesión> --escena N [--rapido]` | Sintetiza y mezcla **una escena** —voz, ambiente, OST y FX— y termina, sin exportar capítulos. Con `--rapido` reusa la voz y solo re-mezcla | Para probar cómo suena sin gastar la sesión entera |

Sin argumento de sesión, `narrator.py` procesa **todas** las carpetas de
`sessions/`. Con `--capitulo N`, solo ese capítulo — es como se itera sin
rehacer la sesión entera; con `--capitulo 0` (o sin el parámetro), todos.

> El paso manual es a propósito. La app sabe **qué** sonido hace falta; **cuál**
> es una decisión narrativa tuya. Ver `DEC-19` en las specs.

Lista completa de parámetros: [Referencia de comandos](#referencia-de-comandos).

---

## Paso a paso

### 0. Instalar (una sola vez)

```
1. Python 3.11    →  https://python.org
2. FFmpeg         →  https://ffmpeg.org/download.html (agregar al PATH)
3. Un modelo de lenguaje — hace falta solo para normalizar.py.
   Elegí uno de los dos backends en config.json (`llm_backend`):

   "ollama"    → servidor aparte: https://ollama.com  +  ollama pull qwen3:14b
   "llamacpp"  → sin servidor, el .gguf se carga dentro de la app:
                 pip install llama-cpp-python --extra-index-url ^
                     https://abetlen.github.io/llama-cpp-python/whl/cu124
                 y poné la ruta del .gguf en `llm_model_path`
                 (con 12 GB de VRAM entra un 7B-8B en Q5 sobrado)

4. Doble clic en iniciar.bat   (crea .venv, instala dependencias Python)
```

O manualmente:
```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Además hace falta **al menos un motor TTS local** (Qwen3-TTS o IndexTTS2) — ver
[context/narrador-doc.md](context/narrador-doc.md) §10 — y configurar la voz a
clonar en `qwen3_ref_audio` / `qwen3_ref_text` (un `.wav` de 6–15 s y su
transcripción exacta).

> **Exacta quiere decir exacta.** Qwen3 clona continuando el audio de referencia
> a partir de su transcripción: si el texto dice más de lo que el `.wav`
> pronuncia, el modelo lee lo que sobra **al principio de cada escena**, con la
> voz perfecta y sin que nada falle. `narrator.py` avisa antes de sintetizar
> cuando el par no cierra.

> Si instalaste FFmpeg con una terminal ya abierta, **reabrila**: si no, no ve el
> PATH actualizado y la primera síntesis falla con `WinError 2`.

### 1. Escribir el guion

```bat
python normalizar.py "context\text\sesion dnd 2.txt"
```

El original **nunca se toca**: se crea la carpeta de sesión con el mapa y la
prosa separados, lista para el paso siguiente.

```
sessions/<nombre>/
    guion.json          ← el mapa: catálogo de audio + metadata por escena
    texto/
        escena-001.md   ← la prosa, en limpio — acá se corrige el texto
        escena-002.md
```

En una sola pasada el modelo hace cuatro cosas:

1. **Estructura** — parte en capítulos y escenas.
2. **Imaginería sensorial** — describe el escenario apelando a los cinco
   sentidos: vista, oído, olfato, gusto y tacto.
3. **Puntúa para la voz** — corta párrafo donde la narración debe respirar y usa
   `...` para el beat dramático. Eso después se convierte en silencio real.
4. **Dirige el audio** — por cada sonido que hace falta deja un código y una
   descripción de cómo suena.

> ⚠️ **Leé el guion antes de sintetizar.** Las descripciones las inventa el
> modelo y el narrador las va a leer en voz alta. Los diálogos y los hechos de la
> partida se conservan, pero conviene revisar.

Antes de procesar una sesión entera (~15-30 min), probá la calidad con un
fragmento chico — una sola llamada al modelo:

```bat
python normalizar.py context\text\muestra_sesion_2.txt
```

Si el modelo chico no te convence, poné uno más grande en `normalize_model`
(config.json): acá el modelo **escribe prosa y dirige el audio**, no clasifica.

### 2. Conseguir el audio que pide el guion

Abrí `sessions/<sesión>/guion.json` y mirá el catálogo `sounds`. Cada entrada
tiene el `hint` que escribió el modelo y un `file` vacío:

```json
"sounds": {
  "amb_taberna": { "channel": "ambient", "file": null, "min_duration_ms": 449000,
                   "hint": "murmullo de taberna, jarras, fuego de hogar" },
  "fx_puerta":   { "channel": "fx", "file": null, "min_duration_ms": 0,
                   "hint": "puerta pesada de madera cerrándose de golpe" },
  "ost_kael":    { "channel": "ost", "file": null, "min_duration_ms": 132000,
                   "hint": "tema heroico de Kael, cuerdas en crescendo" }
}
```

`min_duration_ms` lo calcula `narrator.py` sobre el texto: es cuánto tiene que
durar ese archivo para cubrir la escena más larga que lo usa **sin que la mezcla
tenga que repetirlo** — el loop no lleva crossfade y la costura se escucha. Ahí
`449000` son 7:29 de taberna. Un **0** significa que no aplica: o es un FX
(one-shot, suena entero una vez) o ninguna escena referencia ese código.

Buscá cada uno, poné el `.mp3` en la carpeta de su canal y escribí el nombre:

```json
"amb_taberna": { "channel": "ambient", "file": "342_Tavern_Celebration.mp3", ... }
```

**Solo el nombre, sin carpeta** — la ruta la arma la app con el canal. Fuentes que sirven:
[Tabletop Audio](https://tabletopaudio.com) (ambientes),
[Freesound](https://freesound.org) (efectos),
[OpenGameArt](https://opengameart.org) y
[Pixabay Music](https://pixabay.com/music/) (música).

> Podés dejar códigos sin asignar: `narrator.py` te los lista —con su `hint` y su
> duración mínima— y exporta igual, sin ese track. Si escribís mal un nombre,
> también te avisa **antes** de sintetizar.

### 3. Generar el audio

```bat
python narrator.py 02-los-juegos-del-sol
```

```
   ├─ 1. Carga guion.json
   │
   ├─ 2. Avisa qué audio falta
   │       códigos sin .mp3 asignado, y nombres que apuntan a archivos inexistentes
   │
   ├─ 3. Sintetiza las voces que falten
   │       las ya sintetizadas se reutilizan (podés cortarlo con Ctrl-C y retomar)
   │
   └─ 4. Mezcla y exporta cada capítulo
           output/<sesión>/chapters/chapter_01.mp3 + chapter_01.json
```

La primera corrida es la cara: es la que usa la GPU. Las siguientes reusan las
voces y solo re-mezclan — segundos.

**Este es el ciclo para ir ajustando la ambientación**: cambiás un `.mp3` o un
volumen, volvés a correr, escuchás. Para iterar sobre un capítulo suelto:

```bat
python narrator.py 02-los-juegos-del-sol --capitulo 3   :: solo el capítulo 3
python narrator.py 02-los-juegos-del-sol --capitulo 0   :: la sesión entera
```

Y para el ciclo más corto de todos —probar una escena después de cambiar
`qwen3_ref_audio`, su transcripción, las pausas o el `.mp3` de un sonido— una
escena sola:

```bat
python narrator.py 02-los-juegos-del-sol --escena 5
```

Deja **dos** archivos y termina:

```
output/<sesión>/preview/scene_005.mp3   ← la escena mezclada: voz + ambiente + OST + FX
output/<sesión>/voice/scene_005.mp3     ← la voz sola, que el capítulo va a reusar
```

La mezcla sale del **mismo** código que arma el capítulo, así que lo que
escuchás acá es exactamente lo que va a sonar allá: mismo ducking, mismo
`solo_ms`, mismos FX en la misma posición. Lo único que no tiene es la
concatenación con las otras escenas.

Además te dice qué entró en la mezcla, con el archivo ya resuelto en disco:

```
Mezclado con:
  · ambient: 342_Tavern_Celebration.mp3
  · ost: Escapist (Instrumental).mp3
  · fx: closing door.mp3
```

Si el código del guion no tiene `.mp3` asignado —o lo tiene mal escrito— avisa
`Sin sonidos` en vez de dejarte adivinando por qué la escena suena seca.

**Re-sintetiza siempre** (si respetara la caché devolvería la voz vieja, que es
justo lo que estás comparando) y **no toca los capítulos**: `preview/` es
hermana de `chapters/` y no la pisa. Es descartable — borrala cuando quieras.

#### `--rapido`: iterar sobre los sonidos sin tocar la GPU

Cuando lo que cambiaste es el `.mp3` de un ambiente y no la voz, re-sintetizar
es puro costo:

```bat
python narrator.py 02-los-juegos-del-sol --escena 5 --rapido
```

Reusa la voz que ya esté en `voice/` y solo vuelve a mezclar. Si esa escena
todavía no tiene voz, la sintetiza igual: reusar es «si está», no «falla si no
está». El panel te dice cuál de las dos pasó.

| | Qué hace con la voz | Cuándo |
|---|---|---|
| `--escena N` | La re-sintetiza (GPU) | Cambiaste `qwen3_ref_audio`, su transcripción o las pausas |
| `--escena N --rapido` | Reusa la que hay | Cambiaste un `.mp3`, un volumen, un `solo_ms` o un tag `[FX:...]` |

Con `--rapido` no hace falta que haya un motor TTS instalado, siempre que la voz
ya exista. Sigue costando la mezcla en sí: medido sobre una escena de 3:54 con
ambiente, OST y un FX, ~35 s — pydub procesa las muestras en Python.

`--rapido` sin `--escena` es un error: `--capitulo` ya reusa de por sí todas las
voces que existan.

Solo cambiar la **voz** (`qwen3_ref_audio`, `tts_engine`) o las **pausas** obliga
a re-sintetizar: borrá los `.mp3` de `output/<sesión>/voice/`.

---

## Referencia de comandos

### `narrator.py` — guion → mp3 por capítulo

```
python narrator.py [sesión] [--capitulo N | --escena N] [--rapido]
```

| Parámetro | Tipo | Default | Qué hace |
|---|---|---|---|
| `sesión` | posicional, opcional | todas | Nombre de la carpeta en `sessions/`. Sin él procesa **todas** las sesiones, una tras otra |
| `--capitulo N` / `-c N` | int | `0` | Sintetiza y exporta **solo ese capítulo**, con ambiente, OST y FX. `0` = todos |
| `--escena N` / `-e N` | int | `0` | Sintetiza y mezcla **solo esa escena** y termina. Re-sintetiza siempre (ignora el mp3 cacheado) y **no exporta ningún capítulo** |
| `--rapido` / `-r` | flag | apagado | Solo con `--escena`: reusa la voz ya sintetizada y **solo vuelve a mezclar**. No necesita GPU ni motor TTS si la voz existe |

`-c` y `-e` son **mutuamente excluyentes**. `--escena` exige nombrar la sesión si
hay más de una. `-r` sin `-e` es un error, no una opción ignorada.

Códigos de salida: `0` todo bien · `1` falló algo · `130` Ctrl-C (las voces ya
sintetizadas quedan y se reutilizan al volver).

```bat
python narrator.py                            :: todas las sesiones, todo
python narrator.py sesion-dnd-1               :: una sesión, todos los capítulos
python narrator.py sesion-dnd-1 --capitulo 2  :: un capítulo entero, mezclado
python narrator.py sesion-dnd-1 --escena 5    :: una escena sola, mezclada
python narrator.py sesion-dnd-1 -e 5 -r       :: ídem, reusando la voz (sin GPU)
```

> Las dos vías mezclan ambiente, OST y FX. La diferencia es el alcance:
> `--escena` es una escena en `preview/`, `--capitulo` es el capítulo armado en
> `chapters/`. Para iterar sobre qué `.mp3` le va a una escena, `--escena` es el
> ciclo corto.

### `normalizar.py` — transcripción cruda → guion

```
python normalizar.py ["ruta del texto crudo"]
```

| Parámetro | Tipo | Default | Qué hace |
|---|---|---|---|
| `ruta` | posicional, opcional | `normalize_input` | El `.txt`/`.md` crudo. Acepta varios argumentos y los une con espacios, así que **una ruta con espacios sin comillas también funciona** |

Único paso que usa el modelo de lenguaje. Nunca toca el original y **no
sobreescribe** un destino que ya exista.

### `migrar.py` — saca la prosa del guion a `.md` (un solo uso)

```
python migrar.py [sesión]
```

| Parámetro | Tipo | Default | Qué hace |
|---|---|---|---|
| `sesión` | posicional, opcional | todas | Convierte guiones viejos con `text` inline al formato partido. Idempotente: saltea las escenas que ya tienen `text_file` |

---

## El guion

Un archivo por sesión. Reemplaza al par «`.md` normalizado + `scene_map.json`»
que usaban las versiones anteriores.

```json
{
  "session": "02-los-juegos-del-sol",
  "sounds": {
    "amb_taberna": { "channel": "ambient", "file": "342_Tavern.mp3",
                     "hint": "murmullo de taberna" },
    "fx_puerta":   { "channel": "fx", "file": "puerta_madera.mp3",
                     "hint": "puerta pesada cerrándose" }
  },
  "scenes": [
    {
      "scene_id": 1,
      "chapter": 1,
      "chapter_title": "CAPÍTULO 1 — La Taberna Dos Monedas",
      "title": "La llegada",
      "emotion": "misterio",
      "emotion_intensity": 0.8,
      "ambient": { "cue": "amb_taberna", "solo_ms": 4000 },
      "ost": null,
      "text_file": "texto/escena-001.md"
    }
  ]
}
```

| Campo | Qué controla |
|---|---|
| `chapter` | En qué capítulo cae la escena. **Explícito**: no se adivina del título |
| `emotion` / `emotion_intensity` | Eligen el motor TTS y sus parámetros |
| `ambient` / `ost` | Un código del catálogo, más `solo_ms` |
| `text_file` | El `.md` con la prosa. Cada línea en blanco es una pausa de la narración |
| `[FX:codigo]` | El efecto suena en ese punto exacto del texto |
| `[FX:codigo solo=1500]` | Además abre 1,5 s de silencio para que se escuche |

Los tags no se narran: se quitan del texto antes de mandarlo al motor de voz.

> `text` es una **lista de párrafos** y no un string con `\n` a propósito: un
> modelo local escapando saltos de línea dentro de un JSON largo se equivoca
> seguido.

### Migrar un guion viejo

Si tenés un `guion.json` con el texto adentro (versiones anteriores), esto lo
parte:

```bat
python migrar.py            :: todas las sesiones
python migrar.py sesion-dnd-1
```

Saca la prosa inline a `texto/escena-NNN.md` y deja el `guion.json` como mapa,
sin tocar el catálogo `sounds` ni las emociones. Correrlo dos veces es
inofensivo. **Solo hace falta para guiones viejos**: `normalizar.py` ya escribe
el formato partido.

---

## Los tres canales de audio

| Canal | Carpeta | Cómo suena |
|---|---|---|
| **Ambiente** | `sounds/ambient/` | Toda la escena, recortado a su duración |
| **OST** | `sounds/ost/` | Toda la escena, recortado a su duración |
| **FX** | `sounds/fx/` | Una sola vez, donde pusiste el tag |

La cama se recorta a lo que dura la voz de la escena. Si el archivo **se queda
corto** se repite, y el loop no lleva crossfade: la costura se escucha. Por eso
el catálogo trae `min_duration_ms` — conseguí uno de ese largo y no se repite
nunca.

### La cama de audio sigue a la voz

El ambiente y la OST no suenan a volumen fijo: **bajan mientras el narrador
habla y suben en los silencios**. Los silencios no hay que marcarlos — son los
que ya deja la prosodia en cada corte de párrafo.

```json
"vol_ambient": 0.18,        // nivel bajo la voz
"vol_ambient_solo": 0.55,   // nivel en los huecos
"duck_fade_ms": 400,        // transición entre los dos
"duck_min_gap_ms": 600      // huecos más cortos no levantan
```

Con `solo_ms` en una escena, la pista suena **sola** N milisegundos antes de que
entre la voz: es como se escucha el lugar al abrir un capítulo, o el tema de un
personaje al empezar una batalla. Si el código todavía no tiene `.mp3` asignado,
el hueco no se abre: sería silencio con nada sonando.

> Igualar `vol_ambient` y `vol_ambient_solo` desactiva el efecto y vuelve al
> comportamiento de volumen fijo.

### Licencias

Si venís de la curación automática que había antes, los ambientes descargados de
Tabletop Audio son **CC BY-NC-ND 4.0** y su atribución está en
`sounds/CREDITS.md`. Si el resultado sale del uso personal, leelo: la cláusula
*NoDerivatives* separa escuchar la sesión en casa de publicar el audiolibro.

---

## Estructura de carpetas

```
narrator_app/
├── normalizar.py        ← Transcripción cruda → guion.json (usa el LLM)
├── narrator.py          ← guion.json → mp3 por capítulo (usa la GPU)
├── migrar.py            ← Convierte scene_map.json viejos (descartable)
├── iniciar.bat          ← Launcher de Windows (doble clic)
├── requirements.txt
├── config.json          ← Ajustes (rutas de modelos, volúmenes, LLM)
│
├── sessions/            ← UNA CARPETA POR SESIÓN
│   └── sesion-dnd-1/
│       ├── guion.json   ← el mapa: catálogo de audio + metadata por escena
│       └── texto/       ← la prosa, un .md por escena — acá se corrige el texto
│           ├── escena-001.md
│           └── escena-002.md
│
├── sounds/              ← COMPARTIDO entre todas las sesiones
│   ├── ambient/         ← MP3 de ambiente
│   ├── ost/             ← MP3 de música
│   ├── fx/              ← MP3 de efectos puntuales
│   └── CREDITS.md       ← Atribución de lo descargado
│
├── output/              ← UNA CARPETA POR SESIÓN
│   └── 01-sesion-1/
│       ├── voice/       ← MP3 de voz por escena (scene_001.mp3...)
│       ├── preview/     ← DESCARTABLE: escenas sueltas ya mezcladas (--escena)
│       └── chapters/    ← ENTREGABLE: mp3 por capítulo + metadata
│
└── app/
    ├── domain/          ← enums.py, guion.py, emotion_map.py, fx_cues.py,
    │                       prosody.py, sound_duration.py, tts_protocol.py,
    │                       ports.py (sin infra)
    ├── infrastructure/  ← config.py, sessions.py, guion_repository.py,
    │                       llm.py (factory + preflight), ollama_client.py,
    │                       llamacpp_client.py, transcript_normalizer.py,
    │                       engine_registry.py, local_tts.py, synthesizer.py,
    │                       chapter_exporter.py, audio_mix.py, fx_resolver.py,
    │                       voice_assembly.py, logging_util.py
    ├── application/     ← narrator_service.py (Facade) + use_cases/*.py
    └── interface/       ← cli.py, normalize_cli.py (Rich, solo presentación)
```

Cada sesión trabaja aislada: no se pisan las voces ni los capítulos aunque
compartan números de escena. `sounds/` en cambio es compartido — una taberna
sirve para cualquier partida.

`narrator.py` **nunca** necesita el modelo de lenguaje: el guion ya viene hecho.

---

## Pausas y respiración

La narración lleva silencio en los cortes de párrafo y en los puntos suspensivos.
El resto —comas, puntos— lo maneja el modelo de voz, que ya pausa ~800 ms entre
oraciones por su cuenta y entona mejor la frase completa. Los campos están en
[Ajustes → Pausas y respiración](#pausas-y-respiración-1).

Si suena apurado subí `pause_paragraph_ms`; si suena entrecortado bajalo. Cambiar
estos valores **sí** obliga a re-sintetizar: la pausa se pega entre los segmentos
de voz, no en la mezcla.

> Las pausas ahora hacen doble trabajo: marcan el ritmo **y** son los huecos por
> donde sube la cama de audio. Una narración sin pausas nunca deja oír el
> ambiente.

### Respiración audible

Para que las pausas largas no sean silencio digital:

```json
"breath_sample": "sounds/mi_respiracion.mp3",
"breath_min_pause_ms": 700,
"breath_gain_db": -6.0
```

La respiración va **al final** del hueco, justo antes de la frase siguiente —
donde uno toma aire de verdad— y no alarga la pausa.

> Hay un `sounds/respiracion_placeholder.mp3` que se generó solo para verificar
> el mecanismo: es ruido filtrado, no una respiración. **Reemplazalo por una
> grabación real**, idealmente de la misma voz de tu `qwen3_ref_audio`, o se va a
> notar que no es la misma persona.

---

## Ajustes (`config.json`)

### Mezcla de audio

| Campo | Default | Qué controla |
|---|---|---|
| `vol_narrator` | `1.0` | Volumen lineal de la voz. Es la referencia contra la que se calibra todo lo demás |
| `vol_ambient` | `0.18` | Ambiente **bajo la narración** |
| `vol_ost` | `0.12` | OST **bajo la narración** |
| `vol_fx` | `0.5` | Volumen de los one-shot `[FX:...]` |
| `fade_ms` | `2500` | Fundido de salida de la cama al cerrar la escena. **No toca la voz**: hasta que se separaron era un crossfade entre escenas y se comía 2,5 s de narración en cada corte |
| `scene_gap_ms` | `900` | Silencio entre escena y escena. Es lo que hace que el offset del sidecar apunte al arranque real |

### Ducking — la cama sigue a la voz

| Campo | Default | Qué controla |
|---|---|---|
| `vol_ambient_solo` | `0.55` | Ambiente **en los huecos** donde el narrador calla |
| `vol_ost_solo` | `0.45` | Ídem para la OST |
| `duck_fade_ms` | `400` | Fundido al subir y bajar. Muy corto se oye el salto; muy largo no llega a subir |
| `duck_min_gap_ms` | `600` | Hueco mínimo para levantar la cama. Bajarlo hace que el volumen bombee entre frase y frase |

### Pausas y respiración

| Campo | Default | Qué controla |
|---|---|---|
| `pause_paragraph_ms` | `900` | Silencio al terminar un párrafo. La pausa que más se nota |
| `pause_ellipsis_ms` | `700` | El beat de los `...` |
| `pause_chunk_ms` | `300` | Corte que impone el **límite de caracteres del motor**, no la narración |
| `pause_sentence_ms` | `0` | **Opt-in**: parte por frase. Cuesta una llamada al TTS por frase y entona peor |
| `pause_comma_ms` | `0` | **Opt-in**: parte por cláusula. Bastante peor todavía |
| `breath_sample` | `""` | Ruta a un `.mp3`/`.wav` de inhalación. Vacío = silencio digital |
| `breath_min_pause_ms` | `700` | Pausa mínima para meter la respiración. No alarga el hueco |
| `breath_gain_db` | `-6.0` | Volumen de la respiración |

### Duración recomendada de cada sonido

| Campo | Default | Qué controla |
|---|---|---|
| `narration_chars_per_second` | `14.0` | Velocidad de narración con la que se estima `min_duration_ms`. Calibralo dividiendo los caracteres de un `texto/escena-NNN.md` por los segundos de su voz ya sintetizada |

### Modelo de lenguaje — **solo lo usa `normalizar.py`**

| Campo | Default | Qué controla |
|---|---|---|
| `llm_backend` | `ollama` | `ollama` (servidor aparte por HTTP) o `llamacpp` (un `.gguf` in-process) |
| `ollama_host` | `http://localhost:11434` | Dónde escucha Ollama |
| `ollama_model` | `llama3` | Modelo por defecto del backend Ollama |
| `llm_model_path` | `""` | Ruta al `.gguf` — solo backend `llamacpp` |
| `llm_num_ctx` | `8192` | Ventana de contexto. Una llamada del normalizador necesita ~3.963 tokens: **si subís `normalize_chunk_chars`, subí esto**. Si el prompt no entra, Ollama lo trunca y el modelo devuelve `{}` |
| `llm_num_predict` | `5120` | Techo de la respuesta. No reserva VRAM, pero tiene que quedar bajo `llm_num_ctx` menos el prompt |

### Normalización

| Campo | Default | Qué controla |
|---|---|---|
| `normalize_input` | `""` | Texto crudo por defecto, si no pasás la ruta por línea de comandos |
| `normalize_output_dir` | `sessions` | Dónde se crea la carpeta de la sesión nueva |
| `normalize_model` | `""` | Modelo del normalizador. Conviene uno **más grande** que `ollama_model`: acá escribe prosa y dirige el audio, no clasifica. Vacío = usa `ollama_model` |
| `normalize_model_path` | `""` | Equivalente para `llamacpp` |
| `normalize_chunk_chars` | `4000` | Tamaño del fragmento que ve el modelo por llamada. La unidad de corte es la **línea** |

### Motor TTS

| Campo | Default | Qué controla |
|---|---|---|
| `tts_engine` | `auto` | `auto` \| `indextts2` \| `qwen3` \| `dia`. En `auto`: emoción fuerte o diálogo → IndexTTS2, narración → Qwen3. **DIA nunca se elige solo** (no tiene español) |
| `indextts2_repo` / `qwen3_repo` / `dia_repo` | `models/…` | Dónde está cada modelo |
| `qwen3_ref_audio` | `""` | Muestra de voz a clonar (6–15 s) |
| `qwen3_ref_text` | `""` | Qué dice esa muestra, **palabra por palabra** |
| `qwen3_seed` | `42` | Semilla. Fijarla hace la voz reproducible entre corridas |

### Hardware

| Campo | Default | Qué controla |
|---|---|---|
| `tts_device` | `cuda` | `cuda` o `cpu`. A `cpu` si te quedás sin VRAM — mucho más lento pero corre |
| `tts_gpu_id` | `0` | Qué GPU usar |
| `synth_workers` | `1` | Escenas en paralelo. **Dejalo en 1 con una sola GPU**: el swap de VRAM del registry no es thread-safe |

**Si el ambiente tapa la voz** bajá `vol_ambient`; si no se escucha en las
pausas, subí `vol_ambient_solo`. Los volúmenes solo afectan la mezcla, así que se
ajustan re-exportando: no hay que re-sintetizar.

> `from_dict()` ignora las claves que no conoce **y también las que faltan, sin
> avisar**. Si un ajuste no surte efecto, revisá que el nombre esté escrito igual
> que en la tabla.

---

## Arquitectura (Clean Architecture)

```
enums.py, guion.py, emotion_map.py, fx_cues.py, prosody.py,
sound_duration.py, tts_protocol.py, ports.py             → dominio
use_cases/*.py, narrator_service.py                      → aplicación (Facade)
guion_repository.py, transcript_normalizer.py,
llm.py + ollama_client.py / llamacpp_client.py,
engine_registry.py + local_tts.py, chapter_exporter.py,
audio_mix.py, fx_resolver.py, logging_util.py            → infraestructura
cli.py, normalize_cli.py                                 → interfaz (Rich)
```

Detalle, diagrama y patrones aplicados: [context/spec/arquitectura.md](context/spec/arquitectura.md).

### Cómo añadir un motor TTS nuevo (OCP)
1. Crear la clase en `local_tts.py` que cumpla `TTSEngine`.
2. Registrar la factory en `EngineRegistry._factories`.
3. Añadir el valor al enum `Engine`.

No se toca `Synthesizer`, `NarratorService` ni ningún otro motor.

### Cómo añadir un backend de LLM nuevo
1. Crear la clase que cumpla `TextGenerator` (`app/domain/ports.py`).
2. Darle su rama en `build_text_generator()` y su diagnóstico en `llm_status()`
   (`app/infrastructure/llm.py`).

No se toca el normalizador: habla contra el Protocol, no contra el cliente
concreto.

### Ejecutar tests
```bat
python tests\test_core.py
python tests\test_guion.py
python tests\test_use_cases.py
python tests\test_observability.py
python tests\test_fx_cues.py
python tests\test_audio_mix.py
python tests\test_sessions.py
python tests\test_normalizer.py
python tests\test_prosody.py
python tests\test_sound_duration.py
python tests\test_llm.py
```
220/220 tests, sin GPU ni red (motores TTS y modelo de lenguaje reemplazados por
fakes inyectados). El audio sí es real: la mezcla y el ducking se prueban con
pydub y ffmpeg de verdad.

### Concurrencia de síntesis
`synth_workers` en config:
- `1` (default): seguro para una sola GPU (swap de VRAM secuencial)
- `>1`: paraleliza escenas — solo con multi-GPU

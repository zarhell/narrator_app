# Narrador Cinematográfico Local

App de terminal Windows, 100% local, que convierte una transcripción de sesión
de D&D en un **audiolibro por capítulos**: analiza el texto con un modelo de
lenguaje local, narra con voces neurales locales (IndexTTS2 / Qwen3-TTS) y mezcla
ambientes, OST y efectos puntuales curados a mano.

**No es interactiva**: se ejecuta, hace todo el trabajo y termina dejando los
`.mp3` en `output/<sesión>/chapters/`.

```bat
python normalizar.py "mi_sesion.txt"   :: prepara una transcripción cruda (opcional)
python narrator.py                     :: genera el audio de todas las sesiones
python narrator.py 01-la-caida         :: solo esa sesión
```

Documentación completa: [context/narrador-doc.md](context/narrador-doc.md) ·
[context/spec/specs.md](context/spec/specs.md) · [context/spec/arquitectura.md](context/spec/arquitectura.md).

---

## Agregar una sesión

Cada sesión es una carpeta con su transcripción adentro. Tenés dos caminos según
cómo esté tu texto.

### A. Tu texto ya está dividido en capítulos y escenas

```
1. mkdir sessions\02-los-juegos-del-sol
2. copiá ahí el .md/.txt          (un solo archivo de texto por carpeta)
3. python narrator.py
```

### B. Tu texto es la transcripción cruda (lo normal)

Dejá que el modelo lo prepare: divide en capítulos/escenas **y** agrega descripción
del escenario (clima, olores, sonidos) para que la narración sea cinematográfica.

```bat
python normalizar.py "context	ext\sesion dnd 2.txt"
python narrator.py sesion-dnd-2
```

El original **nunca se toca**: se genera un archivo nuevo en su propia carpeta de
sesión, listo para el paso siguiente.

> ⚠️ **Leé el resultado antes de sintetizar.** Las descripciones de ambiente las
> inventa el modelo y el narrador las va a leer en voz alta. Los diálogos y los
> hechos de la partida se conservan, pero conviene revisar.

Antes de procesar una sesión entera (~15-30 min), probá la calidad con un
fragmento chico — una sola llamada al modelo:

```bat
python normalizar.py context	ext\muestra_sesion_2.txt
```

Si el modelo chico no te convence, poné uno más grande en `normalize_model`
(config.json): acá el modelo **escribe prosa**, no solo clasifica.

Cada sesión trabaja aislada: no se pisan las voces ni los capítulos aunque
compartan números de escena.

---

## Qué hace al ejecutarlo

```
python narrator.py            (por cada sesión en sessions/)
   │
   ├─ 1. ¿Hay scene_map.json en la sesión?
   │       no → lo genera analizando su transcripción con Ollama
   │
   ├─ 2. Valida el audio manual que referenciaste
   │       avisa si algún ambient_file / ost_file / fx_files no existe
   │
   ├─ 3. Sintetiza las voces que falten
   │       las ya sintetizadas se reutilizan (podés cortarlo y retomar)
   │
   └─ 4. Exporta cada capítulo
           output/<sesión>/chapters/chapter_01.mp3 + chapter_01.json
```

---

## Estructura de carpetas

```
narrator_app/
├── narrator.py          ← Punto de entrada: genera el audio
├── normalizar.py        ← Prepara una transcripción cruda con Ollama
├── iniciar.bat          ← Launcher de Windows (doble clic)
├── requirements.txt
├── config.json          ← Ajustes (rutas de modelos, volúmenes, Ollama)
│
├── sessions/            ← UNA CARPETA POR SESIÓN
│   └── 01-sesion-1/
│       ├── sesion_dnd_1_normalizado.md   ← la transcripción
│       └── scene_map.json                ← generado; lo editás para el audio
│
├── sounds/              ← COMPARTIDO entre todas las sesiones
│   ├── ambient/         ← Tus MP3 de ambiente (taberna.mp3, lluvia.mp3...)
│   ├── ost/             ← Tus MP3 de música (epico.mp3, tension.mp3...)
│   └── fx/              ← Tus MP3 de efectos puntuales (se disparan con [FX:codigo])
│
├── output/              ← UNA CARPETA POR SESIÓN
│   └── 01-sesion-1/
│       ├── voice/       ← MP3 de voz por escena (scene_001.mp3...)
│       └── chapters/    ← ENTREGABLE: mp3 por capítulo + metadata
│
└── app/
    ├── domain/          ← enums.py, scene_loader.py, emotion_map.py, fx_cues.py,
    │                       prosody.py, tts_protocol.py, ports.py (sin deps de infra)
    ├── infrastructure/  ← config.py, sessions.py, scene_map_repository.py,
    │                       llm.py (factory + preflight), ollama_client.py,
    │                       llamacpp_client.py, ollama_scene_analyzer.py,
    │                       transcript_normalizer.py, engine_registry.py,
    │                       local_tts.py, synthesizer.py, chapter_exporter.py,
    │                       fx_resolver.py, voice_assembly.py, logging_util.py
    ├── application/     ← narrator_service.py (Facade) + use_cases/*.py
    └── interface/       ← cli.py + normalize_cli.py (Rich, solo presentación)
```

---

## Instalación rápida (Windows)

```
1. Python 3.11    →  https://python.org
2. FFmpeg         →  https://ffmpeg.org/download.html (agregar al PATH)
3. Un modelo de lenguaje — hace falta solo para analizar/normalizar el texto.
   Elegí uno de los dos backends en config.json (`llm_backend`):

   "ollama"    → servidor aparte: https://ollama.com  +  ollama pull llama3
   "llamacpp"  → sin servidor, el .gguf se carga dentro de la app:
                 pip install llama-cpp-python --extra-index-url ^
                     https://abetlen.github.io/llama-cpp-python/whl/cu124
                 y poné la ruta del .gguf en `llm_model_path`
                 (con 12 GB de VRAM entra un 7B-8B en Q5 sobrado)

4. Doble clic en iniciar.bat
   (crea .venv, instala dependencias Python)
```

Una sesión que **ya tiene** su `scene_map.json` se sintetiza y exporta sin modelo
de lenguaje ninguno: el preflight avisa y sigue de largo.

O manualmente:
```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python narrator.py
```

Además hace falta al menos un motor TTS local — ver
[context/narrador-doc.md](context/narrador-doc.md) §10.

---

## Asignar ambiente, OST y efectos

Las asignaciones viven en el `scene_map.json` **de cada sesión** y las editás a
mano. Poné el archivo en la carpeta de `sounds/` que corresponda y escribí su
nombre en la escena:

```json
{
  "scene_id": 1,
  "title": "La Taberna Dos Monedas",
  "original_text": "Se acercó despacio. [FX:puerta]La puerta se abrió de golpe.",
  "ambient_file": "taberna.mp3",
  "ost_file": "calma.mp3",
  "fx_files": { "puerta": "puerta_madera.mp3" }
}
```

- `ambient_file` y `ost_file` suenan en loop toda la escena, de fondo.
- `fx_files` son efectos puntuales: suenan **una sola vez**, donde escribiste el
  tag `[FX:codigo]` en el texto. El tag no se narra (se quita antes de sintetizar).

Si escribís mal un nombre, el pipeline te avisa antes de ponerse a sintetizar,
en vez de fallar al final.

---

## Pausas y respiración

La narración lleva silencio en los cortes de párrafo y en los puntos suspensivos.
El resto —comas, puntos— lo maneja el modelo, que ya pausa ~800 ms entre
oraciones por su cuenta y entona mejor la frase completa.

| Ajuste | Default | Qué controla |
|---|---|---|
| `pause_paragraph_ms` | `900` | Silencio al terminar un párrafo |
| `pause_ellipsis_ms` | `700` | El beat de los `...` |
| `pause_chunk_ms` | `300` | Corte que impone el límite del motor |
| `pause_sentence_ms` | `0` | **Opt-in**: parte por frase (más lento, peor entonación) |
| `pause_comma_ms` | `0` | **Opt-in**: parte por cláusula (bastante peor) |

Si suena apurado subí `pause_paragraph_ms`; si suena entrecortado bajalo.

### Respiración audible

Para que las pausas largas no sean silencio digital:

```json
"breath_sample": "sounds/mi_respiracion.mp3",
"breath_min_pause_ms": 700,
"breath_gain_db": -6.0
```

La respiración va **al final** del hueco, justo antes de la frase siguiente —
donde uno toma aire de verdad— y no alarga la pausa.

> Hay un `sounds/respiracion_placeholder.mp3` que generé solo para verificar el
> mecanismo: es ruido filtrado, no una respiración. **Reemplazalo por una
> grabación real**, idealmente de la misma voz de tu `qwen3_ref_audio`, o se va a
> notar que no es la misma persona.

---

## Ajustes (`config.json`)

Los más usados:

| Campo | Para qué |
|---|---|
| `llm_backend` | `ollama` (servidor aparte) o `llamacpp` (.gguf embebido) |
| `llm_model_path` | Ruta del `.gguf` — solo backend `llamacpp` |
| `ollama_host` / `ollama_model` | Dónde corre Ollama y con qué modelo |
| `normalize_input` | El `.txt`/`.md` crudo que querés normalizar |
| `normalize_output_dir` | Dónde deja la sesión normalizada (default: `sessions`) |
| `normalize_model` / `normalize_model_path` | Modelo para normalizar (conviene uno más grande); vacío usa el del análisis |
| `tts_engine` | `auto`, o forzar `indextts2` / `qwen3` / `dia` |
| `qwen3_ref_audio` / `qwen3_ref_text` | Voz de referencia para clonar (6–15s) |
| `vol_narrator` / `vol_ambient` / `vol_ost` / `vol_fx` | Mezcla (0.0–1.0) |
| `fade_ms` | Crossfade entre escenas al concatenar el capítulo |

Tabla completa: [context/narrador-doc.md](context/narrador-doc.md) §8.

---

## Archivos de sonido recomendados (CC0 en Freesound.org)

### Ambiente
- `taberna.mp3` — conversaciones de fondo, fuego de chimenea
- `bosque_noche.mp3` — grillos, hojas, brisa
- `lluvia_interior.mp3` — lluvia suave contra ventanas
- `ciudad_medieval.mp3` — mercado, herreros, multitud
- `batalla.mp3` — espadas, gritos distantes
- `cueva.mp3` — goteo de agua, eco profundo

### OST (libres de derechos)
- `epico.mp3`, `misterioso.mp3`, `tension.mp3`, `calma.mp3`, `tristeza.mp3`, `combate.mp3`

Fuentes sugeridas: [Freesound.org](https://freesound.org) (CC0),
[OpenGameArt.org](https://opengameart.org), [Pixabay Music](https://pixabay.com/music/)

---

## Arquitectura (Clean Architecture)

```
enums.py, scene_loader.py, emotion_map.py, fx_cues.py,
tts_protocol.py, ports.py                                      → dominio
use_cases/*.py, narrator_service.py                            → aplicación (Facade)
scene_map_repository.py, ollama_scene_analyzer.py,
llm.py + ollama_client.py / llamacpp_client.py,
engine_registry.py + local_tts.py, chapter_exporter.py,
fx_resolver.py, logging_util.py                                → infraestructura
cli.py                                                         → interfaz (Rich)
```

Detalle, diagrama y patrones aplicados: [context/spec/arquitectura.md](context/spec/arquitectura.md).

### Cómo añadir un motor TTS nuevo (OCP)
1. Crear la clase en `local_tts.py` que cumpla `TTSEngine`.
2. Registrar la factory en `EngineRegistry._factories`.
3. Añadir el valor al enum `Engine`.

No se toca `Synthesizer`, `NarratorService` ni ningún otro motor.

### Ejecutar tests
```bat
python tests\test_core.py
python tests\test_use_cases.py
python tests\test_observability.py
python tests\test_fx_cues.py
python tests\test_sessions.py
python tests\test_normalizer.py
python tests\test_prosody.py
python tests\test_llm.py
```
104/104 tests, sin GPU, red ni audio real (motores TTS y modelo de lenguaje
reemplazados por fakes inyectados).

### Cómo añadir un backend de LLM nuevo
1. Crear la clase que cumpla `TextGenerator` (`app/domain/ports.py`).
2. Darle su rama en `build_text_generator()` y su diagnóstico en `llm_status()`
   (`app/infrastructure/llm.py`).

No se toca el analizador de escenas ni el normalizador: los dos hablan contra el
Protocol, no contra el cliente concreto.

### Concurrencia de síntesis
`synth_workers` en config:
- `1` (default): seguro para una sola GPU (swap de VRAM secuencial)
- `>1`: paraleliza escenas — solo con multi-GPU

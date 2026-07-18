# Narrador Cinematográfico Local

App de terminal Windows para reproducir sesiones de D&D narradas
con voces neurales, ambientes y OST sincronizados por escena.

---

## Estructura de carpetas

```
narrator_app/
├── narrator.py          ← Punto de entrada
├── iniciar.bat          ← Launcher de Windows (doble clic)
├── requirements.txt
├── config.json          ← Generado automáticamente al guardar configuración
├── scene_map.json       ← Exportado desde Colab (cópialo aquí)
│
├── sounds/
│   ├── ambient/         ← Tus MP3 de ambiente (taberna.mp3, lluvia.mp3...)
│   └── ost/             ← Tus MP3 de música (epico.mp3, tension.mp3...)
│
├── output/
│   ├── voice/           ← MP3 de voz por escena (scene_001.mp3...)
│   └── scenes/          ← MP3 mezclados de Colab (scene_001_mixed.mp3...)
│
└── app/
    ├── config.py
    ├── audio_engine.py
    ├── scene_loader.py
    ├── synthesizer.py
    └── ui.py
```

---

## Instalación rápida (Windows)

```
1. Python 3.11+    →  https://python.org
2. mpv             →  https://mpv.io/installation/
                      Descomprime y agrega la carpeta al PATH de Windows
3. Ollama          →  https://ollama.com  (opcional, mejora las búsquedas)
                      ollama pull llama3
4. Doble clic en iniciar.bat
   (crea .venv, instala Python deps incluido yt-dlp)
```

## Flujo YouTube

```
Escena seleccionada
       │
       ▼
Ollama (local) analiza: location + time_of_day + weather + emotion
       │
       ▼
Genera queries: ["medieval tavern ambience 1 hour no copyright", ...]
       │
       ▼
yt-dlp busca en YouTube → lista de resultados con título/duración
       │
       ▼
Usuario elige (o auto-búsqueda elige el más largo)
       │
       ▼
Cache guarda URL de YouTube (yt_cache.json)
       │
       ▼
Al reproducir: yt-dlp extrae stream URL → mpv reproduce en background
```

### Sin Ollama
Si Ollama no está instalado, la app usa heurísticas automáticas
basadas en `location`, `emotion` y `weather` de cada escena.
Los queries generados son en inglés para mejores resultados en YouTube.

O manualmente:
```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python narrator.py
```

---

## Flujo de trabajo completo

### Paso 1 — En Google Colab
Ejecuta el notebook `narrador_cinematografico_session1.ipynb`:
- Genera `scene_map.json`
- Sintetiza la voz por escena (`output/voice/scene_XXX.mp3`)
- Mezcla audio completo (`output/scenes/scene_XXX_mixed.mp3`)
- Descarga `scene_map.json` + carpetas `output/`

### Paso 2 — En esta app
1. Copia `scene_map.json` a la raíz de `narrator_app/`
2. Copia `output/voice/` y `output/scenes/` a sus carpetas
3. Coloca tus sonidos en `sounds/ambient/` y `sounds/ost/`
4. Ejecuta `iniciar.bat`
5. Ve a **Configuración** y ajusta la ruta del `scene_map.json`

### Paso 3 — Opcional: sintetizar desde la app
Si no sintetizaste en Colab, puedes hacerlo desde el menú
**Sintetizar voz** (requiere Azure Speech Key configurada).

---

## Controles de reproducción

| Tecla   | Acción                  |
|---------|-------------------------|
| N       | Siguiente escena        |
| P       | Escena anterior         |
| SPACE   | Pausar / Reanudar       |
| R       | Repetir escena actual   |
| C       | Volver al menú capítulos|
| Q       | Salir                   |

---

## Ajuste de volúmenes

Desde el menú **Volúmenes** puedes ajustar en tiempo real:
- **Voz narradora** — recomendado: 1.0
- **Sonido ambiente** — recomendado: 0.15 – 0.25
- **OST / Música** — recomendado: 0.10 – 0.18

---

## Archivos de sonido recomendados (CC0 en Freesound.org)

### Ambiente
- `taberna.mp3` — conversaciones de fondo, fuego de chimenea
- `bosque_noche.mp3` — grillos, hojas, brisa
- `lluvia_interior.mp3` — lluvia suave contra ventanas
- `ciudad_medieval.mp3` — mercado, herreros, multitud
- `batalla.mp3` — espadas, gritos distantes
- `cueva.mp3` — goteo de agua, eco profundo
- `fuego_campamento.mp3` — crepitar de leña

### OST (libres de derechos)
- `epico.mp3`
- `misterioso.mp3`
- `tension.mp3`
- `calma.mp3`
- `tristeza.mp3`
- `combate.mp3`

Fuentes sugeridas: [Freesound.org](https://freesound.org) (CC0),
[OpenGameArt.org](https://opengameart.org), [Pixabay Music](https://pixabay.com/music/)

---

## Arquitectura (post-refactor SOLID)

```
enums.py            → Engine, Channel, Emotion (sin magic strings)
config.py           → AppConfig dataclass tipado (dict-access compatible)
tts_protocol.py     → Protocol TTSEngine + SynthesisResult (contrato formal)
emotion_map.py      → Scene tipada → params por motor (tabla extensible)
local_tts.py        → IndexTTS2/Qwen3/DIA implementan TTSEngine
azure_tts.py        → AzureEngine implementa TTSEngine (fallback)
engine_registry.py  → factories + swap VRAM + resolución auto (OCP/DIP)
synthesizer.py      → orquestador delgado + batch concurrente
playback_controller.py → lógica de reproducción sin UI (testeable)
logging_util.py     → logger central (sin print dispersos)
ui.py               → solo presentación (Rich)
tests/test_core.py  → 9 pruebas sin terminal ni GPU
```

### Cómo añadir un motor TTS nuevo (OCP)
1. Crear la clase en `local_tts.py` que cumpla `TTSEngine`.
2. Registrar la factory en `EngineRegistry._factories`.
3. Añadir el valor al enum `Engine`.

No se toca `Synthesizer`, `ui.py` ni ningún otro motor.

### Ejecutar tests
```bat
python tests\test_core.py
```

### Concurrencia de síntesis
`synth_workers` en config:
- `1` (default): seguro para una sola GPU (swap de VRAM secuencial)
- `>1`: paraleliza escenas — solo con Azure o multi-GPU

### Control de costos de DIA (motor de pago)
`dia_max_chars` en config controla cuándo el modo `auto` enruta a DIA:
- `500` (default): DIA solo para fragmentos de diálogo cortos (<500 chars)
- `0`: nunca usa DIA en auto — evita cualquier costo accidental

Fragmentos largos siempre van a Qwen3/IndexTTS2 (local, sin costo).
Ajustable en Configuración → opción [F].

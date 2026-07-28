# Narrador Cinematográfico Local

App de terminal Windows, 100% local, que analiza sesiones de D&D con **Ollama**,
narra con voces neurales locales (IndexTTS2 / Qwen3-TTS) mezclando ambientes y
OST curados a mano, capítulo por capítulo, con export final a mp3 navegable.

Documentación completa: [context/narrador-doc.md](context/narrador-doc.md) ·
[context/specs.md](context/specs.md) · [context/arquitectura.md](context/arquitectura.md).

---

## Estructura de carpetas

```
narrator_app/
├── narrator.py          ← Punto de entrada
├── iniciar.bat          ← Launcher de Windows (doble clic)
├── requirements.txt
├── config.json          ← Generado automáticamente al guardar configuración
├── scene_map.json       ← Generado por el menú "Analizar texto (Ollama)"
│
├── sounds/
│   ├── ambient/         ← Tus MP3 de ambiente (taberna.mp3, lluvia.mp3...)
│   ├── ost/             ← Tus MP3 de música (epico.mp3, tension.mp3...)
│   └── fx/              ← Tus MP3 de efectos puntuales
│
├── output/
│   ├── voice/           ← MP3 de voz por escena (scene_001.mp3...)
│   ├── scenes/          ← MP3 pre-mezclados opcionales (scene_001_mixed.mp3...)
│   └── chapters/        ← MP3 exportado por capítulo + metadata de navegación
│
└── app/
    ├── domain/          ← enums.py, scene_loader.py, emotion_map.py,
    │                       tts_protocol.py, ports.py (sin deps de infra)
    ├── infrastructure/  ← config.py, scene_map_repository.py, ollama_client.py,
    │                       ollama_scene_analyzer.py, engine_registry.py, local_tts.py,
    │                       synthesizer.py, chapter_exporter.py, playback_controller.py,
    │                       audio_engine.py, mpv_player.py, logging_util.py
    ├── application/     ← narrator_service.py (Facade) + use_cases/*.py
    └── interface/       ← ui.py (Rich, solo presentación)
```

---

## Instalación rápida (Windows)

```
1. Python 3.11    →  https://python.org
2. FFmpeg         →  https://ffmpeg.org/download.html (agregar al PATH)
3. mpv            →  https://mpv.io/installation/ (agregar al PATH)
4. Ollama         →  https://ollama.com  (REQUERIDO, no opcional)
                     ollama pull llama3
5. Doble clic en iniciar.bat
   (crea .venv, instala dependencias Python)
```

O manualmente:
```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python narrator.py
```

---

## Flujo de trabajo completo

```
1. iniciar.bat
2. Menú → "Analizar texto (Ollama)" → indicar el .txt/.md de la sesión
   → genera scene_map.json
3. Colocar tus .mp3 en sounds/ambient/, sounds/ost/, sounds/fx/
4. Menú → "Asignar audio manual" → asignar por escena
5. Configuración → TTS Local → rutas de motores + audio de referencia
6. Menú → "Sintetizar voz" → genera output/voice/
7. Capítulos → reproducir, o "Exportar capítulo" → mp3 navegable
```

---

## Controles de reproducción

| Tecla   | Acción                  |
|---------|-------------------------|
| N       | Siguiente escena        |
| P       | Escena anterior         |
| SPACE   | Pausar / Reanudar       |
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
- `epico.mp3`, `misterioso.mp3`, `tension.mp3`, `calma.mp3`, `tristeza.mp3`, `combate.mp3`

Fuentes sugeridas: [Freesound.org](https://freesound.org) (CC0),
[OpenGameArt.org](https://opengameart.org), [Pixabay Music](https://pixabay.com/music/)

---

## Arquitectura (Clean Architecture: dominio / aplicación / infraestructura / interfaz)

```
enums.py, scene_loader.py, emotion_map.py, tts_protocol.py, ports.py  → dominio
use_cases/*.py, narrator_service.py                                  → aplicación (Facade)
scene_map_repository.py, ollama_scene_analyzer.py + ollama_client.py,
engine_registry.py + local_tts.py, chapter_exporter.py,
playback_controller.py + audio_engine.py/mpv_player.py                → infraestructura
ui.py                                                                 → interfaz (Rich)
```

Detalle completo, diagrama y patrones aplicados: [context/arquitectura.md](context/arquitectura.md).

### Cómo añadir un motor TTS nuevo (OCP)
1. Crear la clase en `local_tts.py` que cumpla `TTSEngine`.
2. Registrar la factory en `EngineRegistry._factories`.
3. Añadir el valor al enum `Engine`.

No se toca `Synthesizer`, `NarratorService`, `ui.py` ni ningún otro motor.

### Ejecutar tests
```bat
python tests\test_core.py
python tests\test_use_cases.py
```
21/21 tests, sin terminal, GPU, ni red real (motores TTS y Ollama mockeados con fakes).

### Concurrencia de síntesis
`synth_workers` en config:
- `1` (default): seguro para una sola GPU (swap de VRAM secuencial)
- `>1`: paraleliza escenas — solo con multi-GPU

"""
azure_tts.py — Motor Azure Neural TTS que cumple el Protocol TTSEngine.

Se mantiene como fallback en la nube cuando no hay modelos locales.
"""
from pathlib import Path

from .config       import AppConfig
from .enums        import Engine
from .logging_util import log
from .scene_loader import Scene
from .tts_protocol import SynthesisResult


class AzureEngine:
    """Fallback en la nube. Cumple TTSEngine sin heredar de _BaseEngine."""
    name = Engine.AZURE.value

    def __init__(self, cfg: AppConfig):
        self.cfg = cfg

    def is_available(self) -> bool:
        return bool(self.cfg.azure_speech_key)

    def synthesize(self, scene: Scene, output_path: Path) -> SynthesisResult:
        if not self.cfg.azure_speech_key:
            return SynthesisResult.failure("Azure Speech Key no configurada", self.name)
        try:
            import azure.cognitiveservices.speech as speechsdk

            sc = speechsdk.SpeechConfig(
                subscription=self.cfg.azure_speech_key,
                region=self.cfg.azure_region,
            )
            sc.speech_synthesis_voice_name = self.cfg.narrator_voice
            sc.set_speech_synthesis_output_format(
                speechsdk.SpeechSynthesisOutputFormat.Audio24Khz96KBitRateMonoMp3
            )

            ssml = scene.ssml
            if not ssml or "<speak" not in ssml:
                ssml = self._build_ssml(scene)

            audio_cfg = speechsdk.audio.AudioOutputConfig(filename=str(output_path))
            synth  = speechsdk.SpeechSynthesizer(speech_config=sc, audio_config=audio_cfg)
            result = synth.speak_ssml_async(ssml).get()

            if result.reason == speechsdk.ResultReason.SynthesizingAudioCompleted:
                return SynthesisResult.success(output_path, self.name)
            return SynthesisResult.failure(
                result.cancellation_details.error_details, self.name)
        except Exception as exc:
            log.exception("Azure falló en escena %s", scene.scene_id)
            return SynthesisResult.failure(str(exc), self.name)

    def unload(self) -> None:
        pass  # Azure no mantiene estado en VRAM

    def _build_ssml(self, scene: Scene) -> str:
        def esc(t: str) -> str:
            return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        parts = []
        if scene.ambient_intro_description:
            parts.append(
                f"<prosody rate='-15%' pitch='-5%'>"
                f"<emphasis level='reduced'>{esc(scene.ambient_intro_description)}</emphasis>"
                f"</prosody><break time='1500ms'/>"
            )
        parts.append(f"<prosody rate='-5%' pitch='-2%'>{esc(scene.original_text)}</prosody>")
        return (
            f"<speak version='1.0' xml:lang='es-ES'>"
            f"<voice name='{self.cfg.narrator_voice}'>{''.join(parts)}</voice>"
            f"</speak>"
        )

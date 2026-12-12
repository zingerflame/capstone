"""Gemini Cloud TTS using the V010 Kore narration settings."""
from .constants import PROJECT

class TextToSpeech:
    def __init__(self):
        self.client = None

    def say(self,text):
        from google.cloud import texttospeech as api
        from google.api_core.client_options import ClientOptions
        if self.client is None:
            self.client = api.TextToSpeechClient(client_options=ClientOptions(quota_project_id=PROJECT))
        voice = api.VoiceSelectionParams(language_code="en-US",name="Kore",model_name="gemini-2.5-flash-tts")
        result = self.client.synthesize_speech(
            input=api.SynthesisInput(text=text,prompt="Read the tennis commentary verbatim for blind listeners. Use clear, brisk play-by-play delivery."),
            voice=voice,audio_config=api.AudioConfig(audio_encoding=api.AudioEncoding.LINEAR16,
                                                     sample_rate_hertz=24000),timeout=90)
        if not result.audio_content:
            raise ValueError("Gemini returned empty audio")
        return result.audio_content

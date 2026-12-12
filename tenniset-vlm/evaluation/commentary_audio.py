"""Gemini narration of completed, timestamped model commentary."""
import io
import os
import secrets
import shutil
import subprocess
import wave
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path
from threading import Lock

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, Response, StreamingResponse

import direct_vertex

router = APIRouter(prefix="/narration")
runs = OrderedDict()
lock = Lock()
MODEL = "gemini-2.5-flash-tts"
STYLE = "Read the tennis commentary verbatim for blind listeners. Use clear, brisk play-by-play delivery."


def register(video, events):
    cues = sorted(({"timestamp": e["timestamp"], "commentary": e["commentary"].strip()}
                   for e in events if e.get("commentary", "").strip()), key=lambda e: e["timestamp"])
    if not cues:
        return ""
    token = secrets.token_urlsafe(24)
    with lock:
        runs[token] = (Path(video), cues)
        if len(runs) > 64:
            runs.popitem(last=False)
    return f'<a href="/narration/{token}/" target="_blank" rel="noopener">Play timestamped narration or download MP3</a>'


def lookup(token):
    with lock:
        if token not in runs:
            raise HTTPException(404, "Narration expired. Run the demo again.")
        return runs[token]


@lru_cache(maxsize=1)
def speech():
    from google.cloud import texttospeech as api
    from google.api_core.client_options import ClientOptions

    project = os.getenv("GOOGLE_CLOUD_PROJECT") or direct_vertex.QUOTA_PROJECT
    client = api.TextToSpeechClient(client_options=ClientOptions(quota_project_id=project))
    voice = api.VoiceSelectionParams(language_code="en-US", name="Kore", model_name=MODEL)
    return api, client, voice


def pcm_chunks(line):
    api, client, voice = speech()
    requests = (
        api.StreamingSynthesizeRequest(streaming_config=api.StreamingSynthesizeConfig(
            voice=voice, streaming_audio_config=api.StreamingAudioConfig(
                audio_encoding=api.AudioEncoding.PCM, sample_rate_hertz=24000))),
        api.StreamingSynthesizeRequest(input=api.StreamingSynthesisInput(text=line, prompt=STYLE)),
    )
    for item in client.streaming_synthesize(requests=iter(requests), timeout=90):
        if item.audio_content:
            yield item.audio_content


def synthesize(text, encoding):
    api, client, voice = speech()
    result = client.synthesize_speech(input=api.SynthesisInput(text=text, prompt=STYLE),
        voice=voice, audio_config=api.AudioConfig(audio_encoding=getattr(api.AudioEncoding, encoding),
                                                 sample_rate_hertz=24000), timeout=90)
    if not result.audio_content:
        raise RuntimeError("Gemini returned empty audio.")
    return result.audio_content


def make_mp3(cues):
    words = " ".join(c["commentary"] for c in cues).split()
    groups = []
    line = ""
    for word in words:
        joined = (line + " " + word).strip()
        if len(joined.encode()) > 3800:
            if len(word.encode()) > 3800:
                raise ValueError("A commentary word exceeds the Gemini input limit.")
            groups.append(line)
            joined = word
        line = joined
    groups.append(line)
    if len(groups) == 1:
        return synthesize(groups[0], "MP3")
    encoder = shutil.which("ffmpeg")
    if not encoder:
        import imageio_ffmpeg
        encoder = imageio_ffmpeg.get_ffmpeg_exe()
    pcm = bytearray()
    for group in groups:
        with wave.open(io.BytesIO(synthesize(group, "LINEAR16"))) as audio:
            pcm.extend(audio.readframes(audio.getnframes()))
    return subprocess.run([encoder, "-v", "error", "-f", "s16le", "-ar", "24000", "-ac", "1",
                           "-i", "pipe:0", "-f", "mp3", "pipe:1"], input=pcm,
                          stdout=subprocess.PIPE, check=True).stdout


@router.get("/{token}/")
def player(token: str):
    lookup(token)
    return FileResponse(Path(__file__).with_name("narration.html"))


@router.get("/{token}/video")
def video(token: str):
    return FileResponse(lookup(token)[0])


@router.get("/{token}/cues")
def cues(token: str):
    return lookup(token)[1]


@router.post("/{token}/stream/{index}")
def stream(token: str, index: int):
    rows = lookup(token)[1]
    if not 0 <= index < len(rows):
        raise HTTPException(404, "Unknown cue")
    chunks = pcm_chunks(rows[index]["commentary"])
    first = next(chunks, None)
    if not first:
        raise HTTPException(502, "Gemini returned empty audio.")
    def body():
        yield first
        yield from chunks
    return StreamingResponse(body(), media_type="application/octet-stream")


@router.post("/{token}/mp3")
def download(token: str):
    return Response(make_mp3(lookup(token)[1]), media_type="audio/mpeg",
                    headers={"Content-Disposition": 'attachment; filename="commentary.mp3"'})

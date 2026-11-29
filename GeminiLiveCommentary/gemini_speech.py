"""Small cached Gemini API TTS adapter. No credentials are logged or put in URLs."""
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import re
import threading
import time
import urllib.error
import urllib.request
import wave

DEFAULT_MODEL = 'gemini-3.8-flash-tts'
_LOCK = threading.Lock()


def request_json(model, payload, key_env='GEMINI_API_KEY'):
    if not re.fullmatch(r'gemini-[a-zA-Z0-9._-]+', model):
        raise ValueError('Use a Gemini API model ID')
    key = os.environ.get(key_env) or os.environ.get('GEMINI_API_KEY')
    if not key: raise ValueError('Configure a Gemini API key locally before making a paid call')
    request = urllib.request.Request(
        f'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent',
        data=json.dumps(payload).encode(),
        headers={'Content-Type':'application/json', 'x-goog-api-key':key}, method='POST')
    try:
        with urllib.request.urlopen(request, timeout=90) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        # Do not echo the request, headers or provider exception body.
        raise RuntimeError(f'Gemini API HTTP {exc.code}; check model access, quota and billing. No automatic retry.') from None


def audio_wav(response):
    candidates = response.get('candidates', [])
    if not candidates or candidates[0].get('finishReason') != 'STOP':
        raise ValueError('Speech response was incomplete or blocked')
    parts = candidates[0].get('content', {}).get('parts', [])
    audio = [p['inlineData'] for p in parts if 'inlineData' in p]
    if len(audio) != 1: raise ValueError('Expected one complete audio response')
    blob = audio[0]; data = base64.b64decode(blob['data'], validate=True)
    mime = blob.get('mimeType', '').lower()
    if data[:4] == b'RIFF' and data[8:12] == b'WAVE':
        with wave.open(io.BytesIO(data), 'rb') as f:
            if f.getnframes() == 0: raise ValueError('Empty speech')
        return data
    if not mime.startswith('audio/l16'): raise ValueError('Unsupported audio format: '+mime)
    match = re.search(r'rate=(\d+)', mime)
    if not match: raise ValueError('PCM response lacks a sample rate')
    rate = int(match[1])
    if not 8000 <= rate <= 48000 or not data or len(data)%2:
        raise ValueError('Invalid PCM audio')
    output = io.BytesIO()
    with wave.open(output, 'wb') as f:
        f.setnchannels(1); f.setsampwidth(2); f.setframerate(rate); f.writeframes(data)
    return output.getvalue()


def request_speech(model, payload):
    return request_json(model, payload, key_env='GEMINI_TTS_API_KEY')


def speak(text, output, model=DEFAULT_MODEL, voice='Kore', transport=request_speech):
    text = text.strip()
    if not text or len(text)>4000: raise ValueError('Speech must contain 1–4,000 characters')
    if voice not in ('Kore','Puck','Aoede','Charon'): raise ValueError('Unsupported demo voice')
    payload = {'contents':[{'role':'user','parts':[{'text':text}]}],
        'generationConfig':{'responseModalities':['AUDIO'],
            'speechConfig':{'voiceConfig':{'prebuiltVoiceConfig':{'voiceName':voice}}}}}
    signature = hashlib.sha256(json.dumps({'model':model,'payload':payload},sort_keys=True).encode()).hexdigest()
    root = Path(output); root.mkdir(parents=True, exist_ok=True)
    path = root/(signature+'.wav'); receipt = root/(signature+'.json')
    with _LOCK:
        if path.exists() and receipt.exists():
            metadata = json.loads(receipt.read_text())
            if hashlib.sha256(path.read_bytes()).hexdigest()!=metadata['sha256']:
                raise ValueError('Cached speech changed')
            return str(path.resolve()), {**metadata,'cached':True}
        started = time.monotonic()
        response = transport(model, payload)
        data = audio_wav(response)
        path.write_bytes(data)
        with wave.open(str(path),'rb') as f: seconds = f.getnframes()/f.getframerate()
        metadata = {'model':model,'voice':voice,'characters':len(text),
            'generation_seconds':time.monotonic()-started,'audio_seconds':seconds,
            'usage':response.get('usageMetadata',{}),'sha256':hashlib.sha256(data).hexdigest()}
        receipt.write_text(json.dumps(metadata,indent=2),encoding='utf-8')
        return str(path.resolve()), {**metadata,'cached':False}

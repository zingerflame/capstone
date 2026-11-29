import base64
import io
import json
import wave
import pytest
from gemini_speech import audio_wav, speak
from launcher_pipeline import regenerate, espn_lookup


def response(data=b'\0\0'*240, mime='audio/L16;codec=pcm;rate=24000'):
    return {'candidates':[{'finishReason':'STOP','content':{'parts':[
        {'inlineData':{'mimeType':mime,'data':base64.b64encode(data).decode()}}]}}]}


def test_pcm_conversion_and_complete_wav():
    wav=audio_wav(response())
    with wave.open(io.BytesIO(wav),'rb') as f:
        assert f.getnframes()==240 and f.getframerate()==24000
    assert audio_wav(response(wav,'audio/wav'))==wav
    with pytest.raises(ValueError,match='sample rate'): audio_wav(response(mime='audio/l16'))
    with pytest.raises(ValueError,match='incomplete'): audio_wav({'candidates':[]})


def test_tts_key_does_not_replace_commentary_key(monkeypatch):
    import gemini_speech
    monkeypatch.setenv('GEMINI_API_KEY','test-commentary')
    monkeypatch.setenv('GEMINI_TTS_API_KEY','test-speech')
    seen=[]
    def fake_open(request,timeout):
        seen.append(request.get_header('X-goog-api-key'))
        return io.BytesIO(b'{}')
    monkeypatch.setattr(gemini_speech.urllib.request,'urlopen',fake_open)
    gemini_speech.request_speech('gemini-test',{})
    gemini_speech.request_json('gemini-test',{})
    assert seen==['test-speech','test-commentary']


def test_speech_cache_and_tamper_detection(tmp_path):
    calls=[]
    def transport(model,payload):
        calls.append(payload);return response()
    path,meta=speak('A short test.',tmp_path,transport=transport)
    assert not meta['cached']
    assert speak('A short test.',tmp_path,transport=transport)[1]['cached']
    assert len(calls)==1
    from pathlib import Path
    Path(path).write_bytes(b'bad')
    with pytest.raises(ValueError,match='changed'): speak('A short test.',tmp_path,transport=transport)


def test_live_demo_preserves_image_order_and_append_only_history(tmp_path):
    rows=[{'example':{'id':str(i),'center_seconds':i,'players':[],
        'frames':[{'path':f'{j}.jpg','source_frame':j,'timestamp':j/25} for j in range(20)]},
        'event':{'name':'OLD_PREDICTION'},'commentary':'OLD_COMMENTARY'} for i in range(2)]
    calls=[]
    event={'name':'unknown','action_base':'hit','action_details':None,'consequence':None}
    def generate(model,prompt,images=(),project=None,json_mode=False,ordered_parts=None):
        calls.append((model,prompt,ordered_parts))
        return json.dumps(event) if json_mode else 'The player returns the ball.'
    result=regenerate(tmp_path,rows,'vlm','llm','project',generate=generate)
    assert len(calls)==4 and len(result)==2
    assert calls[0][2][1]['text'].startswith('frame01:') and 'image' in calls[0][2][2]
    assert 'OLD_PREDICTION' not in calls[1][1]
    assert 'The player returns the ball.' in calls[3][1]
    assert '"prev_event": [{"name": "unknown"' in calls[3][1]


def test_espn_fixture_is_not_silently_used_for_other_games():
    context=espn_lookup('nba','401909938','Q1 10:38')
    assert context['score']==[3,0]
    with pytest.raises(ValueError,match='Cached demo'):espn_lookup('tennis','other','Q1 10:38')

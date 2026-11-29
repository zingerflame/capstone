"""Original selector demo, cached model replay, explicit live calls, and ESPN lookup."""
import hashlib
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'sports-event-selector'/'src'))
from espn_timestamp_bridge import context_at_time, build_final_prompt
from gemini_speech import request_json


def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))


def load_pilot(root):
    """Whitelist inference inputs and cached predictions; never load labels into prompts."""
    root = Path(root).resolve(); dataset = root/'data/tenniset_selector_vlm'
    examples = read(dataset/'examples.json')
    predictions = read(root/'runs/vlm-tuned-5554697559152263168-v1/predictions.json')
    segments = {r['id']:r for r in read(root/'runs/end_to_end_pilot_only_v3/pipeline.json')['segments']}
    selected = [e for e in examples if e['split']=='test' and e['id'] in segments and e['id'] in predictions]
    if not selected: raise ValueError('No completed original-pilot examples found')
    clip_id = selected[0]['clip_id']
    selected = [e for e in selected if e['clip_id']==clip_id][:3]
    assets = read(dataset/'assets.json')
    rows = []
    for e in selected:
        safe = {k:e[k] for k in ('id','clip_id','video_id','center_seconds','players','frames')}
        for f in safe['players']+safe['frames']:
            if hashlib.sha256((dataset/f['path']).read_bytes()).hexdigest()!=assets[f['path']]:
                raise ValueError('Original pilot asset integrity check failed')
        rows.append({'example':safe,'event':predictions[e['id']]['answer'],
                     'commentary':segments[e['id']]['text']})
    return rows


def verify_selector(root, rows):
    """Actually rerun the unchanged checkpoint on this original delta-filtered clip."""
    import torch
    from sports_events.center20 import predict
    from sports_events.pretrained import FeatureSelector, load_encoder, extract_features
    root = Path(root); torch.set_num_threads(4)
    checkpoint = root/'runs/tenniset_center20_recall/model.pt'
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if state.get('input_recipe','original_frames')!='original_frames':
        raise ValueError('Demo requires the unchanged, unboxed checkpoint')
    model = FeatureSelector(motion=state['motion'],width=state['width'])
    model.load_state_dict(state['model']); model.eval()
    directory = root/'data/tenniset_delta/clips'/rows[0]['example']['clip_id']
    clip = read(directory/'clip.json')
    encoder = load_encoder(root/'data/pretrained/resnet18-f37072fd.pth')
    result = predict(model,state,extract_features(directory,clip,encoder,root/'data/tenniset_delta_features'),clip)
    for row, sequence in zip(rows, result['event_sequences']):
        actual = [clip['frames'][i]['source_frame'] for i in sequence]
        if actual != [f['source_frame'] for f in row['example']['frames']]:
            raise ValueError('Stored demo window differs from rerun selector')
    if len(result['event_sequences'])<len(rows): raise ValueError('Missing demo windows')
    return {'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            'verified_windows':len(rows),'clip_proposals':len(result['event_sequences']),
            'note':'Actual unchanged selector inference; only the first three windows are demonstrated.'}


def generate_text(model, prompt, images=(), project=None, json_mode=False, ordered_parts=None):
    """One paid request, no automatic retries. Tuned endpoints use Vertex ADC."""
    ordered = ordered_parts if ordered_parts is not None else [*({'image':p} for p in images), {'text':prompt}]
    if model.startswith('projects/'):
        if not project: raise ValueError('Vertex project is required for tuned endpoints')
        from google import genai
        from google.genai import types
        client = genai.Client(vertexai=True,project=project,location='us')
        parts = [types.Part.from_text(text=p['text']) if 'text' in p else
                 types.Part.from_bytes(data=Path(p['image']).read_bytes(),mime_type='image/jpeg') for p in ordered]
        response = client.models.generate_content(model=model,contents=parts,
            config=types.GenerateContentConfig(temperature=0,max_output_tokens=1024,
                response_mime_type='application/json' if json_mode else 'text/plain'))
        if not response.candidates or 'STOP' not in str(response.candidates[0].finish_reason):
            raise ValueError('Incomplete model response')
        text = response.text
    else:
        import base64
        parts = [{'text':p['text']} if 'text' in p else
                 {'inlineData':{'mimeType':'image/jpeg','data':base64.b64encode(Path(p['image']).read_bytes()).decode()}} for p in ordered]
        response = request_json(model,{'contents':[{'role':'user','parts':parts}],
            'generationConfig':{'temperature':0,'maxOutputTokens':1024,
                               'responseMimeType':'application/json' if json_mode else 'text/plain'}})
        candidates=response.get('candidates',[])
        if not candidates or candidates[0].get('finishReason')!='STOP':raise ValueError('Incomplete model response')
        text=''.join(p.get('text','') for p in candidates[0]['content']['parts'])
    if not text or not text.strip():raise ValueError('Empty model response')
    return text.strip()


def regenerate(root, rows, vlm, llm, project, generate=generate_text):
    from sports_events.selector_vlm import input_parts, valid_answer
    from sports_events.commentary_dataset import INSTRUCTION
    dataset = Path(root)/'data/tenniset_selector_vlm'
    history=''; previous=[]; output=[]
    for row in rows:
        e=row['example']; parts=input_parts(e,'local:')
        ordered=[p if 'text' in p else {'image':dataset/p['fileData']['fileUri'].removeprefix('local:/')} for p in parts]
        event=json.loads(generate(vlm,'',project=project,json_mode=True,ordered_parts=ordered))
        if not valid_answer(event):raise ValueError('VLM returned an invalid event')
        payload={'current_commentary':history,'prev_event':previous[-2:],'curr_event':event}
        text=generate(llm,INSTRUCTION+'\n'+json.dumps(payload),(),project,False)
        output.append({**row,'event':event,'commentary':text})
        history+=(' ' if history else '')+text;previous.append(event)
    return output


def espn_lookup(sport, event_id, timestamp, live=False):
    if live:
        import espn_timestamps
        snapshot,raw=espn_timestamps.espn.get_snapshot_and_raw(sport,str(event_id))
    else:
        bundle=read(HERE/'demo-fixtures/espn-nba.json')
        snapshot,raw=bundle['snapshot'],bundle['raw']
        if sport!='nba' or str(event_id)!=str(snapshot['event_id']):
            raise ValueError('Cached demo is NBA event 401909938; enable live ESPN for other matches')
    context=context_at_time(snapshot,raw,sport,timestamp)
    if context['status']!='ok':raise ValueError(context['reason'])
    return context


def espn_commentary(context, model, project):
    prompt=build_final_prompt(context,{'id':'espn-demo','video_id':'explicit-game-clock'},'')
    return generate_text(model,prompt,project=project)

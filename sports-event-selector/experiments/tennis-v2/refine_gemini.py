"""Run from any directory with Python 3 and GEMINI_API_KEY. No third-party packages."""
import argparse
import base64
from collections import Counter
import hashlib
import json
import os
import re
from pathlib import Path
import socket
import urllib.error
import urllib.request

MODEL = 'gemini-3.1-flash-lite'
HOST = 'generativelanguage.googleapis.com'
URL = f'https://{HOST}/v1beta/models/{MODEL}:generateContent'
# Integer micro-USD, rounded up per request. Reservation exceeds the full model
# context (1,048,576 input tokens) and output ceiling (65,536 tokens) at list price.
LIMIT = 3_000_000
RESERVE = 400_000
FIELDS = ('scoreboard', 'name', 'action_base', 'action_details', 'consequence')

def read(path):
    return json.loads(path.read_text(encoding='utf8'))

def save(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf8')
    tmp.replace(path)

def generate(folder, ledger, body):
    digest = hashlib.sha256(json.dumps([MODEL,body],sort_keys=True).encode()).hexdigest()
    if digest in ledger and ledger[digest].get('http_status') != 402:
        if 'response' not in ledger[digest]:
            raise RuntimeError('Unsettled prior request. Stop without retrying.')
        return ledger[digest]['response']
    if sum(v['micro_usd'] for v in ledger.values()) + RESERVE > LIMIT:
        raise RuntimeError('Budget guard stopped the run.')
    ledger[digest] = {'micro_usd':RESERVE}
    save(folder/'ledger.json', ledger)
    request = urllib.request.Request(URL, json.dumps(body).encode(),
        {'Content-Type':'application/json','x-goog-api-key':os.environ['GEMINI_API_KEY']})
    try:
        with urllib.request.urlopen(request,timeout=180) as response:
            result=json.load(response)
    except urllib.error.HTTPError as exc:
        if exc.code != 402:
            raise
        try:
            payload = json.loads(exc.read(32768))
            error = payload.get('error', {}) if isinstance(payload, dict) else {}
            if not isinstance(error, dict):
                error = {}
            message = str(error.get('message') or 'No diagnostic message returned.')
            details = error.get('details') or []
            reasons = [str(d['reason']) for d in details if isinstance(d, dict) and d.get('reason')]
            if reasons:
                message += ' (' + ', '.join(reasons) + ')'
        except (ValueError, OSError):
            message = 'The endpoint supplied no readable JSON error message.'
        key = os.environ.get('GEMINI_API_KEY')
        if key:
            message = message.replace(key, '[redacted]')
        message = re.sub(r'AIza[\w-]{24,}', '[redacted]', message)
        message = ' '.join(message.split())[:1500]
        ledger[digest] = {'micro_usd': 0, 'http_status': 402, 'provider_message': message}
        save(folder/'ledger.json', ledger)
        raise RuntimeError('Gemini Developer API HTTP 402. Provider detail: ' + message) from None
    usage=result['usageMetadata']
    inp=usage['promptTokenCount']
    total=usage['totalTokenCount']
    out=max(total-inp,usage.get('candidatesTokenCount',0)+usage.get('thoughtsTokenCount',0))
    cost=(inp+6*out+3)//4
    if cost>RESERVE:
        raise RuntimeError('Unexpected usage outside documented bounds.')
    ledger[digest]={'micro_usd':cost,'usage':usage,'response':result}
    save(folder/'ledger.json',ledger)
    return result

def response_parts(response):
    candidate=next(iter(response.get('candidates',[])),{})
    parts=candidate.get('content',{}).get('parts',[])
    final=''.join(p.get('text','') for p in parts if not p.get('thought'))
    summary=' '.join(p.get('text','') for p in parts if p.get('thought'))
    return final if candidate.get('finishReason')=='STOP' else '',summary

def config(prompt, parts, json_mode=True):
    options={'temperature':0,'maxOutputTokens':2048,
             'thinkingConfig':{'thinkingLevel':'LOW','includeThoughts':True}}
    if json_mode: options['responseMimeType']='application/json'
    return {'systemInstruction':{'parts':[{'text':prompt}]},
            'contents':[{'role':'user','parts':parts}],'generationConfig':options}

def load_split(root,split):
    records=[]
    for line in (root/(split+'.template.jsonl')).read_text(encoding='utf8').splitlines():
        row=json.loads(line)
        parts=[]
        for p in row['contents'][0]['parts']:
            if 'text' in p:
                parts.append(p)
                continue
            rel='assets/'+p['fileData']['fileUri'].split('/assets/',1)[1]
            local=(root/rel).resolve()
            if not local.is_relative_to(root.resolve()):raise ValueError('Invalid asset path')
            parts.append({'inlineData':{'mimeType':'image/jpeg',
                'data':base64.b64encode(local.read_bytes()).decode()}})
        records.append((row['systemInstruction']['parts'][0]['text'],parts,
                        json.loads(row['contents'][1]['parts'][0]['text'])))
    ids=read(root/'line-index.json')[split]
    assert len(records)==len(set(ids)) and all(len([p for p in r[1] if 'inlineData' in p])==5 for r in records)
    return list(zip(ids,records))

def measure(expected,prediction):
    actual=prediction if isinstance(prediction,dict) else {}
    event=actual.get('event')
    event=event if isinstance(event,dict) else {}
    flags={k:(k in event and event[k]==expected['event'][k]) for k in FIELDS[1:]}
    flags['scoreboard']=actual.get('scoreboard')==expected['scoreboard']
    flags['exact']=actual==expected
    return flags

def evaluate(items,prompt,folder,ledger):
    scores=Counter()
    diagnostics=[]
    for uid,(_,parts,target) in items:
        text,summary=response_parts(generate(folder,ledger,config(prompt,parts)))
        try: prediction=json.loads(text)
        except ValueError: prediction=None
        flags=measure(target,prediction)
        scores.update(flags)
        diagnostics.append({'id':uid,'correct':flags,'prediction':prediction,
                            'expected':target,'model_summary':summary[:1600]})
    return {'count':len(items),'correct_counts':dict(scores)},diagnostics

def rank(score):
    c=score['correct_counts']
    return (c['exact'],sum(c[k] for k in FIELDS))

def main():
    arg=argparse.ArgumentParser()
    arg.add_argument('--data',type=Path,default=Path(__file__).resolve().parent/'data/tenniset_keyframes3')
    arg.add_argument('--offline-check',action='store_true')
    args=arg.parse_args()
    val=load_split(args.data,'validation')
    test=load_split(args.data,'test')
    prompt=val[0][1][0]
    assert all(item[1][0]==prompt for item in val+test)
    assert not ({v[0] for v in val}&{v[0] for v in test})
    assert all(measure(t,t)['exact'] and not measure(t,None)['exact'] for _,(_,_,t) in val+test)
    print(f'Validated {len(val)} validation and {len(test)} test examples.',flush=True)
    if args.offline_check:return
    socket.getaddrinfo(HOST,443)
    if not os.environ.get('GEMINI_API_KEY'):raise RuntimeError('Set GEMINI_API_KEY.')
    folder=Path(__file__).resolve().parent/'refinement_results'
    folder.mkdir(exist_ok=True)
    lock=folder/'run.lock'
    with lock.open('x'):pass
    try:
        ledger=read(folder/'ledger.json') if (folder/'ledger.json').exists() else {}
        base,errors=evaluate(val,prompt,folder,ledger)
        failures=[{k:v for k,v in e.items() if k!='id'} for e in errors if not e['correct']['exact']]
        refine='Revise the supplied sports VLM system instruction using the validation errors and available public model summaries as hypotheses. Check hypotheses against the labels. Keep the same six-step, scoreboard-first output contract. Return only the complete reusable system instruction. Exclude match-specific names, scores, example IDs and answers.'
        if failures:
            body=config(refine,[{'text':json.dumps({'current_system':prompt,'errors':failures})}],False)
            candidate,_=response_parts(generate(folder,ledger,body))
            if not candidate.strip():raise RuntimeError('Refinement returned no complete instruction.')
            revised,_=evaluate(val,candidate,folder,ledger)
        else:
            candidate,revised=prompt,base
        selected=candidate if rank(revised)>rank(base) else prompt
        save(folder/'frozen-prompts.json',{'baseline':prompt,'candidate':candidate,'selected':selected})
        baseline_test,db=evaluate(test,prompt,folder,ledger)
        candidate_test,dc=evaluate(test,candidate,folder,ledger)
        summary={'model':MODEL,'validation_baseline':base,'validation_candidate':revised,
                 'test_baseline':baseline_test,'test_candidate':candidate_test,
                 'selected_on_validation':'candidate' if selected!=prompt else 'baseline',
                 'paired_test_exact_gains':sum(not a['correct']['exact'] and b['correct']['exact'] for a,b in zip(db,dc)),
                 'paired_test_exact_losses':sum(a['correct']['exact'] and not b['correct']['exact'] for a,b in zip(db,dc)),
                 'validation_errors_with_model_summary':sum(bool(e['model_summary']) for e in failures),
                 'estimated_usd':sum(v['micro_usd'] for v in ledger.values())/1e6}
        save(folder/'results.json',summary)
        print(json.dumps(summary,indent=2))
    finally:
        lock.unlink()

if __name__=='__main__':main()

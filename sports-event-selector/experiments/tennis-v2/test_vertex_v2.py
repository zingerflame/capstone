"""Evaluate the exact versioned V2 model using the user's Google Cloud credentials."""
import collections
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import urllib.error
import urllib.parse
import urllib.request

from refine_gemini import load_split, measure, response_parts, read, save

ROOT = Path(__file__).resolve().parent
PROJECT = '214431161041'
MODEL = f'projects/{PROJECT}/locations/us/models/2987645771551080448@1'
HOST = 'aiplatform.us.rep.googleapis.com'
RESULT = ROOT/'v2_vertex_test_results'
LIMIT = 3_000_000  # micro-USD
# US tuned endpoint list prices, in thousandths of USD per million tokens.
# Flash-Lite retains its previous conservative upper rates.
RATES = {'gemini-3.1-flash-lite': (500, 3000), 'gemini-3.5-flash': (2475, 14850)}

def cost_micro_usd(base, input_tokens, output_tokens):
    input_rate, output_rate = RATES[base]
    return (input_tokens * input_rate + output_tokens * output_rate + 999) // 1000


def request(host, path, token, body=None):
    headers={'Authorization':'Bearer '+token,'Content-Type':'application/json',
             'x-goog-user-project':'gen-lang-client-0084130013'}
    data=json.dumps(body).encode() if body is not None else None
    req=urllib.request.Request('https://'+host+'/v1/'+path, data=data, headers=headers)
    try:
        with urllib.request.urlopen(req,timeout=150) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        message=exc.read(4096).decode(errors='replace').replace(token,'[redacted]')
        raise RuntimeError(f'Vertex HTTP {exc.code}: {message}') from None


def resolve(token):
    prefix=f'projects/{PROJECT}/locations/'
    for region in ('us-central1','us','global'):
        host={'us':HOST,'global':'aiplatform.googleapis.com'}.get(region,region+'-aiplatform.googleapis.com')
        page=''
        while True:
            params=urllib.parse.urlencode({'pageSize':100,'pageToken':page})
            path=prefix+region+'/tuningJobs?'+params
            try:
                result=request(host,path,token)
            except RuntimeError as exc:
                print(f'Tuning job lookup in {region}: {exc}',flush=True)
                break
            for job in result.get('tuningJobs',[]):
                tuned=job.get('tunedModel',{})
                if tuned.get('model')!=MODEL or not tuned.get('endpoint'):continue
                base=job.get('baseModel','').split('/')[-1]
                base = base.removesuffix('-001')
                if base not in RATES:
                    raise RuntimeError(f'Unverified base-model pricing for {base!r}; no inference submitted.')
                endpoint=tuned['endpoint']
                if not endpoint.startswith(prefix+'us/endpoints/'):
                    raise RuntimeError('Unexpected endpoint location: '+endpoint)
                return endpoint, base
            page=result.get('nextPageToken')
            if not page:break
    raise RuntimeError('No accessible tuning job linked this exact model version to a serving endpoint.')


def main():
    items=load_split(ROOT/'tennis-score-first/data/tenniset_keyframes3','test')
    if len(items)!=21 or not all(uid.startswith('V010_') for uid,_ in items):
        raise ValueError('Unexpected test split')
    print(f'Validated {len(items)} V010 examples; model {MODEL}',flush=True)
    RESULT.mkdir(exist_ok=True)
    socket.getaddrinfo(HOST,443)
    gcloud=shutil.which('gcloud.cmd') or shutil.which('gcloud')
    if not gcloud:raise RuntimeError('Google Cloud CLI is missing.')
    token=subprocess.check_output([gcloud,'auth','print-access-token'],text=True).strip()
    endpoint,base=resolve(token)
    print('Verified tuning job and endpoint:',endpoint,base,flush=True)
    lock=RESULT/'run.lock'
    with lock.open('x'): pass
    try:
        ledger_path=RESULT/'ledger.json'
        ledger=read(ledger_path) if ledger_path.exists() else {}
        prior_path=ROOT/'refinement_results/ledger.json'
        prior=sum(v['micro_usd'] for v in read(prior_path).values()) if prior_path.exists() else 0
        counts=collections.Counter()
        for uid,(prompt,parts,expected) in items:
            if uid not in ledger:
                spent=prior+sum(x['micro_usd'] for x in ledger.values())
                # All inputs are five default-resolution JPEGs and plain text.
                # Allow double the default image budget, one token per UTF-8
                # byte of text, framing overhead, and the full output window.
                text_bytes=sum(len(p['text'].encode()) for p in parts if 'text' in p)
                input_bound=len(prompt.encode())+text_bytes+5*2240+2048
                reserve=cost_micro_usd(base,input_bound,65536)
                if spent+reserve>LIMIT:raise RuntimeError('US$3 budget guard stopped the run.')
                body={'systemInstruction':{'parts':[{'text':prompt}]},
                      'contents':[{'role':'user','parts':parts}],
                      'generationConfig':{'temperature':0,'responseMimeType':'application/json','maxOutputTokens':2048}}
                ledger[uid]={'micro_usd':reserve,'model':MODEL,'base_model':base,'endpoint':endpoint}
                save(ledger_path,ledger)
                print('Calling',uid,flush=True)
                response=request(HOST,endpoint+':generateContent',token,body)
                text,_=response_parts(response)
                try: parsed=json.loads(text)
                except ValueError:parsed=None
                usage=response['usageMetadata']
                inp=usage['promptTokenCount']
                out=max(usage['totalTokenCount']-inp,usage.get('candidatesTokenCount',0)+usage.get('thoughtsTokenCount',0))
                cost=cost_micro_usd(base,inp,out)
                ledger[uid].update(micro_usd=cost,usage=usage,prediction=parsed,raw=text)
                save(ledger_path,ledger)
            entry=ledger[uid]
            if 'prediction' not in entry:raise RuntimeError('Pending request; inspect ledger before retry.')
            counts.update(measure(expected,entry['prediction']))
        report={'model':MODEL,'base_model':base,'endpoint':endpoint,'test_examples':len(items),
                'usd_per_million_input_output':[r/1000 for r in RATES[base]],
                'correct_counts':dict(counts),'accuracy':{k:v/len(items) for k,v in counts.items()},
                'conservative_cost_usd':sum(x['micro_usd'] for x in ledger.values())/1e6}
        save(RESULT/'results.json',report)
        print(json.dumps(report,indent=2))
    finally:lock.unlink()

if __name__=='__main__':main()

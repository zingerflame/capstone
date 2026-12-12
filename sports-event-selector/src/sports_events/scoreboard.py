"""Score supervision is tied to the exact reviewed middle image."""
import json
from functools import lru_cache
from pathlib import Path

@lru_cache(maxsize=1)
def reviewed_scores():
    path = Path(__file__).resolve().parents[3] / 'data/score_labels.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}

def reviewed_score(video, frame, image_hash):
    entry = reviewed_scores().get(f"{video}:{frame['source_frame']}")
    if entry and entry['image_sha256'] == image_hash:
        return entry['scoreboard']
    return None

def valid_score(value):
    if not isinstance(value, dict) or set(value) != {'status','rows','server_row'}:
        return False
    rows, server = value['rows'], value['server_row']
    if not isinstance(rows, list) or value['status'] not in ('observed','absent','unreadable'):
        return False
    if value['status'] != 'observed':
        return rows == [] and server is None
    if len(rows) != 2 or (server is not None and (type(server) is not int or server not in (0,1))):
        return False
    return all(isinstance(r,dict) and set(r)=={'label','sets','games','points'}
               and all(x is None or isinstance(x,str) and x.strip() for x in r.values()) for r in rows)

def observation_parts(value):
    if not isinstance(value, dict) or list(value) != ['scoreboard','event'] or not valid_score(value['scoreboard']):
        raise ValueError('Expected a score-first observation')
    return value['scoreboard'], value['event']

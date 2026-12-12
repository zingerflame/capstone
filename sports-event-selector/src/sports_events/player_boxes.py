"""Ground selector fine-tuning targets in the original three retrieved frames."""
import argparse
import csv
import json
import re
from pathlib import Path

from .espn_tennis import context_at, normalized
from .io import read_json
from .keyframes import VLM_SYSTEM


def match_context(timeline, spec, anchor):
    expected_source = (f"https://site.api.espn.com/apis/site/v2/sports/tennis/{spec['league']}"
                       f"/scoreboard?dates={spec['date']}&limit=1000")
    if timeline.get('source') != expected_source or not timeline.get('event_id') or not timeline.get('espn_code'):
        raise ValueError('ESPN league, date or competition provenance missing or mismatched')
    if {normalized(p) for p in timeline['players']} != {normalized(p) for p in spec['players']}:
        raise ValueError('ESPN participants differ from the video manifest')
    if spec.get('espn_code') is not None and str(spec['espn_code']) != str(timeline['espn_code']):
        raise ValueError('ESPN competition differs from the video manifest')
    return f"ESPN competition {timeline['espn_code']}, through the anchor: " + context_at(timeline, anchor)


def frame_boxes(record):
    """Use normalized xyxy so the coordinates also apply to resized frames."""
    w, h = record['width'], record['height']
    return [{'box_id': obj['track_id'], 'xyxy': [round(v / scale, 5)
             for v, scale in zip(obj['bbox'], (w, h, w, h))]}
            for obj in record['objects'] if obj['kind'] == 'person' and obj.get('track_id')]


def build(dataset, tracking, experiment, espn=None):
    specs = read_json(experiment / 'espn-matches.json')
    timelines = read_json(espn) if espn else None
    reviews = read_json(dataset / 'reviewed-player-boxes.json')
    with (dataset / 'provenance.csv').open() as stream:
        provenance = list(csv.DictReader(stream))
    pending = {}
    used = set()
    for split in ('train', 'validation', 'test'):
        path = dataset / f'{split}.jsonl'
        lines = path.read_text(encoding='utf-8').splitlines()
        rows = [r for r in provenance if r['split'] == split]
        if len(rows) != len(lines):
            raise ValueError(f'{split}: provenance count mismatch')
        references = {}
        for line in (experiment / 'v2' / f'{split}_vertex_v2-promptfix.jsonl').read_text().splitlines():
            parts = json.loads(line)['contents'][0]['parts']
            for i, part in enumerate(parts):
                if part.get('text','').startswith('player_information:'):
                    uri = parts[i+1]['fileData']['fileUri']
                    video = uri.split('/')[-2]
                    references.setdefault(video, {})[part['text']] = parts[i+1]
        updated = []
        for number, (line, row) in enumerate(zip(lines, rows), 1):
            window = row['selector_window']
            clip = window.rsplit('_', 1)[0]
            video = clip.split('_')[1]
            anchor = float(row['anchor_seconds'])
            frames = [int(row[f'frame{i}']) for i in (1, 2, 3)]
            if int(row['line']) != number or window in used:
                raise ValueError(f'Invalid provenance for {window}')
            used.add(window)
            record = json.loads(line)
            user, model = record['contents']
            images = [p for p in user['parts'] if '/frames/' in p.get('fileData', {}).get('fileUri','')]
            expected = [f'/{video}/{f:010d}.jpg' for f in frames]
            if len(images) != 3 or any(not p['fileData']['fileUri'].endswith(s) for p,s in zip(images,expected)):
                raise ValueError(f'Frame mismatch for {window}')
            first = user['parts'][0]['text']
            if abs(float(re.search(r'Anchor: ([\d.]+)', first)[1]) - anchor) > .00051:
                raise ValueError(f'Anchor mismatch for {window}')
            parts = [{'text':first.split(' Historical match context')[0]}]
            history = first.partition(' Historical match context')[2]
            if timelines is not None:
                parts.append({'text':match_context(timelines[video], specs[video], anchor)})
            elif history:
                parts.append({'text':'Historical match context'+history})
            else:
                parts.extend(p for p in user['parts'] if p.get('text','').startswith(('Historical match context','ESPN competition')))
            for label, image in sorted(references[video].items()):
                parts.extend([{'text':label}, image])
            report = read_json(tracking / clip / 'report.json')
            if Path(report['video'].replace('\\','/')).stem != video:
                raise ValueError(f'Wrong tracker video for {clip}')
            with (tracking / clip / 'frames.jsonl').open() as stream:
                selected = {r['source_frame']:r for r in map(json.loads, stream) if r['source_frame'] in frames}
            candidates = set()
            for i,(frame,image) in enumerate(zip(frames, images), 1):
                r = selected[frame]
                if r['frame_id'] != f"{report['source_sha256']}:{frame:010d}":
                    raise ValueError(f'Tracker source mismatch for {window}')
                boxes = frame_boxes(r)
                candidates.update(b['box_id'] for b in boxes)
                parts.extend([{'text':f"Frame {i}: {r['timestamp']:.3f} seconds. Retrieved person boxes (normalized xyxy): "+json.dumps(boxes)},image])
            answer = json.loads(model['parts'][0]['text'])
            event = answer['event']
            review = reviews[window]
            if review['name'] != event['name'] or review['frames'] != frames or review['source_sha256'] != report['source_sha256']:
                raise ValueError(f'Stale actor review for {window}')
            box = review['box_id']
            if box is not None and box not in candidates:
                raise ValueError(f'Actor box missing from {window}')
            event['box_id'] = box
            user['parts'] = parts
            model['parts'][0]['text'] = json.dumps(answer)
            record['systemInstruction']['parts'] = [{'text':VLM_SYSTEM}]
            updated.append(json.dumps(record))
        pending[path] = '\n'.join(updated)+'\n'
    if set(reviews) != used:
        raise ValueError('Review and proposal sets differ')
    for path, content in pending.items():
        path.write_text(content, encoding='utf-8', newline='\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--tracking', type=Path, required=True)
    parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--espn', type=Path, help='Verified timelines from sports_events.espn_tennis')
    build(**vars(parser.parse_args()))

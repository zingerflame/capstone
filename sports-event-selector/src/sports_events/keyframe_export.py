"""Rebuild the three-frame export from the project's verified Vertex20 assets."""
import argparse
import shutil
from pathlib import Path
import cv2
from .io import read_json, write_json
from .keyframes import keyframes
from .scoreboard import reviewed_score
from .vertex_dataset import SPLITS, render, sha, validate_export

# Reviewed lower thirds in the five-match TenniSet release, seconds from source start.
INTRODUCTIONS = {'V007': {'Tsonga': 88, 'Djokovic': 100},
                 'V010': {'Azarenka': 124, 'Williams': 160}}


def rebuild(source, videos, output):
    output.mkdir(parents=True, exist_ok=False)
    examples = read_json(source/'examples.json')
    eligible = []
    for e in examples:
        e['frames'] = keyframes(e['frames'], e['anchor_seconds'])
        middle = e['frames'][1]
        if reviewed_score(e['video_id'], middle, sha(source/middle['path'])) is not None:
            eligible.append(e)
    examples = eligible
    players = read_json(source/'players.json')
    for video in SPLITS:
        receipt = read_json(source/'receipts'/f'{video}.json')
        images = {}
        for e in examples:
            if e['video_id'] != video:
                continue
            for frame in e['frames']:
                rel = frame['path']
                if rel in images:
                    continue
                if sha(source/rel) != receipt['images'][rel]:
                    raise ValueError('Frame hash mismatch: '+rel)
                (output/rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source/rel, output/rel)
                images[rel] = receipt['images'][rel]
        write_json(output/'receipts'/f'{video}.json', {**receipt, 'images': images})
        for ref in players[video]:
            dest = output/ref['path']
            dest.parent.mkdir(parents=True, exist_ok=True)
            seconds = INTRODUCTIONS.get(video, {}).get(ref['name'])
            if seconds is None:
                if sha(source/ref['path']) != ref['sha256']:
                    raise ValueError('Reference digest mismatch')
                shutil.copyfile(source/ref['path'], dest)
                continue
            file = videos/(video+'.mp4')
            capture = cv2.VideoCapture(str(file))
            try:
                fps = capture.get(cv2.CAP_PROP_FPS)
                if not capture.set(cv2.CAP_PROP_POS_FRAMES, round(fps*seconds)):
                    raise ValueError('Cannot seek in '+str(file))
                ok, frame = capture.read()
                if not ok:
                    raise ValueError('Cannot read introduction')
            finally:
                capture.release()
            thumbnail = cv2.resize(frame,(768,432),interpolation=cv2.INTER_AREA)
            if not cv2.imwrite(str(dest),thumbnail):
                raise OSError(dest)
            name, rel = ref['name'], ref['path']
            ref.clear()
            ref.update(name=name, path=rel, reviewed=True, sha256=sha(dest), width=768,
                       height=432, source_video=video, source_frame=round(fps*seconds),
                       timestamp_seconds=seconds, identity_basis='Reviewed named broadcast close-up')
    write_json(output/'players.json', players)
    write_json(output/'examples.json', examples)
    shutil.copyfile(source/'label-review.json', output/'label-review.json')
    render(output, output/'players.json')
    validate_export(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source','videos','output'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    rebuild(args.source, args.videos, args.output)

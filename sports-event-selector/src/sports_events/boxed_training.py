"""Prepare tracking-box inputs without changing the original delta-filtered feed.

Tracks are anonymous, generated without event annotations, and scoped to a clip.
The detector/ReID remain frozen. Train the temporal selector with center20 after
preparation, then export with selector_vlm using the same prepared dataset.
"""
import argparse
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import time

import cv2
from .broadcast_tracking import TrackingConfig, run
from .io import read_json, write_json, fingerprint
from .learning import discover
from .vertex_dataset import sha

RECIPE = 'anonymous_tracking_boxes_v1'


def verify_export(export, dataset):
    """Audit staged JSONL against the prepared feed, not merely JSON syntax."""
    from collections import Counter
    from .vertex_dataset import validate_record, SPLITS
    export = Path(export)
    clips = {c['id']: (directory, c) for directory, c, _ in discover(dataset)}
    assets = read_json(export/'assets.json')
    examples = read_json(export/'examples.json')
    by_id = {e['id']: e for e in examples}
    if len(by_id) != len(examples): raise ValueError('Duplicate example ID')
    stats = Counter()
    for rel, digest in assets.items():
        if sha(export/rel) != digest: raise ValueError('Staged image hash mismatch')
    for example in examples:
        if example['split'] != SPLITS[example['video_id']]: raise ValueError('Match split leakage')
        if example['input_recipe'] != RECIPE: raise ValueError('Missing boxing recipe')
        directory, clip = clips[example['clip_id']]
        original = {f['source_frame']: f for f in clip['frames']}
        frames = example['frames']
        indices = [f['filtered_index_global'] for f in frames]
        if len(frames) != 20 or indices != list(range(indices[0], indices[0]+20)):
            raise ValueError('Not 20 consecutive delta-filtered frames')
        for frame in frames:
            source = original[frame['source_frame']]
            if frame['timestamp'] != source['broadcast_timestamp'] or frame['box_context'] != source['box_context']:
                raise ValueError('Source-frame context mismatch')
            if assets[frame['path']] != sha(directory/source['image']):
                raise ValueError('Export does not contain the prepared boxed image')
            stats['frame_occurrences'] += 1
            stats['boxed_frame_occurrences'] += bool(frame['box_context']['objects'])
    index = read_json(export/'line-index.json')
    prefix = read_json(export/'export-report.json')['gcs_prefix'].rstrip('/')+'/'
    counts = {}
    for split in ('train', 'validation', 'test'):
        rows = [json.loads(line) for line in (export/f'{split}.vertex.jsonl').read_text(encoding='utf-8').splitlines()]
        if len(rows) != len(index[split]): raise ValueError('JSONL line-index mismatch')
        for row, identifier in zip(rows, index[split]):
            validate_record(row)
            example = by_id[identifier]
            if example['split'] != split: raise ValueError('JSONL split mismatch')
            if json.loads(row['contents'][1]['parts'][0]['text']) != example['output']:
                raise ValueError('Target changed during rendering')
            uris = [part['fileData']['fileUri'] for part in row['contents'][0]['parts'] if 'fileData' in part]
            expected = [prefix+x['path'] for x in example['players']+example['frames']]
            if uris != expected: raise ValueError('Wrong image order or destination')
        counts[split] = len(rows)
    requests = [json.loads(line) for line in (export/'test-inputs.vertex.jsonl').read_text(encoding='utf-8').splitlines()]
    if {r['id'] for r in requests} != {e['id'] for e in examples if e['split']=='test'}:
        raise ValueError('Missing test proposal')
    if any(len(r['contents']) != 1 or r['contents'][0]['role'] != 'user' for r in requests):
        raise ValueError('Test request contains an answer')
    report = {'verified': True, 'assets': len(assets), 'examples': len(examples),
              'rows': counts, 'test_requests': len(requests), **dict(stats),
              'cloud_validation_performed': False}
    write_json(export/'verification.json', report)
    return report


def draw_boxes(image, record):
    """Use source-pixel coordinates, never ground-truth names/action labels."""
    h, w = image.shape[:2]
    if (w, h) != (record['width'], record['height']):
        raise ValueError('Tracking and selected image dimensions differ')
    canvas = image.copy()
    for obj in record['objects']:
        x1, y1, x2, y2 = obj['bbox']
        if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
            raise ValueError('Invalid source-pixel box')
        color = (0, 220, 255) if obj['kind'] == 'moving_object' else (70, 230, 70)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        label = obj.get('track_id') or 'motion?'
        if obj.get('observation') == 'held':
            label += '~'
        cv2.putText(canvas, label, (x1, max(12, y1-3)), cv2.FONT_HERSHEY_SIMPLEX, .4, color, 1)
    return canvas


def _prepare_clip(task):
    directory, original, output, tracking_root, config = task
    dest = output/original['id']
    receipt_path = dest/'boxing-receipt.json'
    if receipt_path.exists():
        receipt = read_json(receipt_path)
        for rel, digest in receipt['assets'].items():
            if sha(dest/rel) != digest:
                raise ValueError('Prepared asset changed: '+str(dest/rel))
        return receipt['summary']
    track_dir = tracking_root/original['id']
    start = original['frames'][0]['source_frame']
    end = original['frames'][-1]['source_frame']+1
    if not (track_dir/'report.json').exists():
        if track_dir.exists():
            # Preserve interrupted artifacts rather than mixing them with a retry.
            archive = track_dir.with_name(track_dir.name+'_interrupted_'+str(time.time_ns()))
            track_dir.rename(archive)
        run(original['source_video'], track_dir, start, end, config,
            verified_start_jpeg=directory/original['frames'][0]['image'])
    report = read_json(track_dir/'report.json')
    if (report['start_frame'], report['end_frame_exclusive']) != (start, end):
        raise ValueError('Tracking interval mismatch')
    if report['config'] != json.loads(json.dumps(asdict(config))):
        raise ValueError('Tracking configuration mismatch')
    if report['source_sha256'] != sha(original['source_video']):
        raise ValueError('Tracking source changed')
    lookup = {r['source_frame']: r for r in
              map(json.loads, (track_dir/'frames.jsonl').read_text(encoding='utf-8').splitlines())}
    clip = deepcopy(original)
    clip['input_recipe'] = RECIPE
    clip['tracking_report_sha256'] = sha(track_dir/'report.json')
    clip['tracking_manifest_sha256'] = sha(track_dir/'frames.jsonl')
    assets = {}; boxed = 0; boxes = 0
    for frame in clip['frames']:
        record = lookup[frame['source_frame']]
        if abs(record['timestamp']-frame['broadcast_timestamp']) > 1/original['source_fps']:
            raise ValueError('Original timestamp alignment mismatch')
        frame['box_context'] = {'camera_status': record['camera']['status'],
            'segment_id': record['segment_id'], 'objects': record['objects'],
            'track_scope': original['id']}
        image = cv2.imread(str(directory/frame['image']))
        if image is None:
            raise ValueError('Missing selected source image')
        canvas = draw_boxes(image, record)
        target = dest/frame['image']; target.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(target), canvas, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise IOError('Image write failed')
        board = dest/frame['scoreboard']; board.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(directory/frame['scoreboard'], board)
        for rel in (frame['image'], frame['scoreboard']): assets[rel] = sha(dest/rel)
        boxed += bool(record['objects']); boxes += len(record['objects'])
    write_json(dest/'clip.json', clip)
    shutil.copy2(directory/'annotations.json', dest/'annotations.json')
    assets['clip.json'] = sha(dest/'clip.json')
    assets['annotations.json'] = sha(dest/'annotations.json')
    summary = {'clip': clip['id'], 'split': clip['split'], 'frames': len(clip['frames']),
               'boxed_frames': boxed, 'boxes': boxes, 'tracking_seconds': report['elapsed_seconds']}
    write_json(receipt_path, {'assets': assets, 'summary': summary})
    print(json.dumps(summary), flush=True)
    return summary


def prepare(dataset, output, tracking_root, workers=1):
    if not 1 <= workers <= 4: raise ValueError("workers must be 1..4")
    output, tracking_root = Path(output), Path(tracking_root)
    # Detection on every original frame avoids stale held boxes in tuning images.
    config = TrackingConfig(detect_every=1)
    records = discover(dataset)
    protocol = {'recipe': RECIPE, 'dataset': str(Path(dataset).resolve()),
                'config': asdict(config),
                'clips': {c['id']: fingerprint(c) for _, c, _ in records}}
    protocol_path = output/'boxing-protocol.json'
    if protocol_path.exists() and read_json(protocol_path) != json.loads(json.dumps(protocol)):
        raise ValueError('Existing preparation has a different protocol')
    write_json(protocol_path, protocol)
    summaries = []
    started = time.monotonic()
    tasks = [(directory, clip, output, tracking_root, config) for directory, clip, _ in records]
    if workers == 1:
        summaries = [_prepare_clip(task) for task in tasks]
    else:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=workers) as pool:
            summaries = list(pool.map(_prepare_clip, tasks))
    write_json(output/'preparation.json', {'recipe': RECIPE, 'clips': summaries,
        'elapsed_seconds_this_invocation': time.monotonic()-started,
        'cloud_calls': 0, 'tracking': str(tracking_root.resolve()),
        'limitations': 'Existing short pilot clips only. No detector or ReID fine-tuning; no name binding or score OCR. Camera motion/unknown segments retain unboxed frames.'})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', default='data/tenniset_delta/clips')
    parser.add_argument('--output', default='data/tenniset_boxed/clips')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--tracking-root', default='runs/tenniset_boxed_tracking')
    args = parser.parse_args()
    prepare(args.dataset, args.output, args.tracking_root, args.workers)


if __name__ == '__main__':
    main()

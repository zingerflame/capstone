"""Reproduce local boxed-input selector training and Vertex dataset export.

Run from the repository root with sports_events installed. No cloud calls.
Existing preparation is integrity-checked and resumed; model/export destinations
must be fresh. Keep the test split out of subsequent Vertex tuning.
"""
import argparse
from pathlib import Path
import time
from types import SimpleNamespace
import torch
from sports_events.boxed_training import prepare, verify_export
from sports_events.center20 import train
from sports_events.io import read_json, write_json
from sports_events.selector_vlm import build


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--output', default='runs/tenniset_center20_boxed')
    parser.add_argument('--export', default='data/tenniset_selector_vlm_boxed')
    parser.add_argument('--gcs-prefix', default='gs://vlm_training_sportsdetection/boxed-selector-v1')
    args = parser.parse_args()
    torch.set_num_threads(4)
    started = time.monotonic()
    dataset = 'data/tenniset_boxed/clips'
    prepare('data/tenniset_delta/clips', dataset, 'runs/tenniset_boxed_tracking', args.workers)
    prepared = time.monotonic()
    train(dataset, args.output, 'data/pretrained/resnet18-f37072fd.pth',
          'data/tenniset_boxed_features', args.epochs, seed=17, profile='window_recall')
    trained = time.monotonic()
    build(SimpleNamespace(dataset=dataset, checkpoint=str(Path(args.output)/'model.pt'),
        labels='data/tenniset_events_v2/sequences.json', references='data/tenniset_vertex20',
        weights='data/pretrained/resnet18-f37072fd.pth', cache='data/tenniset_boxed_features',
        output=args.export, gcs_prefix=args.gcs_prefix))
    verification = verify_export(args.export, dataset)
    report = {'preparation_seconds_this_invocation': prepared-started,
        'training_and_evaluation_seconds': trained-prepared,
        'export_seconds': time.monotonic()-trained, 'cloud_calls': 0,
        'baseline': read_json('runs/tenniset_center20_recall/results.json') if Path('runs/tenniset_center20_recall/results.json').exists() else None,
        'boxed': read_json(Path(args.output)/'results.json'),
        'export': read_json(Path(args.export)/'export-report.json'),
        'verification': verification,
        'note': 'Reused pilot matches, not a new independent test. Frozen YOLOX/OSNet/ResNet; temporal selector trained locally. Vertex tuning has not been run.'}
    write_json(Path(args.output)/'comparison.json', report)
    print('Completed local training and boxed-image JSONL export.', flush=True)


if __name__ == '__main__':
    main()

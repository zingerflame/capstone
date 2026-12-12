"""Retrain the TenniSet temporal selector, preserving the active checkpoint."""
from pathlib import Path
import argparse
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"sports-event-selector/src"))
import torch
from sports_events.center20 import train

if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs",type=int,default=20)
    parser.add_argument("--output",type=Path,default=ROOT/"outputs/retrained")
    args = parser.parse_args()
    if args.output.resolve()==ROOT/"models":
        parser.error("Choose a separate training output directory.")
    torch.set_num_threads(4)
    train(ROOT/"data/tenniset_boxed/clips",args.output,ROOT/"models/resnet18-f37072fd.pth",
          ROOT/"data/tenniset_boxed_features",epochs=args.epochs,seed=17,
          source=ROOT/"data/sequences.json",profile="window_recall")

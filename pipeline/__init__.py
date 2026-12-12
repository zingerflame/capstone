"""Streaming TenniSet inference, sharing the research package in this checkout."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sports-event-selector" / "src"))

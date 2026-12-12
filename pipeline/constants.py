import json
import os
from pathlib import Path
from pydantic import BaseModel, Field
from . import ROOT

MODELS = ROOT / "models"
ENDPOINT = "projects/214431161041/locations/us/endpoints/8342249806634156032"
TUNED = "projects/214431161041/locations/us/models/5220023811843293184@1"
FALLBACK = "gemini-3.1-flash-lite"
CONFIG = json.loads((ROOT / ("credentials" if (ROOT/"credentials").exists() else "credentials.example")).read_text())
if CONFIG.get("adc_file"):
    os.environ.setdefault("GOOGLE_APPLICATION_CREDENTIALS", CONFIG["adc_file"])
PROJECT = os.getenv("GOOGLE_CLOUD_PROJECT", CONFIG["project"])
MATCHES = json.loads(Path(__file__).with_name("matches.json").read_text())

class Settings(BaseModel):
    video: Path
    seconds: float = Field(4, ge=.25, le=30)
    workers: int = Field(2, ge=1, le=8)
    parallel: int = Field(3, ge=1, le=12)
    match: str = ""
    offset: float = Field(0, ge=0, allow_inf_nan=False)
    espn: bool = False
    tts: bool = False
    detect_only: bool = False

class Frame(BaseModel):
    timestamp: float
    source_frame: int
    jpeg: bytes = Field(exclude=True, repr=False)

class Chunk(BaseModel):
    index: int
    fps: float
    frames: list[Frame]

class Box(BaseModel):
    box_id: str
    xyxy: tuple[float,float,float,float]

class Boxed(Frame):
    boxes: list[Box]

class ProcessedChunk(Chunk):
    frames: list[Boxed]

class Event(BaseModel):
    timestamp: float
    frames: list[Boxed] = Field(min_length=3, max_length=3)

class Context(BaseModel):
    timestamp: float
    text: str

class VLMInput(BaseModel):
    event: Event
    context: Context | None
    history: dict

class Stroke(BaseModel):
    name: str
    box_id: str | None
    action_base: str | None
    action_details: str | None
    consequence: str | None

class Score(BaseModel):
    player: str
    sets: int
    games: int
    points: str

class Change(BaseModel):
    timestamp_seconds: float
    from_score: list[Score] | None
    to_score: list[Score] | None

class VLMOutput(BaseModel):
    event: Stroke
    score: list[Score] | None
    play_by_play: str
    score_report: str | None
    previous_score: list[Score] | None
    score_changes: list[Change]

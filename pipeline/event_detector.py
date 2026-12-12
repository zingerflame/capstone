import math
import torch
from sports_events.pretrained import FeatureSelector, load_encoder, full_frame_tensor, feature_logits
from sports_events.center20 import decode_centers, keyframes
from .frame_processor import decode
from .constants import MODELS, Event, ProcessedChunk

class EventDetector:
    """One ordered decoder per video. Retain 19 frames for crossing windows."""
    def __init__(self):
        state = torch.load(MODELS/"model.pt",map_location="cpu",weights_only=True)
        self.state = state
        self.model = FeatureSelector(motion=state["motion"],width=state["width"])
        self.model.load_state_dict(state["model"])
        self.model.eval()
        self.encoder = load_encoder(MODELS/"resnet18-f37072fd.pth")
        self.tail, self.features = [], None
        self.count, self.last = 0, -3

    @torch.inference_mode()
    def detect(self, chunk: ProcessedChunk) -> list[Event]:
        rows = self.tail + chunk.frames
        offset = self.count - len(self.tail)
        parts = [] if self.features is None else [self.features]
        for i in range(len(self.tail),len(rows),32):
            batch = rows[i:i+32]
            scene = self.encoder(torch.stack([full_frame_tensor(decode(f)) for f in batch]))
            # Training uses a missing scoreboard vector, presence bit and frame delta.
            metadata = torch.zeros(len(batch),130)
            for j,f in enumerate(batch):
                if i+j:
                    metadata[j,-1] = min(2, f.timestamp-rows[i+j-1].timestamp)
            parts.append(torch.cat([scene,metadata],dim=1))
        x = torch.cat(parts)
        self.tail, self.features = rows[-19:], x[-19:].clone()
        self.count += len(chunk.frames)
        if len(rows)<20:
            return []
        probs = feature_logits(self.model,x)[0].sigmoid().numpy()
        s = self.state
        budget = math.ceil(s["event_rate"]*len(chunk.frames)*s["budget_factor"])
        decoded = decode_centers(probs,len(rows),s["threshold"],s["consensus"],budget)
        events = []
        for ids in decoded["event_sequences"]:
            start = offset + ids[0]
            if start-self.last < 3:
                continue
            self.last = start
            anchor = (rows[ids[9]].timestamp + rows[ids[10]].timestamp)/2
            chosen = keyframes([dict(timestamp=rows[i].timestamp,frame=rows[i]) for i in ids],anchor)
            events.append(Event(timestamp=anchor,frames=[r["frame"] for r in chosen]))
        return events

import threading
import cv2
import numpy as np
from sports_events.video import filtered_frames
from sports_events.broadcast_tracking import Detector, Appearance, Tracker
from sports_events.boxed_training import draw_boxes
from sports_events.player_boxes import frame_boxes
from .constants import MODELS, Chunk, Frame, Boxed, ProcessedChunk

def encode(image):
    ok, data = cv2.imencode(".jpg", image)
    if not ok:
        raise ValueError("JPEG encoding failed")
    return data.tobytes()

def decode(frame):
    return cv2.imdecode(np.frombuffer(frame.jpeg, np.uint8), cv2.IMREAD_COLOR)

class FrameProcessor:
    def __init__(self):
        self.local = threading.local()

    def chunks(self, settings):
        if settings.video.suffix.lower() != ".mp4":
            raise ValueError("Select an MP4 file")
        capture = cv2.VideoCapture(str(settings.video))
        try:
            fps = capture.get(cv2.CAP_PROP_FPS)
            frames, index = [], 0
            # One continuous filter preserves the delta baseline across cuts in the queue.
            for image, source, t in filtered_frames(capture):
                if frames and t >= (index+1)*settings.seconds:
                    yield Chunk(index=index, fps=fps, frames=frames)
                    index, frames = int(t/settings.seconds), []
                frames.append(Frame(timestamp=t+settings.offset, source_frame=source, jpeg=encode(image)))
            if frames:
                yield Chunk(index=index, fps=fps, frames=frames)
        finally:
            capture.release()

    def process(self, chunk: Chunk) -> ProcessedChunk:
        if not hasattr(self.local, "detector"):
            self.local.detector = Detector(MODELS/"object_detection_yolox_2022nov.onnx")
            self.local.encoder = Appearance(MODELS/"osnet_x0_25_msmt17.pth")
        result = []
        tracker = Tracker(round(.6*chunk.fps))
        previous = None
        for frame in chunk.frames:
            image = decode(frame)
            h,w = image.shape[:2]
            dets = self.local.detector(image)
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            for obj in dets:
                x,y,r,b = obj["bbox"]
                obj["moving"] = previous is not None and bool(
                    (cv2.absdiff(previous[y:b,x:r],gray[y:b,x:r]) > 25).mean() > .015)
            previous = gray
            features = self.local.encoder(image, [o["bbox"] for o in dets])
            objects = tracker.update(dets, features, frame.source_frame, chunk.index)
            for obj in objects:
                obj["track_id"] = f"c{chunk.index}_" + obj["track_id"]
            record = dict(width=w,height=h,objects=objects)
            result.append(Boxed(**frame.model_dump(), jpeg=encode(draw_boxes(image,record)),
                                boxes=frame_boxes(record)))
        return ProcessedChunk(index=chunk.index, fps=chunk.fps, frames=result)

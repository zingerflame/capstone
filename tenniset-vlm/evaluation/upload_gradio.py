"""Gradio upload path for the boxed TenniSet selector and direct Vertex models."""
import base64
import hashlib
import math
import json
import os
from sports_events.core import valid_windows
import tempfile
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import torch

import commentary_audio
import direct_vertex as vlm
from score_history import PROMPT, SCHEMA, ScoreHistory
from sports_events import broadcast_tracking, center20
from sports_events.boxed_training import draw_boxes
from sports_events.player_boxes import frame_boxes
from sports_events.pretrained import FeatureSelector, extract_features, load_encoder
from sports_events.video import filtered_frames

HERE = Path(__file__).resolve().parent
PILOT = Path(os.environ["SPORTS_RESEARCH_ROOT"])
WEIGHTS = PILOT / "data/pretrained"
CHECKPOINT = HERE.parent / "selector/model.pt"
MODELS = {
    "Direct VLM": vlm.DIRECT_VLM_MODEL,
    "Event-first direct VLM": "projects/214431161041/locations/us/models/3582120922363985920@1",
}


def write_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write {path.name}")


def select_windows(video, directory):
    capture = cv2.VideoCapture(str(video))
    rows = []
    try:
        for image, source, timestamp in filtered_frames(capture):
            index = len(rows)
            filename = f"{index}.jpg"
            write_image(directory / filename, image)
            rows.append(dict(index=index, source_frame=source, timestamp=timestamp,
                             broadcast_timestamp=timestamp, filtered_index_global=index,
                             image=filename, scoreboard="blank.jpg"))
    finally:
        capture.release()
    if len(rows) < 20:
        return []
    write_image(directory / "blank.jpg", np.zeros((32, 96, 3), np.uint8))
    tracks = directory / "tracking"
    # The notebook training recipe estimates tracks on source video, then joins
    # boxes to delta-retained frames by exact source index before DL inference.
    broadcast_tracking.run(video, tracks, config=broadcast_tracking.TrackingConfig(detect_every=1),
                           detector_weights=WEIGHTS/"object_detection_yolox_2022nov.onnx",
                           appearance_weights=WEIGHTS/"osnet_x0_25_msmt17.pth")
    retained = {row["source_frame"]: row for row in rows}
    with (tracks / "frames.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            row = retained.get(record["source_frame"])
            if row is not None:
                path = directory / row["image"]
                write_image(path, draw_boxes(cv2.imread(str(path)), record))
                row["boxes"] = frame_boxes(record)
    if any("boxes" not in row for row in rows):
        raise ValueError("Tracking and filtered frame indices differ.")
    clip = {"id":"upload","scoreboard_roi":None,"frames":rows}
    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    model = FeatureSelector(motion=state["motion"], width=state["width"])
    model.load_state_dict(state["model"])
    encoder = load_encoder(WEIGHTS/"resnet18-f37072fd.pth")
    features = extract_features(directory, clip, encoder, directory/"features")
    # Batch temporal inference while keeping one global vote and event budget.
    ids, valid = valid_windows(len(rows))
    with torch.inference_mode():
        model.eval()
        probs = [model(features[ids[i:i+256]], torch.as_tensor(valid[i:i+256])).sigmoid().numpy()
                 for i in range(0,len(ids),256)]

    budget = math.ceil(state["event_rate"] * len(rows) * state["budget_factor"])
    result = center20.decode_centers(np.concatenate(probs),len(rows),state["threshold"],state["consensus"],budget)
    windows = []
    for indices, center in zip(result["event_sequences"],result["event_centers"]):
        anchor = float(np.interp(center, np.arange(len(rows)), [row["timestamp"] for row in rows]))
        windows.append((anchor, center20.keyframes([rows[i] for i in indices],anchor)))
    return windows


def image_part(path):
    return {"inlineData":{"mimeType":"image/jpeg","data":base64.b64encode(path.read_bytes()).decode("ascii")}}


def infer(video, mode, references, context):
    if not video:
        raise gr.Error("Upload a tennis video first.")
    results = []
    model = MODELS[mode]
    yield "Selecting event windows from the upload…", "", [], ""
    with tempfile.TemporaryDirectory(prefix="tenniset-upload-") as tmp:
        directory = Path(tmp)
        reference_parts = []
        for i, reference in enumerate(references or []):
            image = cv2.imread(str(reference))
            if image is None:
                raise gr.Error("Could not decode a reference image.")
            path = directory / f"reference-{i}.jpg"
            write_image(path, image)
            reference_parts.extend([{"text":"Court reference: "+Path(reference).stem},image_part(path)])
        windows = select_windows(video, directory)
        if not windows:
            yield "No event windows selected by the DL model.", "", [], ""
            return
        yield f"{len(windows)} windows selected. Connecting to Vertex…", "", [], ""
        endpoint = vlm.resolve_endpoint(model)
        history = ScoreHistory()
        for index,(anchor,frames) in enumerate(sorted(windows,key=lambda w:w[0]),1):
            parts = [{"text":f"Anchor: {anchor:.3f} seconds in the uploaded video."}]
            if context and context.strip():
                parts.append({"text":"Supplied match context: "+context.strip()})
            parts.extend(reference_parts)
            for number,row in enumerate(frames,1):
                caption = (f"Frame {number} | {row['timestamp']:.3f} s | source frame {row['source_frame']} | "
                           f"person boxes (normalized xyxy): {json.dumps(row['boxes'])}")
                parts.extend([{"text":caption},image_part(directory/row["image"])])
            parts.extend(history.parts())
            body = {"systemInstruction":{"parts":[{"text":PROMPT}]},
                    "contents":[{"role":"user","parts":parts}],
                    "generationConfig":{"temperature":0,"responseMimeType":"application/json",
                                        "responseSchema":SCHEMA,"maxOutputTokens":4096}}
            key = hashlib.sha256(json.dumps([model,endpoint,body],sort_keys=True).encode()).hexdigest()
            cache = HERE/"runs"/"upload-direct"/(key+".json")
            if cache.is_file():
                value = json.loads(cache.read_text(encoding="utf-8"))
            else:
                raw = vlm.vertex(endpoint.split("/")[3],endpoint+":generateContent",body)
                value = json.loads(vlm.response_text(raw))
                cache.parent.mkdir(parents=True,exist_ok=True)
                with tempfile.NamedTemporaryFile(mode="w",encoding="utf-8",dir=cache.parent,delete=False) as out:
                    json.dump(value,out,ensure_ascii=False)
                os.replace(out.name,cache)
            value = history.apply(value,round(anchor,3))
            results.append({"timestamp":round(anchor,3),"source_frames":[f["source_frame"] for f in frames],
                            "model":model,**value})
            transcript = "\n".join(f"[{r['timestamp']:.2f}s] {r['commentary']}" for r in results)
            audio_link = commentary_audio.register(video, results) if index == len(windows) else ""
            yield f"{index} of {len(windows)} events processed.", transcript, list(results), audio_link


def build_app():
    with gr.Blocks() as upload:
        gr.Markdown("## Tennis video commentary")
        video = gr.File(label="Upload tennis video",file_types=["video"],type="filepath")
        mode = gr.Dropdown(list(MODELS),value="Direct VLM",label="Notebook model")
        with gr.Accordion("Match context and player references",open=False):
            references = gr.File(label="Player reference images (use player names as filenames)",
                                 file_count="multiple",file_types=["image"],type="filepath")
            context = gr.Textbox(label="Match context or ESPN summary (optional)")
        submit = gr.Button("Run DL selector and direct VLM",variant="primary")
        status = gr.Textbox(label="Progress",interactive=False)
        commentary = gr.Textbox(label="Timestamped commentary",interactive=False,lines=6)
        events = gr.JSON(label="Direct VLM results")
        narration = gr.HTML(label="Gemini narration")
        submit.click(infer,[video,mode,references,context],[status,commentary,events,narration],concurrency_limit=1)
    try:
        from Launcher import build_app as pilot_app
    except ModuleNotFoundError as exc:
        if exc.name == 'Launcher':
            return upload
        raise
    return gr.TabbedInterface([upload,pilot_app(str(PILOT))],["Upload video","Original pilot and ESPN"],
                              title="Sports commentary")


def create_server():
    from fastapi import FastAPI
    app = FastAPI()
    app.include_router(commentary_audio.router)
    return gr.mount_gradio_app(app, build_app().queue(), path="/",
                               allowed_paths=[str(PILOT/"data/tenniset_selector_vlm/assets")])


if __name__ == "__main__":
    import threading
    import webbrowser
    import uvicorn

    server = create_server()
    port = int(os.environ.get("GRADIO_SERVER_PORT", "7860"))
    threading.Timer(1.5, webbrowser.open, args=(f"http://127.0.0.1:{port}",)).start()
    uvicorn.run(server, host="127.0.0.1", port=port)

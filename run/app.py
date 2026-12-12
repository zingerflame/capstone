"""Local Gradio front end. Run from the checkout with python run/app.py."""
import os
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED","False")
os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH","")
import gradio as gr
from pipeline.pipeline import Settings, MATCHES, stream
from pipeline.frame_processor import decode

async def run(video,match,offset,seconds,workers,parallel,espn,tts,local):
    if not video:
        raise gr.Error("Upload an MP4 to begin.")
    if espn and not match:
        raise gr.Error("Choose a matching broadcast for ESPN.")
    cfg = Settings(video=video,match=match,offset=offset,seconds=seconds,workers=workers,
                   parallel=parallel,espn=espn,tts=tts,detect_only=local)
    transcript, arrivals, warnings = [], [], []
    frames = events = 0
    yield "Loading the local models…", [], "", "", None, None
    async for kind,t,value in stream(cfg):
        audio, gallery, detail = gr.skip(), gr.skip(), gr.skip()
        if kind=="frames":
            frames += len(value.frames)
            if not events:
                gallery = [(decode(value.frames[0])[:,:,::-1],f"{t:.2f}s")]
        elif kind=="event":
            events += 1
            gallery = [(decode(f)[:,:,::-1], f"{f.timestamp:.2f}s") for f in value.frames]
            detail = value.model_dump()
        elif kind=="espn":
            detail = {"anchor":t,"context":value.model_dump() if value else None}
        elif kind=="polls":
            if value["errors"]:
                warnings.append(f"{len(value['errors'])} ESPN requests unavailable")
        elif kind=="commentary":
            raw,model = value
            arrivals.append(f"[{t:.2f}] {raw.play_by_play}")
            detail = dict(model=model,anchor=t,**raw.model_dump())
        elif kind=="line":
            transcript.append(f"[{t:.2f}] {value}")
        elif kind=="error":
            warnings.append(f"[{t:.2f}] {value}")
        elif kind=="audio":
            audio = value
        status = f"{frames} retained frames · {events} events · {len(transcript)} lines"
        yield status+"\n"+"\n".join(warnings[-3:]),gallery,"\n".join(arrivals),"\n".join(transcript),detail,audio
    yield "Finished · "+status+"\n"+"\n".join(warnings[-3:]), *[gr.skip() for _ in range(5)]

def build_app():
    with gr.Blocks(title="Court commentary") as app:
        gr.Markdown("# Court commentary\nUpload a tennis broadcast to follow the play. Select local detection to keep frames on this computer.")
        with gr.Row():
            with gr.Column():
                video = gr.File(label="MP4 broadcast",file_types=[".mp4"],type="filepath")
                match = gr.Dropdown([("Unlisted video","")]+[(k+" · "+" / ".join(v["players"]),k)
                                    for k,v in MATCHES.items()],value="",label="Match and player references")
                offset = gr.Number(label="Start in original broadcast (seconds)",value=0,minimum=0)
                with gr.Row():
                    espn = gr.Checkbox(label="ESPN")
                    tts = gr.Checkbox(label="Gemini speech")
                local = gr.Checkbox(label="Local detection only (skip all cloud calls)")
                with gr.Accordion("Processing",open=False):
                    seconds = gr.Slider(1,30,value=4,step=1,label="Chunk duration (seconds)")
                    workers = gr.Slider(1,8,value=2,step=1,label="Frame workers")
                    parallel = gr.Slider(1,12,value=3,step=1,label="Concurrent VLM requests")
                start = gr.Button("Start commentary",variant="primary")
                stop = gr.Button("Stop")
            with gr.Column(scale=2):
                status = gr.Textbox(label="Progress",interactive=False)
                gallery = gr.Gallery(label="Selected frames",columns=3,rows=1,height=220)
                audio = gr.Audio(label="Ordered narration",streaming=True,autoplay=True)
                transcript = gr.Textbox(label="In match order",lines=7,autoscroll=True)
                arrivals = gr.Textbox(label="As generated",lines=3,autoscroll=True)
                detail = gr.JSON(label="Latest observation")
        job = start.click(run,[video,match,offset,seconds,workers,parallel,espn,tts,local],
                          [status,gallery,arrivals,transcript,detail,audio],api_name=False)
        stop.click(fn=None,cancels=[job])
    return app

if __name__=="__main__":
    build_app().queue().launch(server_name="127.0.0.1",share=False,inbrowser=True)

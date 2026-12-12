"""Run with python -m pipeline.pipeline VIDEO.mp4 [options]."""
import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    __package__ = "pipeline"

from .constants import MATCHES, Settings, VLMInput
from .frame_processor import FrameProcessor
from .event_detector import EventDetector
from .espn import ESPNModule
from .commentary_generator import CommentaryGenerator, History
from .text_to_speech import TextToSpeech

async def stream(settings: Settings, *, processor=None, detector=None, espn=None, generator=None, speaker=None):
    """Yield observations as they arrive and final narration in video order."""
    import cv2
    import torch
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    cfg = settings
    if cfg.match and cfg.match not in MATCHES:
        raise ValueError("Unknown match ID. Add a match to pipeline/matches.json.")
    if cfg.detect_only:
        cfg = cfg.model_copy(update={'tts':False, 'espn':False})
    if cfg.espn and not cfg.match:
        raise ValueError("Select the ESPN match corresponding to this video.")
    processor = processor or FrameProcessor()
    detector = detector or EventDetector()
    generator = generator or CommentaryGenerator(cfg.match)
    speaker = speaker or TextToSpeech()
    if cfg.espn:
        espn = espn or ESPNModule(MATCHES[cfg.match])
    history = History()
    output = asyncio.Queue(maxsize=32)
    chunks = asyncio.Queue(maxsize=cfg.workers)
    ordered = asyncio.Queue(maxsize=2*cfg.parallel)
    speech = asyncio.Queue(maxsize=16)
    limit = asyncio.Semaphore(cfg.parallel)
    loop = asyncio.get_running_loop()
    pool = ThreadPoolExecutor(cfg.workers)
    reader = ThreadPoolExecutor(1)

    async def read():
        source = processor.chunks(cfg)
        try:
            while True:
                chunk = await loop.run_in_executor(reader,next,source,None)
                if chunk is None:
                    break
                await chunks.put(loop.run_in_executor(pool,processor.process,chunk))
        finally:
            await loop.run_in_executor(reader,source.close)
        await chunks.put(None)

    async def describe(event):
        t = event.timestamp
        try:
            context = None
            if cfg.espn:
                context = await espn.lookup(t)
                await output.put(("espn",t,context))
            async with limit:
                item = VLMInput(event=event,context=context,history=history.snapshot())
                value,model = await asyncio.to_thread(generator.generate,item)
            await output.put(("commentary",t,(value,model)))
            return value
        except Exception as exc:
            await output.put(("error",t,str(exc)))
            return None

    async def detect(group):
        while (job := await chunks.get()) is not None:
            batch = await job
            await output.put(("frames",batch.frames[0].timestamp,batch))
            for event in await asyncio.to_thread(detector.detect,batch):
                await output.put(("event",event.timestamp,event))
                if not cfg.detect_only:
                    await ordered.put((event.timestamp,group.create_task(describe(event))))
        await ordered.put(None)

    async def commit():
        while (job := await ordered.get()) is not None:
            t,future = job
            value = await future
            if value is not None:
                text = history.commit(t,value)
                if text:
                    await output.put(("line",t,text))
                    if cfg.tts:
                        await speech.put((t,text))
        await speech.put(None)

    async def narrate():
        while (job := await speech.get()) is not None:
            t,text = job
            try:
                wav = await asyncio.to_thread(speaker.say,text)
                await output.put(("audio",t,wav))
            except Exception as exc:
                await output.put(("error",t,f"TTS: {exc}"))

    async def run():
        async with asyncio.TaskGroup() as group:
            group.create_task(read())
            group.create_task(detect(group))
            group.create_task(commit())
            group.create_task(narrate())
        if cfg.espn:
            if espn.pending:
                await asyncio.gather(*espn.pending)
            await output.put(("polls",0,dict(cache=espn.cache,errors=espn.errors)))

    task = asyncio.create_task(run())
    try:
        while not task.done() or not output.empty():
            get = asyncio.create_task(output.get())
            try:
                await asyncio.wait({get,task},return_when=asyncio.FIRST_COMPLETED)
                if get.done():
                    yield get.result()
            finally:
                get.cancel()
        await task
    finally:
        task.cancel()
        await asyncio.gather(task,return_exceptions=True)
        if cfg.espn:
            for poll in espn.pending:
                poll.cancel()
        reader.shutdown(wait=False,cancel_futures=True)
        pool.shutdown(wait=False,cancel_futures=True)

async def cli(cfg):
    import json
    import tempfile
    audio = ThreadPoolExecutor(1)
    def play(path):
        if sys.platform == "win32":
            import winsound
            winsound.PlaySound(str(path),winsound.SND_FILENAME)
        else:
            import sounddevice as sd
            import soundfile as sf
            samples, rate = sf.read(path)
            sd.play(samples,rate,blocking=True)
    jobs = []
    folder = Path(tempfile.mkdtemp(dir=Path("outputs").resolve())) if cfg.tts or cfg.espn else None
    if folder:
        print(f"Run files: {folder}")
    async for kind,t,data in stream(cfg):
        if kind=="audio":
            path = folder/f"{t:012.4f}.wav"
            path.write_bytes(data)
            jobs.append(audio.submit(play,path))
        elif kind=="polls":
            (folder/"espn.json").write_text(json.dumps(data,default=lambda x:x.model_dump(),indent=2))
        else:
            if kind=="frames":
                data = f"{len(data.frames)} retained"
            elif kind=="event":
                data = [f.source_frame for f in data.frames]
            elif kind=="commentary":
                data = f"{data[0].play_by_play} [{data[1]}]"
            print(f"{t:9.3f} {kind}: {data}",flush=True)
    audio.shutdown()
    for job in jobs:
        job.result()

if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video",type=Path)
    parser.add_argument("--match",choices=list(MATCHES),default="")
    parser.add_argument("--offset",type=float,default=0)
    parser.add_argument("--seconds",type=float,default=4)
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--parallel",type=int,default=3)
    for flag in ("espn","tts","detect-only"):
        parser.add_argument("--"+flag,action="store_true")
    cfg = Settings(**vars(parser.parse_args()))
    Path("outputs").mkdir(exist_ok=True)
    asyncio.run(cli(cfg))

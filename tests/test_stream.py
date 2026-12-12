import asyncio
import time
import threading
from types import SimpleNamespace
from pipeline.pipeline import stream
from pipeline.constants import Settings, Context, Event, Boxed, VLMOutput, VLMInput
from pipeline.espn import ESPNModule
from pipeline.commentary_generator import CommentaryGenerator, History

def event(t):
    return Event(timestamp=t,frames=[Boxed(timestamp=t+i/10,source_frame=i,jpeg=b"x",boxes=[]) for i in range(3)])

def answer(t):
    return VLMOutput(event=dict(name="A",box_id=None,action_base="serve",action_details=None,consequence=None),
        score=None,play_by_play=f"Serve {t}",score_report=None,previous_score=None,score_changes=[])

def test_deadline_and_late_store():
    async def scenario():
        api=ESPNModule({})
        api.cache={k:Context(timestamp=k,text=str(k)) for k in (1,3,9)}
        def slow(t):
            time.sleep(1.35)
            return Context(timestamp=t,text="late")
        api.poll=slow
        start=time.monotonic()
        assert (await api.lookup(4)).timestamp==3
        assert .95 <= time.monotonic()-start < 1.30
        await asyncio.gather(*api.pending)
        assert api.cache[4].text=="late"
    asyncio.run(scenario())

def test_async_text_ordered_voice_and_failure():
    barrier=threading.Barrier(2,timeout=5)
    class Processor:
        def chunks(self,cfg):
            yield from (1,2)
        def process(self,n):
            barrier.wait()
            if n==1:
                time.sleep(.05)
            return SimpleNamespace(frames=[event(n)],index=n)
    class Generator:
        def generate(self,item):
            t=item.event.timestamp
            if t==1:
                time.sleep(.2)
            if t==3:
                raise ValueError("offline")
            return answer(t),"mock"
    spoken=[]
    async def scenario():
        cfg=Settings(video="test.mp4",tts=True,parallel=4)
        detector=SimpleNamespace(detect=lambda b:[event(b.index*2-1),event(b.index*2)])
        speaker=SimpleNamespace(say=lambda s:spoken.append(s) or s.encode())
        return [(k,t) async for k,t,_ in stream(cfg,processor=Processor(),detector=detector,
                                               generator=Generator(),speaker=speaker)]
    results=asyncio.run(scenario())
    assert [t for k,t in results if k=="event"]==[1,2,3,4]
    assert results.index(("commentary",2)) < results.index(("commentary",1))
    assert ("error",3) in results
    assert [t for k,t in results if k=="audio"]==[1,2,4]
    assert spoken==["Serve 1.0","Serve 2.0","Serve 4.0"]

def test_fallback_and_references():
    for match in ("V006","V007","V008","V009","V010"):
        gen=CommentaryGenerator(match)
        assert len(gen.parts) in (1,5)
    def fake(url,body):
        if "/endpoints/" in url:
            raise RuntimeError("unavailable")
        assert "gemini-3.1-flash-lite" in url
        assert "future" not in str(body)
        return answer(2)
    gen.request=fake
    item=VLMInput(event=event(2),context=Context(timestamp=3,text="future"),history=History().snapshot())
    assert gen.generate(item)[1]=="gemini-3.1-flash-lite"

def test_score_before_serve_and_deduplication():
    history=History()
    value=answer(1)
    from pipeline.constants import Score
    value.score=[Score(player=name,sets=0,games=0,points="0") for name in ("A","B")]
    history.commit(1,value)
    value.score[0].points="15"
    text=history.commit(2,value)
    assert text.index("15")<text.index("Serve")
    assert history.score["score_changes"][0]["timestamp_seconds"]==2
    assert history.commit(3,value)=="Serve 1"
    assert history.commit(4,value)==""

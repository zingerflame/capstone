"""Local launcher demo. Nothing launches or consumes API credits at import time."""
import argparse
import json
import os
from pathlib import Path

from launcher_pipeline import load_pilot, verify_selector, regenerate, espn_lookup, espn_commentary
from gemini_speech import speak, DEFAULT_MODEL

HERE=Path(__file__).resolve().parent


def build_app(research_root=''):
    os.environ.setdefault('GRADIO_ANALYTICS_ENABLED','False')
    import gradio as gr
    def replay(root, live, vlm, llm, project):
        rows=load_pilot(root)
        verification=verify_selector(root,rows)
        if live: rows=regenerate(root,rows,vlm,llm,project)
        gallery=[];events=[];lines=[]
        for row in rows:
            e=row['example']
            gallery.extend((str(Path(root)/'data/tenniset_selector_vlm'/f['path']),
                            f"{e['id']} · frame {f['source_frame']} · {f['timestamp']:.2f}s") for f in e['frames'])
            events.append({'center_seconds':e['center_seconds'],'event':row['event']})
            lines.append(f"[{e['center_seconds']:.2f}s] {row['commentary']}")
        mode='Fresh VLM + LLM responses' if live else 'Recorded VLM + LLM responses from the original pilot; not ground truth'
        return gallery,events,'\n'.join(lines),' '.join(r['commentary'] for r in rows),mode+'\n'+json.dumps(verification)

    def speech(text,model,voice):
        try:
            return speak(text,HERE/'demo-output/audio',model,voice)
        except (ValueError,RuntimeError) as exc:
            raise gr.Error(str(exc)) from None

    def lookup(sport,event,timestamp,live):
        context=espn_lookup(sport,event,timestamp,live)
        # A deterministic fixture preview is clearly marked, never called an LLM result.
        text=' '.join(p['text'] for p in context['plays'])
        return context,text

    with gr.Blocks(title='Sports commentary pipeline demo') as app:
        gr.Markdown('# Sports commentary demo\nOriginal selector → event interpretation → commentary → Gemini speech')
        gr.Markdown('Cached replay is free. **Regenerate** and **Speak** make paid calls. Player names in recorded predictions may be wrong. Audio is generated on demand, not synchronized live narration.')
        with gr.Accordion('Model settings',open=False):
            project=gr.Textbox(value='gen-lang-client-0084130013',label='Vertex project (tuned models)')
            vlm=gr.Textbox(value='projects/214431161041/locations/us/endpoints/4910225415601127424',label='Event VLM')
            llm=gr.Textbox(value='projects/214431161041/locations/us/endpoints/8459061921969078272',label='Commentary LLM')
            espn_llm=gr.Textbox(value='gemini-3.5-flash-lite',label='ESPN commentary model (same default as main)')
            tts=gr.Textbox(value=DEFAULT_MODEL,label='Gemini API speech model')
            voice=gr.Dropdown(['Kore','Puck','Aoede','Charon'],value='Kore',label='Voice')
        with gr.Tab('Original tennis pilot'):
            gr.Markdown('Reruns the unchanged DL checkpoint on one prepared test clip, then shows its first three 20-frame windows. Cached predictions are replayed unless fresh generation is enabled.')
            root=gr.Textbox(value=research_root,label='Local sports-event-selector folder containing data/ and runs/')
            live=gr.Checkbox(value=False,label='Regenerate VLM and LLM responses (up to 6 paid calls)')
            run=gr.Button('Run original pipeline demo',variant='primary')
            status=gr.Textbox(label='Execution record')
            gallery=gr.Gallery(label='DL-selected frames in order',columns=5,height=360)
            events=gr.JSON(label='VLM events')
            transcript=gr.Textbox(label='Timestamped commentary',lines=5)
            spoken=gr.Textbox(label='Text to speak (editable)',lines=3)
            say=gr.Button('Speak commentary with Gemini (paid)')
            audio=gr.Audio(label='Generated commentary',type='filepath')
            receipt=gr.JSON(label='Speech timing and usage')
            run.click(replay,[root,live,vlm,llm,project],[gallery,events,transcript,spoken,status],concurrency_limit=1)
            say.click(speech,[spoken,tts,voice],[audio,receipt],concurrency_limit=1)
        with gr.Tab('ESPN match clock'):
            gr.Markdown('A separate NBA example from main’s ESPN feed. Enter a game clock explicitly; this is not an alignment to the tennis footage. No future score or final box score is passed to the LLM.')
            with gr.Row():
                sport=gr.Textbox(value='nba',label='Sport key')
                event=gr.Textbox(value='401909938',label='ESPN event ID')
                timestamp=gr.Textbox(value='Q1 10:38',label='Game clock or timezone-explicit ISO time')
            live_espn=gr.Checkbox(value=False,label='Fetch current ESPN data instead of cached fixture')
            retrieve=gr.Button('Retrieve timestamp context')
            context=gr.JSON(label='Relevant plays and score')
            espn_text=gr.Textbox(label='Play text preview / generated commentary',lines=5)
            narrate=gr.Button('Generate LLM commentary (one paid call)')
            espn_say=gr.Button('Speak with Gemini (paid)')
            espn_audio=gr.Audio(label='ESPN commentary audio',type='filepath')
            espn_receipt=gr.JSON(label='Speech timing and usage')
            retrieve.click(lookup,[sport,event,timestamp,live_espn],[context,espn_text])
            narrate.click(espn_commentary,[context,espn_llm,project],espn_text,concurrency_limit=1)
            espn_say.click(speech,[espn_text,tts,voice],[espn_audio,espn_receipt],concurrency_limit=1)
    return app


def main():
    from dotenv import load_dotenv
    load_dotenv(HERE/'.env')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--research-root',default=os.getenv('SPORTS_RESEARCH_ROOT',''))
    parser.add_argument('--port',type=int,default=7860)
    args=parser.parse_args()
    # Only the local machine is served; do not expose the API key through a public share.
    assets=Path(args.research_root).resolve()/'data/tenniset_selector_vlm/assets'
    build_app(args.research_root).queue().launch(server_name='127.0.0.1',server_port=args.port,share=False,
        allowed_paths=[str(assets),str(HERE/'demo-output')])


if __name__=='__main__':main()

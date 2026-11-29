# Original pipeline + ESPN + Gemini speech demo

Branch: `demo/original-pipeline-espn-tts`. Created from unchanged commit `88350bb`
of `add-sports-event-selector`, then merged with `main`. It does not contain the
boxed-training branch or change the original selector. The timestamp helpers
are reused as standalone demo components; the original ESPN application remains.

## Launch

From this checkout, install the application and selector dependencies:

```powershell
python -m pip install -r GeminiLiveCommentary/requirements.txt
python -m pip install -e "./sports-event-selector[vertex]" python-dateutil
./launch-demo.ps1 -ResearchRoot "C:/path/to/sports-event-selector"
```

The research folder must contain the existing original pilot data and run
artifacts. This machine's research folder is
`C:/Users/miala/Documents/Codex/2026-10-24/i-w/outputs/sports-event-selector`.
The script discovers that sibling folder automatically in this worktree layout.
Alternatively run `python GeminiLiveCommentary/Launcher.py --research-root PATH`.
The UI is local at `http://127.0.0.1:7860`. Use `-Port 7861` if occupied.
`-Python` accepts a Python executable path. No public sharing link is created.

## Two-minute walkthrough

1. Open **Original tennis pilot** and click **Run original pipeline demo**.
   The original checkpoint actually runs on one original delta-filtered test
   clip. Its first three predicted windows must match the saved exact frame IDs.
   The gallery shows all 20 frames per window. Event JSON and commentary are
   recorded predictions from the earlier VLM/LLM run, not new calls or ground truth.
2. Review the commentary, then click **Read commentary aloud — free**. This uses
   the browser's speech voice without an API key or credits. Adjust Reading speed
   or use Stop reading. Both demo tabs have these controls. This is playback,
   not a WAV download; voices depend on the browser and operating system.
   The collapsed **Optional Gemini speech — paid** section retains one-request
   Gemini audio generation and WAV download when API access is available.
3. Optionally enable **Regenerate VLM and LLM responses** and rerun. This makes
   at most six paid requests: VLM then LLM for each of three windows. The VLM sees
   the original ordered references and frames; the LLM sees current commentary,
   previous two predicted events and current event. No ground-truth labels are
   passed. Previous text is appended to, never edited.
4. Open **ESPN match clock** and click **Retrieve timestamp context**. The cached
   NBA example uses event `401909938` at `Q1 10:38`: four plays, score 3–0.
   The initial text is a deterministic play-text preview, not LLM generation.
   Click **Generate LLM commentary**, then **Read commentary aloud — free** to exercise that
   route. **Fetch current ESPN data** switches to main's actual ESPN helper.

The two demonstrations are separate: NBA data are never claimed to describe the
tennis footage. The present ESPN helper has no historical tennis play-by-play.
To connect a new video's DL timestamps to ESPN, provide explicit match-clock or
wallclock alignment; see `GeminiLiveCommentary/espn_timestamp_bridge.py`.

## Credentials and models

Free playback uses the browser's
[SpeechSynthesis API](https://developer.mozilla.org/en-US/docs/Web/API/SpeechSynthesis).
It prefers an available local English voice, falls back to an English/default
browser voice, and requires a button click. It cancels prior playback before
starting a new passage and splits long commentary into short utterances. No
Gemini request is made. If the embedded browser lacks voices, open the same
localhost URL in Edge or Chrome. Free playback does not require the TTS key to work.

- Replay and cached ESPN retrieval need no credentials.
- Speech prefers `GEMINI_TTS_API_KEY`, falling back to `GEMINI_API_KEY`, read privately from the environment or the ignored
  `GeminiLiveCommentary/.env`. It uses Gemini's API, not the operating system voice.
- Fresh tuned VLM/LLM calls use Vertex application-default credentials and the
  project in Model settings. Configure with `gcloud auth application-default login`.
- Default endpoints are the existing VLM `4910225415601127424` and LLM
  `8459061921969078272` in project `214431161041`, location `us`.
- ESPN uses main's separate `gemini-3.5-flash-lite` default through the Gemini
  API key, rather than applying the tennis-tuned LLM to basketball by default.
- The speech model is configurable; the default is `gemini-3.8-flash-tts`, using
  a prebuilt voice such as Kore. Model availability and charges depend on your
  project. Official [Gemini TTS documentation](https://ai.google.dev/gemini-api/docs/speech-generation).

TTS uses one bounded `generateContent` request, accepts complete WAV or wraps
supported raw PCM in WAV, and records actual usage and duration under ignored
`GeminiLiveCommentary/demo-output/audio/`. Failed calls are not retried automatically.
Audio is on-demand playback, not synchronized real-time commentary. Recorded
player names may be incorrect; this demo does not claim to fix player identity.

## Components and tests

- `launch-demo.ps1`: root launcher with research-folder and port selection.
- `GeminiLiveCommentary/Launcher.py`: Gradio controls and audio playback.
- `GeminiLiveCommentary/launcher_pipeline.py`: original selector verification,
  cached replay, fresh VLM/LLM chaining, and timestamp-specific ESPN context.
- `GeminiLiveCommentary/gemini_speech.py`: Gemini API speech, WAV validation/cache.
- `GeminiLiveCommentary/free_speech.js`: free browser playback, chunking, speed and status.
- `sports-event-selector/`: unchanged from `88350bb`.

```powershell
$env:PYTHONPATH = "GeminiLiveCommentary;sports-event-selector/src"
python -m pytest GeminiLiveCommentary/tests -q
```

The existing `LiveMainESPN.py`, `LiveMain.py` and `Demomain.py` can still be run
directly for their original interfaces.

## Verification in this checkout

The unchanged selector reproduced all three displayed windows (six total
proposals in that clip). Its checkpoint SHA-256 is
`dbd39220f58a73addd3251cc9c8e3048e1f4b2e5cef47eef53c1169d9773cbe8`.
The 13 tests cover timestamp filtering, speech caching and WAV/PCM handling,
ordered VLM inputs and append-only LLM history. One short live Gemini TTS
request returned HTTP 402 (billing/credits restriction); it was not retried.
No successful live speech output is claimed from that attempt.
The running launcher was also tested through its actual Gradio callbacks:
60 gallery images, three recorded events/commentary lines, and the expected
four-play NBA context with a 3–0 score. These checks used no paid generation.
The separately configured TTS key was also tested and returned HTTP 403,
"Permission denied on the service," including on a read-only model-access check.
Commentary retains its original key. Credentials are stored only in the ignored
local `.env`; no key is included in this branch.
Free speech was tested through the running UI in both tabs: playback started,
Stop reading cancelled it, and the short ESPN sample reached "Finished. No API
credits used." No paid calls were used for the free-speech checks.

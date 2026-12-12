# Tennis commentary

Turn an MP4 into timestamped play-by-play for blind listeners. The local models identify likely strokes. A fine-tuned Gemini model interprets each event from three boxed frames and optional ESPN context. Text appears as requests finish. A second transcript and optional Gemini narration follow match order.

## Run on this PC

Double-click [run/start.cmd](run/start.cmd) for Gradio. Select an MP4, choose the corresponding match if available, and press **Start commentary**. For the included minute, select **data/sample.mp4**, **V010**, and **658** as the broadcast start. Use zero for a complete match. Leave an unrelated match unselected. ESPN and speech are independently optional.

The local Python 3.12 environment is already set up. From PowerShell in this folder, try local detection first. This command makes no cloud requests.

```powershell
.\.venv\Scripts\python.exe -m pipeline.pipeline data/sample.mp4 --match V010 --offset 658 --detect-only
```

For the complete pipeline with live text and speech, run

```powershell
.\.venv\Scripts\python.exe -m pipeline.pipeline data/sample.mp4 --match V010 --offset 658 --espn --tts --seconds 4 --workers 2 --parallel 3
```

Open [pipeline/demo.ipynb](pipeline/demo.ipynb) in VS Code or Jupyter and select the checkout's Python interpreter. Run the cells in order to see the retained frames, boxes, selected triplets, ESPN responses, structured predictions and ordered transcript. Local speech starts during the run. A replay player appears at the end. For a remote kernel set `play_on_kernel = False`.

**Cloud use** — Unless you select local detection, the pipeline sends selected JPEGs, available reference images, score history and recent commentary to Vertex AI. Speech sends the final lines to Cloud TTS. These services may incur charges. ESPN requests use league and match date. The MP4 is decoded locally.

## Install on a different machine

Use Python 3.11 or 3.12 and put FFmpeg on PATH for Gradio speech. From a fresh checkout, run the following in PowerShell.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item credentials.example credentials
gcloud auth application-default login
.\.venv\Scripts\python.exe run/app.py
```

The ignored file `credentials` contains the project ID and a path to Google Application Default Credentials (ADC). This PC uses its existing sign-in. An empty `adc_file` uses Google's normal lookup. Environment variables `GOOGLE_APPLICATION_CREDENTIALS` and `GOOGLE_CLOUD_PROJECT` take precedence. Keep tokens and service-account keys outside Git. The cloud account needs access to the Vertex deployment and Cloud TTS.

## Functional description and frame differencing (FD)

1. **Read and filter.** OpenCV decodes frames in presentation order. FrameProcessor downsamples each frame to 64 × 36 grayscale, scales intensities to [0, 1] and computes the mean absolute pixel difference from the last retained frame. Keep a frame after 100 ms, or after 50 ms when the difference reaches 0.035. The first and last two source frames are retained. The same filter runs across every chunk boundary. The resulting cadence depends on the source frame rate.
2. **Box and associate.** Bounded workers process consecutive time chunks concurrently. YOLOX-S locates people, rackets and balls. OSNet x0.25 features, clothing colour and box overlap associate observations. IDs include the chunk number. They can change across chunks and are never proof of a player's name.
3. **Detect events.** Consume processed chunks in chronological order. A frozen ResNet-18 encodes each boxed frame. The selector combines frame features, a missing-scoreboard indicator, elapsed time and changes in appearance. Two Transformer layers with four heads score overlapping ten-frame windows. Consensus votes select 20-frame windows. Nineteen prior frames carry over so strokes spanning boundaries remain eligible. The anchor falls midway between frames 10 and 11. Three frames near the anchor and approximately 240 ms on either side go to Gemini.
4. **Look up ESPN.** Each event starts a separate poll. The selected match supplies a league, date, players and known set availability times in original broadcast seconds. Archived results are filtered through the anchor. After one second, use the most recent completed poll at or before that anchor, or proceed without context. Slow requests continue and update the per-run cache. The CLI saves the final cache and errors under `outputs/`. A match with no eligible update contributes only its roster. To add a match, update [matches.json](pipeline/matches.json) with verified broadcast times. A video timestamp alone cannot identify a fixture.
5. **Generate commentary.** The tuned audio-description model returns a structured event, score, score changes, play-by-play and score report. The prompt asks for concrete spatial detail, appropriate uncertainty and continuity. Each concurrent call sees the most recent committed history available at dispatch. Choose `--parallel 1` to minimize overlap. The raw result appears immediately.
6. **Speak in order.** A separate queue waits for earlier events, checks score progression, announces a changed score before a serve and removes repeated lines. Failed requests produce errors and release later events. A single worker synthesizes each accepted line with Gemini 2.5 Flash TTS, Kore, 24 kHz. Gradio streams the audio. The CLI saves WAVs and plays them sequentially.

## Controls

| Argument | Default | Effect |
| --- | --- | --- |
| MP4 path | required | Local source video |
| `--match` | unlisted | V006–V010 roster, court references and ESPN mapping |
| `--offset` | 0 | Original broadcast second corresponding to the clip's first frame |
| `--seconds` | 4 | Time span of a chunk |
| `--workers` | 2 | Concurrent boxing workers, each with independent model instances |
| `--parallel` | 3 | Maximum concurrent VLM requests |
| `--espn` | off | Poll ESPN for the selected match |
| `--tts` | off | Synthesize ordered audio |
| `--detect-only` | off | Skip all external requests |

## Files and data

The lightweight workspace includes the sample MP4, court references and local inference weights. The table also describes optional research data in the full Documents workspace. Retraining requires the processed clips and sequences.json. Historical benchmark preparation and scoring require the original evaluation modules, which are excluded here.

| Location | Contents |
| --- | --- |
| [data/download_tenniset.ipynb](data/download_tenniset.ipynb) | Fetch and verify original videos and JSON labels from the [TenniSet publisher](https://github.com/HaydenFaulkner/Tennis/blob/master/data/README.md). The five MP4s total 11.09 GB. |
| `data/tenniset/` | V006–V010 broadcasts and 4,468 original annotation records |
| `data/tenniset_boxed/clips/` | 118 usable clips with labels, images and tracking receipts, split into 70 training, 24 validation and 24 test clips |
| `data/score-aware/`, `data/assets/` | Current audio-description splits (46 train, 3 validation, 16 test), ten court references and 194 frame images |
| `data/events/`, `data/commentary/`, `data/train_of_thought/` | Earlier tuning splits. Original JSONL files preserve their training-time Cloud Storage URIs. |
| `models/` | Active selector `model.pt`, earlier pilot, delta and center20 checkpoints, ResNet-18, YOLOX-S ONNX and OSNet weights |
| [pipeline/constants.py](pipeline/constants.py) | Pydantic contracts, endpoint and fallback model |
| [pipeline/pipeline.py](pipeline/pipeline.py) | Async stream shared by CLI, notebook and Gradio |
| [run/app.py](run/app.py) | Local Gradio interface |
| sports-event-selector/src/ | Shared detection, tracking and ESPN dependencies plus current changes. |

All files under `data/` except the download notebook are ignored by Git. The downloader restores raw publisher data. The processed clips, sample, reviewed splits and reference images are local research artifacts. Copy these separately for a new machine. Historical receipts retain original paths for provenance.

## Model selection and verification

The last recorded tuned model is `5220023811843293184@1`, deployed at `projects/214431161041/locations/us/endpoints/8342249806634156032`. If a request fails or returns invalid output, the generator tries `gemini-3.1-flash-lite` through global Vertex AI. Both paths require working credentials. The response identifies which model served it.

Run the tests or retrain the temporal selector using a fresh output folder. Training leaves the active checkpoint untouched.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe models/train.py --epochs 20 --output outputs/retrained
```

**Streaming tradeoff.** The included V010 minute retained 613 frames and selected 27 events with four-second chunks. The saved whole-video run selected 40. Streaming budgets events by chunk and tracks the retained frames locally. The earlier run ranked across the entire clip and joined tracks from the original video. Counts measure selection volume, not accuracy. CPU inference may run slower than playback.

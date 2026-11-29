# DL-selected timestamps with ESPN commentary

This branch combines the selector/tracking work with `main`'s ESPN application.
The path is: **DL window center → explicit ESPN time alignment → plays and score
at that time → duplicate removal → final LLM → appended commentary**. The final
LLM receives text, not the video. VLM predictions are optional, tentative evidence.

## Branches

```text
add-sports-event-selector
  └─ feature/broadcast-tracking-context (existing tracking changes at 88350bb)
       └─ integration/espn-timestamp-context
            ├─ merge of origin/main
            └─ timestamp bridge and shared ESPN helpers
```

The feature branch preserves the tracking implementation already committed to the
original branch. The integration branch contains both histories. `main` is not modified.

## Components

- `espn_timestamps.py`: reusable clock, score/stat reconstruction and prompt
  functions extracted from `LiveMainESPN.py`. Importing it does not launch Gradio
  or require model credentials.
- `espn_timestamp_bridge.py`: selector adapter, alignment, causal ESPN retrieval,
  bounded prompt context, duplicate suppression and cached LLM calls.
- `LiveMainESPN.py`: the timestamp button now uses the same retrieval function.
- `tests/test_espn_timestamp_bridge.py`: offline tests of time conversion, future
  leakage, score provenance, prompts, history and cached generation.

## Alignment is required

Video time is not game-clock time: pregame footage, ads, replay inserts, edits,
halftime and clock stoppages break that assumption. Provide one alignment file
per source video and ESPN game. Map window IDs to exact game clocks:

```json
{
  "video_id": "YOUR_VIDEO_ID",
  "sport": "nba",
  "event_id": "YOUR_ESPN_EVENT_ID",
  "by_sequence_id": {
    "YOUR_WINDOW_ID_001": "Q1 10:38",
    "YOUR_WINDOW_ID_002": "Q1 09:42"
  }
}
```

Alternatively, map genuinely uninterrupted footage to timezone-explicit wallclock
time. This example date is illustrative, not a verified match alignment:

```json
{
  "video_id": "YOUR_VIDEO_ID",
  "sport": "nba",
  "event_id": "YOUR_ESPN_EVENT_ID",
  "continuous_spans": [{
    "video_start_seconds": 120.0,
    "video_end_seconds": 180.0,
    "wallclock_start": "2026-01-01T20:30:00-05:00"
  }]
}
```

Spans are nonoverlapping `[start,end)` intervals. Split at edits/discontinuities
and leave replay/advertisement regions unmapped. Exact window mappings take
precedence. Missing mappings and timezone-free wallclock anchors fail explicitly.
The adapter uses the selector's original-video center timestamp and nearest
original frame number, never the filtered-feed frame index as time.

## Prepare without paid calls

From the repository root, install the dependencies in
`GeminiLiveCommentary/requirements.txt`, then:

```powershell
python GeminiLiveCommentary/espn_timestamp_bridge.py --examples path/to/selector/examples.json --alignment alignment.json --output sports-event-selector/runs/espn_prepared
```

The examples file uses the format exported by `sports_events.selector_vlm`.
`--split test` is the default. Only the alignment's video ID is selected. The
command fetches ESPN once and prepares prompts without calling an LLM. The
export and ESPN event must describe the same game: do not align TenniSet footage
to an unrelated NBA match.

For offline/reproducible work, add
`--snapshot sports-event-selector/runs/espn_prepared/espn-source.json`. That file
contains `{"snapshot": <normalized ESPN snapshot>, "raw": <original response>}`.
Optional `--predictions path/to/predictions.json` adds predicted VLM events marked
unverified. Target labels and source annotations never enter generation prompts.
`--max-plays 4` caps the context per selected moment (maximum 20).

## Final LLM call

Add `--generate --model YOUR_MODEL_ID` to the command. For Vertex, also use
`--project YOUR_PROJECT --location us` and Application Default Credentials.
Otherwise the Gemini SDK uses its configured API credentials. No credentials
are written to output files.

Each call receives ESPN facts up to the mapped time plus prior generated
commentary. Identical prompts/model IDs use cached responses. Overlapping windows
that retrieve no new ESPN plays are skipped. Commentary is append-only.

Outputs are `results.json` (moment, mapping, evidence, prompt, status and answer),
`commentary.txt` (both video and ESPN timestamps), `run.json` (source hashes/model),
`espn-source.json` (online fetch), and `calls/` (LLM text and token usage).
Use a new output directory for a distinct experiment. Replay a saved snapshot
for reproducibility: ESPN can correct feeds after publication.

## Evidence boundaries

- Historical score comes from eligible play-by-play, never the final/current
  scoreboard. Unknown scores remain unknown.
- Final box scores, recaps and player stats do not enter earlier commentary.
  Supported soccer running stats are rebuilt after filtering later commentary.
- Periods and soccer stoppage time are distinct. Wallclock lookup excludes plays
  without their own wallclock rather than silently assigning them an earlier time.
- The bridge requires timezone-explicit ISO wallclock values. The UI retains its
  human-readable parser and converts to ISO before calling shared retrieval.
- ESPN clock precision limits alignment. Soccer minute labels can group several
  actions; retrospective event context does not prove when data was published.
- The current ESPN helper has no historical play-by-play for tennis, golf, MMA or
  racing. Such feeds return unsupported and do not trigger LLM generation.
- ESPN names identify its plays; they are not automatically assigned to visual
  YOLOX/OSNet tracks. Verified visual bindings remain separate.

## Validation

```powershell
python -m pytest GeminiLiveCommentary/tests/test_espn_timestamp_bridge.py -q
```

A read-only network check retrieved NBA event `401909938`: 463 plays available,
four selected at `Q1 10:38`, reconstructed home/away score `3–0`. It made no paid
LLM call and does not establish alignment with a local video. Offline tests use
synthetic fixtures and a fake LLM to verify the complete generation/cache flow.

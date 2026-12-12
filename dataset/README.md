# Three-frame tennis tuning dataset

Each JSONL row contains the predicted anchor, up to two sentences of historical match context, three chronological JPEGs from one selector proposal, two named reference photos, frame-local person box coordinates, and a supervised JSON observation. The visual inputs are byte-for-byte copies of images from the selector export. The match context uses Tennis Explorer's London 2012 singles results and the original broadcast set boundaries. The checked-in rows retain the Tennis Explorer attribution. To replace that context with an ESPN timeline matched by league, date, competitors and original-video anchor, run the commands below.

The 46 training rows use V006–V008, the 3 validation rows use V009, and the 16 test rows use V010. Each labeled stroke appears once. We kept proposals whose predicted center fell inside the labeled action interval, choosing the center nearest the annotated midpoint when several proposals matched. The scoreboard was transcribed from the middle selected image. Stroke labels come from the matched annotation; consequences are null because we did not independently establish outcomes from the three images. All 65 examples have an observed scoreboard and a labeled stroke. The validation set is small and V010 has been used in previous development.

Stage the included assets/ directory under gs://vlm_training_sportsdetection/selector-frames/. Use train.jsonl for tuning, validation.jsonl for validation and test.jsonl for held-out evaluation. provenance.csv maps each line to the selector proposal, timestamp and original frame numbers.

The model answer is a serialized JSON object inside contents[1].parts[0].text. response.schema.json defines the scoreboard and event contract. The selector evaluator passes the schema and application/json MIME type to Gemini during generation. Dataset examples follow Google's [tuning format](https://cloud.google.com/vertex-ai/generative-ai/docs/models/gemini-supervised-tuning-prepare) and the schema follows the [structured output guide](https://ai.google.dev/gemini-api/docs/structured-output).

## Player identity and ESPN

Each stroke has a player name and a nullable `box_id`. The ID refers to a retrieved
person track within that selector clip. Input boxes are normalized xyxy coordinates
on the associated frame. The reviewed actor links are in `reviewed-player-boxes.json`.
Use the same-match images already staged under the v2 player-reference prefix.
The original score and action targets are preserved.

From the repository root with sports-event-selector/src on PYTHONPATH:

```sh
python -m sports_events.espn_tennis --matches sports-event-selector/experiments/tennis-v2/espn-matches.json --output espn-context.json
python -m sports_events.player_boxes --dataset dataset --experiment sports-event-selector/experiments/tennis-v2 --tracking PATH_TO_TENNISET_BOXED_TRACKING --espn espn-context.json
```

The tracking directory contains one subdirectory per selector clip. Use the
resolver's --snapshots option for archived ESPN responses. The exporter checks
every split before writing, retains ESPN player order for set scores, and
replaces the historical context with one timestamp-aligned ESPN entry per row.

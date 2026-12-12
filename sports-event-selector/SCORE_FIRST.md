# Three-frame, score-first tennis pipeline

Extract this overlay into the existing sports-event-selector project. It includes updated source files and the complete local VLM training set with its images. The base selector checkpoint trained on event centers supplies a candidate window of 20 retained frames. The default selector-to-VLM path emits three distinct chronological frames per window. It brackets the center with the nearest available samples to 0.24 seconds before and after. These times are a sampling heuristic, not verified contact times.

## Dataset

The directory data/tenniset_keyframes3 contains train.template.jsonl (68), validation.template.jsonl (23), test.template.jsonl (21), reviewed per-match player references, frame assets, source-frame IDs and hash receipts. validation_full duplicates validation for compatibility with the earlier exporter. Matches V006–V008 are training, V009 is validation and V010 is test. This test match has appeared in previous project development.

Each row has two reference images, three event frames, a top-level systemInstruction and one model observation with scoreboard first and event second. All 112 examples have a legible score and an annotated stroke. The absent, unreadable and null-event cases are supported by the schema and need additional footage for supervised coverage. The event annotations come from the existing TenniSet preparation. The scoreboard values were visually transcribed from the selected middle frames, with blank point fields stored as null. Inputs carry no score or event labels. These examples are centered on annotations during training. At inference the anchor comes from the frozen selector. The four named close-ups are from V007 and V010. Other matches use the prior reviewed same-match references. The supplied identity bank is for offline same-match use.

## Local validation and rendering

From the project root with the project installed in the active Python environment:

```sh
python -m sports_events.vertex_dataset validate --output data/tenniset_keyframes3
python -m sports_events.vertex_dataset render --output data/tenniset_keyframes3 --gcs-prefix gs://YOUR_BUCKET/tenniset3
```

For cloud tuning, use the rendered train.vertex.jsonl and validation.vertex.jsonl and stage the assets at that exact prefix. The template files contain placeholder URIs. Cloud staging and model tuning are separate from this package.

## Running on model proposals

Use the existing checkpoint and source data to build a fresh inference set using the updated player references:

```sh
python -m sports_events.selector_vlm build --references data/tenniset_keyframes3 --output data/proposals_score_first
python -m sports_events.selector_vlm evaluate --dataset data/proposals_score_first --model YOUR_ENDPOINT --output runs/score_first --dry-run
```

The selector proposal set and the labeled training set have different anchors. Proposal tuning rows require a reviewed scoreboard tied to that exact frame and image digest. Unlabeled proposals remain available for inference. Inference results store the decoded scoreboard alongside the event under answer for compatibility with earlier evaluation tools. The commentary model receives the displayed scoreboard and the current event separately.

For an additional broadcast, player_references detect accepts an opening image with a readable player lower third, proposes a named crop and records the evidence for review. It also accepts the existing scoreboard-plus-serving-pose evidence. A two-name matchup slate alone is insufficient to label an individual.

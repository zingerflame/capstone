# Boxed-frame selector training and Vertex tuning data

## Completed local experiment

Training finished for 20 epochs; validation selected epoch 4. Training plus test
evaluation took 183.2 seconds after preprocessing, and export plus auditing took
39.3 seconds. The 118 eligible clips contain 9,585 delta-filtered frames; 2,599
have boxes. Two previously excluded clips remain excluded for unresolved labels.
The split is 70 training, 24 validation and 24 test clips from disjoint matches.

| Reused V010 pilot metric | Previous selector | Boxed-input selector |
|---|---:|---:|
| Events covered | 21 / 24 | 20 / 24 |
| Window recall | 87.5% | 83.3% |
| Window precision | 61.8% | 55.6% |
| Window F1 | 72.4% | 66.7% |
| Distance-weighted recall | 65.1% | 63.8% |
| Proposed windows | 34 | 36 |
| Retained frame fraction | 21.2% | 22.2% |

The boxed run did **not** improve event selection. Keep the previous baseline
unchanged; the new checkpoint is an experimental alternative for the boxed-input
pipeline. This comparison does not measure any benefit to VLM interpretation.

The export has **82 training rows**, **6 validation rows**, **30 labeled test
rows**, and **36 answer-free test requests**. They represent 47, 3 and 16 distinct
target events respectively, so repeated windows are not independent events.
All 2,247 asset hashes, frame mappings and JSONL rows passed local auditing.
Each labeled example has two reviewed player references and 20 context images.
No assets were uploaded, no cloud training was launched, and no API calls were
made. See `boxed-training-results.json` for metrics and artifact checksums.

This experiment retrains the temporal event selector on the 118 eligible clips
from the existing 120-clip delta-filtered pilot after drawing anonymous tracking boxes. It keeps the
recall-focused 20-frame output and the original frame indices and timestamps.
YOLOX-S, OSNet x0.25 and the ResNet-18 encoder remain frozen. There are no reviewed
object-box or cross-camera identity targets with which to fine-tune those models.

## Processing order

1. Read the original, unfiltered video interval corresponding to each pilot clip.
2. Estimate camera motion and identify stable segments before selecting frames.
3. Detect and track on every original frame in stable segments. Re-identification
   links remain proposals; no player names are automatically bound to tracks.
4. Draw boxes on the **existing** delta-filtered frames. Do not filter again,
   remove unboxed frames, move annotations, or change the train/validation split.
5. Extract frozen ResNet features from those boxed images and train the temporal
   selector for 20 epochs. Select checkpoint and thresholds on validation only.
6. Freeze the checkpoint, evaluate the reused V010 pilot test, and run it across
   the prepared splits. Export its 20-frame proposals to Vertex image-tuning JSONL.
7. Match each proposal to the nearest eligible human event midpoint inside it.
   Target labels appear only in the model response, never as drawn box labels.

Green boxes denote detected objects, not confirmed players. Yellow boxes denote
uncertain residual-motion candidates, not confirmed tennis balls. Officials and
spectators can be detected. Motion/unknown camera segments remain unboxed, but
their frames remain in every applicable window. IDs are local to each clip and
must not be interpreted as names or globally confirmed identities.

The camera exclusion rectangle is the existing V010 channel preset; it has not
been calibrated for every broadcast. This run does not read scores through a VLM
or add verified player bindings. Scoreboards remain visible in the full images.
Boxed examples therefore do not by themselves solve score or identity errors.

## Reproduce locally

From the repository root, after installing the package and its dependencies:

```powershell
python tools/train_boxed_pipeline.py --workers 3 --epochs 20
```

The script resumes verified preprocessing receipts, then requires fresh model
and export destinations. For a subsequent training experiment:

```powershell
python tools/train_boxed_pipeline.py --output runs/tenniset_center20_boxed_v2 --export data/tenniset_selector_vlm_boxed_v2 --gcs-prefix gs://vlm_training_sportsdetection/boxed-selector-v2
```

`src/sports_events/boxed_training.py` prepares images and provenance. Adjust
`TrackingConfig` there for a new preprocessing experiment and use a new dataset
directory; changing a completed dataset's configuration is rejected.
`tools/train_boxed_pipeline.py` connects preparation, training and export.
`center20.py` stores the input recipe in checkpoints and rejects mismatched
preprocessing at prediction time. `selector_vlm.py` exports boxed assets and
adds box interpretation instructions to both tuning and inference prompts.

The fast decode path seeks only when it can reproduce a trusted, previously
sequentially exported JPEG byte-for-byte. It fails closed on a mismatch. The
tracking passes also compare decoded pixel hashes. Original source hashes,
tracking report/manifest hashes, selected image hashes, original frame numbers,
global filtered indices and timestamps remain available in the audit files.
Default video decoding without a verification reference remains sequential.

## Outputs

| Path | Contents |
|---|---|
| `data/tenniset_boxed/clips/` | Boxed inputs, original annotations and integrity receipts |
| `runs/tenniset_boxed_tracking/` | Original-frame tracking manifests, crops, association proposals and videos |
| `runs/tenniset_center20_boxed/model.pt` | Trained temporal selector |
| `runs/tenniset_center20_boxed/comparison.json` | Baseline comparison and measured training/export time |
| `data/tenniset_selector_vlm_boxed/train.vertex.jsonl` | Vertex tuning training examples |
| `data/tenniset_selector_vlm_boxed/validation.vertex.jsonl` | Match-separated validation examples |
| `data/tenniset_selector_vlm_boxed/test.vertex.jsonl` | Labeled evaluation rows; never use for tuning |
| `data/tenniset_selector_vlm_boxed/test-inputs.vertex.jsonl` | All test proposals without answers |
| `data/tenniset_selector_vlm_boxed/assets/` | Boxed images and reviewed player reference crops |
| `data/tenniset_selector_vlm_boxed/examples.json` | Original labels, exact frames/times, boxes and target mapping |

Each tuning row has a `contents` user message with the existing two reviewed
player-reference images and 20 consecutive boxed-context images, followed by a
model message with the unchanged four-field event JSON. Reference images remain
unboxed. Some context images have no boxes when tracking is unavailable. The
reference images and names are included in fixed alphabetical order independent
of the target actor. This is the existing roster/reference identity method, not
newly verified track-to-name bindings.

The export uses Google's documented `fileData`/`fileUri` Cloud Storage format:
[supervised tuning data](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/tuning/supervised-tuning/prepare-data).
Local validation does not guarantee acceptance by every Gemini model; supported
image count and tuning limits depend on the model selected for the cloud job.

## Upload for Vertex tuning

No cloud training or upload is performed by this local script. Upload the new
assets to the new prefix, preserving the previous dataset:

```powershell
gcloud storage rsync --recursive data/tenniset_selector_vlm_boxed/assets gs://vlm_training_sportsdetection/boxed-selector-v1/assets
gcloud storage cp data/tenniset_selector_vlm_boxed/train.vertex.jsonl data/tenniset_selector_vlm_boxed/validation.vertex.jsonl gs://vlm_training_sportsdetection/boxed-selector-v1/
```

Use only the train and validation files for tuning. The JSONL references require
those assets to be uploaded before submitting the job. No API credits are used
by preprocessing, selector training, or local export.

## Evaluation limits

The data remain a short-clip pilot, not full-match training. V010 has already
been inspected during development; V009 has few annotated events. Window recall
counts one-to-one event coverage within the 20-frame window; weighted recall
also penalizes distance from its center, decaying to 30% at the edge. Neither
metric measures box accuracy, player identification, or VLM commentary accuracy.
Overlapping proposals can map to the same event in the VLM dataset. Unmatched
proposals are kept for audit/testing and excluded from positive-only tuning.

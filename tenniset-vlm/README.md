# Tenniset boxed selector and VLM tuning sets

Each task has 46 training rows (V006–V008), 3 validation rows (V009) and 16 test rows (V010). Row numbers correspond across tasks. See index.json for proposal IDs, annotation IDs, source frames, ESPN sources and the IDs of the two preceding commentary lines. Tenniset-VLM-input-example.pdf renders test row 14.

## Inputs and targets

The selector was trained for 20 epochs on the project's 118 previously prepared short clips from five broadcasts. Delta filtering establishes the retained frames. The existing tracker scans each original clip interval, runs frozen YOLOX-S and OSNet on eligible stable-camera frames, then attaches boxes to matching retained frames before feature extraction. Some retained images have no person detections. Track IDs are local to a clip. Reference IDs identify boxes in the reference image only. Each reference uses a different source frame from all exported event images. Source frames, coordinates and reviewed identity provenance are recorded in court-references.json. The frozen ResNet18 encoder and temporal Transformer used the boxed inputs. A validation-selected epoch 4 checkpoint generated 175 train, 30 validation and 36 test proposals.

Both tasks receive two full-court reference photos with the reviewed player outlined and labeled on the image by name and local track ID, three chronological boxed-source JPEGs, the original-video anchor, match roster, normalized xyxy person boxes and dated ESPN pre-match background. The release uses ESPN reporting from before London 2012. The historical scoreboard endpoint could not be reached. To add ESPN play or completed-set updates, pass a matched timeline from sports_events.espn_tennis to build.py with --espn. Input rows never include future match scores.

Event targets describe the hitter and stroke. A reviewed actor track for the same clip, source digest and labeled stroke is retained only if uniquely identifiable among visible reviewed IDs. The event's consequence is left null. Commentary is supervised with the project's synthetic verbalizations of human stroke annotations. It can include the annotated stroke outcome. History uses up to two earlier completed lines in the same match, even when the earlier stroke falls outside the pilot clips. This is teacher-forced history. A live deployment supplies its own previous lines.

The export keeps one proposal per matched label, centered inside its annotated stroke interval, closest to the midpoint. Unmatched windows are excluded from VLM supervision. Selector window recall on V010 was 20/24 with 36 proposals. The test match was previously used during project development. Training proposals are in-sample and validation comprises three VLM examples.

## Use

The six Vertex-style JSONL files reference the included assets directory at gs://vlm_training_sportsdetection/v3/assets/. Stage assets with their relative directory structure before a cloud tuning job, or rerender with --prefix for another bucket. No cloud tuning or asset upload was performed.

## Reproduce

From sports-event-selector with its src on PYTHONPATH and the project Tenniset data and pretrained weights present:

~~~sh
python -m sports_events.boxed_training --dataset data/tenniset_delta/clips --output data/tenniset_boxed/clips --tracking-root runs/tenniset_boxed_tracking
python -m sports_events.tenniset_train train --dataset data/tenniset_boxed/clips --cache data/tenniset_boxed_features --output runs/tenniset_dual
python -m sports_events.selector_vlm build --dataset data/tenniset_boxed/clips --checkpoint runs/tenniset_dual/model.pt --cache data/tenniset_boxed_features --references experiments/tennis-v2/tennis-score-first/data/tenniset_keyframes3 --output data/tenniset_dual_export
python ../tenniset-vlm/build.py --repo .. --data data --export data/tenniset_dual_export --tracking runs/tenniset_boxed_tracking --output ../tenniset-vlm
python ../tenniset-vlm/example_pdf.py
~~~

The builder reads data/tenniset_commentary_append_only/ground-truth.jsonl. Generate that file with sports_events.commentary_timeline if absent. Use fresh run and selector export directories for a new experiment.



## Narration in the upload demo

Start the project’s Gradio upload launcher after installing the speech dependencies into its Python environment. From the repository root, run `python -m pip install -r tenniset-vlm/evaluation/requirements-tts.txt`. Gemini speech uses application-default credentials and the existing model project by default. The project needs the Cloud Text-to-Speech API.

After the DL selector and direct VLM finish processing an upload, open **Play timestamped narration or download MP3** below the model results. Streaming follows the uploaded video clock during replay, queues closely spaced lines in event order and reports playback delay. MP3 reads the generated lines continuously. Both options use Gemini 2.5 Flash TTS with the Kore voice. Speech requests begin when you select an audio option.

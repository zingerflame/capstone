# Tennis V2 experiment

The current three-frame supervised datasets are in `v2/`. The three `*-promptfix.jsonl` manifests use the revised system instruction. The original V2 train and validation manifests are alongside them. Cloud Storage paths in these files assume the project's existing bucket layout.

`vertex_prompt_refinement_v2/README.md` describes the manual Vertex optimizer and batch inputs. The baseline prompt and held-out assets used by the local evaluation runners are in `tennis-score-first/data/tenniset_keyframes3/`. The logged 21-event score summary in `heldout-results.json` is for the original V2 instruction, before the promptfix change.

From this directory, use `python refine_gemini.py --offline-check --data tennis-score-first/data/tenniset_keyframes3` to validate the evaluation inputs. The PowerShell launchers use the local environment for authentication. Running either live experiment can incur API charges.

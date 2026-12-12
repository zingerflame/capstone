# Manual Vertex AI prompt refinement

Use the untuned gemini-3.1-flash-lite. This package contains the existing validation match V009 for refinement (23 examples) and the reserved test match V010 for final comparison (21). Each example contains two named player references followed by three chronological event frames.

## Upload and select the inputs

Extract the ZIP and upload the vertex_prompt_refinement_v2 folder to the root of the vlm_training_sportsdetection bucket. The manifests refer to gs://vlm_training_sportsdetection/vertex_prompt_refinement_v2/assets/. Preserve that layout, or update all bucket prefixes in the manifests and configuration.

For the data-driven Prompt Optimizer, choose system instruction optimization. Use optimizer/system_instruction.txt for the system instruction, optimizer/prompt_template.txt for the multimodal template and optimizer/refinement_examples.jsonl for sample data. The target variable supplies the expected answer for the correctness metric. For the SDK configuration, replace the project placeholder in optimizer/config.template.json. Confirm the target model is offered in your project and region. Managed optimizer charges can include additional model and compute usage. This configuration sets one optimization step and provides no hard US$3 billing limit.

## Manual comparison in Vertex

1. For a manually controlled trial, select Gemini batch prediction and use batch/validation_baseline.jsonl as the input. Set the model to gemini-3.1-flash-lite. Each request already has the baseline in systemInstruction. For a smaller trial, save a subset of complete JSONL lines as the input.
2. Match each prediction to answer_keys/validation.jsonl by the middle event image URI echoed in the request. Compare the predicted scoreboard, name, action_base, action_details and consequence. Record exact matches and per-field counts. Include malformed or missing answers as misses. Use public thought summaries when returned.
3. Use manual_refiner.txt in Vertex Studio with the original system instruction and validation discrepancies. Save the candidate instruction. To evaluate it, replace only request.systemInstruction.parts[0].text on each line of a copy of the baseline batch manifest. Keep the model and generation settings fixed.
4. Select and freeze your candidate using validation. Run baseline and candidate on copies of batch/test_baseline.jsonl, then compare both with answer_keys/test.jsonl. Match by middle image URI. Test targets are provided for scoring only.

The optimizer input uses labeled template variables. The batch inputs use the Vertex request envelope and contain only inference inputs. Uploading files does not submit a model job. No execution or billing guard is included for manually submitted cloud jobs.

Google documentation:
https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/prompts/data-driven-optimizer
https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/capabilities/batch-inference/new-job-from-cloud-storage

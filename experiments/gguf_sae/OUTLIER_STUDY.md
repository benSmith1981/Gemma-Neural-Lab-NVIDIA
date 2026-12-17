# Multi-prompt outlier-channel study

Tests whether residual-stream coordinate 1038 is unusually large across varied prompts and transformer layers in the local Ollama Gemma 3 1B Q4_K_M GGUF checkpoint.

This captures activations only. It does not train an SAE or modify the model.

## Run

From the repository root, after the llama.cpp callback executable has been built:

    .\experiments\gguf_sae\run_outlier_study_windows.ps1

The default study captures 12 varied prompts at layers 0, 4, 8, 12, 16 and 20: 72 evaluations. Each evaluation reloads the model and may take several minutes.

Optional:

    .\experiments\gguf_sae\run_outlier_study_windows.ps1 -Layers @(4,8,12,16,20)
    .\experiments\gguf_sae\run_outlier_study_windows.ps1 -SkipExisting

Use -SkipExisting only when reusing captures from the same prompt set, model, callback and llama.cpp build.

## Outputs

- sae_runs/outlier_channel_study/<prompt_id>/layer_<N>.f32 and matching JSON metadata.
- study_manifest.csv records prompts, layers and capture status.
- capture_metrics.csv records each prompt/layer measurement.
- layer_summary.csv reports prompt-level medians and the number of prompts where dimension 1038 ranks first.

Position zero is excluded from the main statistics, but its activation is retained. Confirm the tokenizer special-token mapping before formally calling position zero BOS.

## Interpretation

This is a replication study, not a causal test. A coordinate ranking first across prompts supports an outlier-channel hypothesis for this quantized checkpoint and capture pipeline. It does not establish semantic meaning, causal importance, or mechanism. Layer 25 is omitted because previous captures returned only one token. Results depend on GGUF quantization, llama.cpp revision, callback tensor naming and capture implementation.
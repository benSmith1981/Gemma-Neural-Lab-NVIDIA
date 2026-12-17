# Subject steering experiment

The Streamlit dashboard contains a subject-selective SAE workflow for Gemma 3 1B.

## Recommended first run

- Subject: dinosaurs
- Layer: 12
- Dictionary expansion: 4x
- Top-K: 32
- Training steps: 1,000
- At least 8–10 varied positive examples and the same number of matched unrelated control examples.
- Keep a separate held-out evaluation set; do not use the same examples for training and evaluation.

The dashboard ranks features by:
- Mean activation difference (subject minus control).
- Standardised activation difference across prompts.
- Difference in the fraction of tokens where a feature is active.

These are feature-selection diagnostics, not automatic semantic labels. A feature may reflect vocabulary, writing style, prompt templates, or subject content.

## Continuous generation intervention

The SAE steering helper supports three scopes:
- `active_prompt_tokens`: naturally active feature positions in the prompt only.
- `all_prompt_tokens`: all ordinary prompt tokens only.
- `all_tokens`: all positions, including generated tokens on each forward pass.

For the subject obsession experiment, the UI uses `all_tokens`. Generation recomputes the full sequence with `use_cache=False` so the hook sees newly generated token positions. The feature's reference activation is estimated from the subject training set, and the strength slider scales that addition.

## Scientific controls

- Compare baseline and steered generations on multiple unrelated prompts.
- Include matched control subjects and prompts.
- Inspect the exact outputs; keyword counts alone are not enough.
- Sweep low strengths before increasing them.
- Repeat across random seeds and layers.
- Treat a feature as a candidate subject-associated direction until held-out tests support the interpretation.

## Model provenance

The Streamlit interface uses the Hugging Face Gemma checkpoint and PyTorch hooks. The separate llama.cpp pipeline captures the quantized Ollama GGUF. SAE features trained on one checkpoint/runtime must not be transferred to the other without recapturing activations and retraining.

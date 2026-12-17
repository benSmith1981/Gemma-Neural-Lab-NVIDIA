# Local GGUF activation capture and SAE experiment

This experiment reuses the GGUF blob stored by Ollama. It does not use Ollama's chat API for activations: it runs the same GGUF checkpoint through a locally built llama.cpp evaluation callback and captures the internal l_out-N tensor.

## What it captures

- l_out-12 by default: the output/residual stream of transformer block 12 (zero-based), passed to the next block.
- Expected shape: [token_count, 1152] after export to float32.
- Original prompt token IDs and capture metadata.
- A TopK SAE trained with the repository's existing sae_lab.train_topk_sae implementation.

The capture is from the supplied quantized GGUF checkpoint (the Ollama gemma3:1b Q4_K_M model). It is not numerically identical to activations from Google's full-precision Hugging Face checkpoint.

## Prerequisites

- Windows 10/11, Git, CMake, Visual Studio 2022 C++ build tools with the Desktop development with C++ workload.
- NVIDIA CUDA Toolkit compatible with your driver and a CUDA-capable CMake build of llama.cpp.
- The repository .venv with CUDA PyTorch and the packages in requirements.txt.
- The local Ollama GGUF blob. The default script path matches the model blob observed during development; override -ModelPath if your blob path differs.

The script clones upstream llama.cpp into tools/llama.cpp, backs up its original examples/eval-callback/eval-callback.cpp once, and temporarily replaces that example source with this capture callback. This is an isolated build tree; it does not modify Ollama's installation or model blob. To restore the original example source, copy eval-callback.cpp.gemma-sae-original back to eval-callback.cpp.

## Run

From the repository root in PowerShell:

    .\experiments\gguf_sae\run_capture_windows.ps1

Choose another layer or prompt:

    .\experiments\gguf_sae\run_capture_windows.ps1 -Layer 12 -Prompt "A financial bank approved the loan."

The first run clones and builds llama.cpp and can take several minutes. The script enables CUDA and builds the upstream llama-eval-callback target. If the CUDA Toolkit or Visual Studio C++ tools are missing, setup stops with the relevant error.

## Outputs

- sae_runs/gguf_layer12/activations.f32: raw float32 values, token-major, no header.
- sae_runs/gguf_layer12/activations.json: shape, tensor name, layer, token IDs and provenance.
- sae_runs/gguf_layer12/trained_sae.pt: trained SAE state and metrics.
- sae_runs/gguf_layer12/trained_sae.json: metrics and scientific caveats.

These outputs are local research artefacts and are intentionally not committed to Git.

## Validation and interpretation

The callback only accepts a tensor named exactly l_out-<layer> and checks that its hidden dimension is 1152. If the upstream llama.cpp graph changes tensor names or callback semantics, the capture fails rather than silently exporting a different tensor.

A single prompt is only a smoke test of the capture/training pipeline. It is not a useful corpus for discovering general features. For research, collect activations across a varied, balanced prompt corpus, retain prompt/token provenance, split prompts into training and held-out evaluation sets, and train the SAE on the training split only.

The exported block output is a residual-stream representation, not an attention map, MLP neuron activation, or final-normalized embedding. Feature labels are hypotheses. Reconstruction quality is not evidence of semantic interpretability, and causal effects require controlled interventions and replication.

## Upstream references

- llama.cpp evaluation callback example: https://github.com/ggml-org/llama.cpp/tree/master/examples/eval-callback
- llama.cpp callback API: https://github.com/ggml-org/llama.cpp/blob/master/ggml/include/ggml-backend.h
- GGUF tensor names are implementation details and can change between llama.cpp revisions.

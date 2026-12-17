# Local subject SAE (Ollama GGUF, NVIDIA)

This workflow does not use Hugging Face, a token, or a second model download. It captures activations from the GGUF blob already used by Ollama by running that same file through the repository's llama.cpp evaluation callback.

## Run

From the repository root in PowerShell:

```powershell
.\experiments\gguf_sae\run_subject_sae_windows.ps1
```

Optional:

```powershell
.\experiments\gguf_sae\run_subject_sae_windows.ps1 -Layer 12 -Steps 1500
```

The default model path is the locally observed Ollama Gemma 3 1B blob. If your Ollama installation uses a different blob, pass `-ModelPath` with its exact path.

The script captures 12 dinosaur prompts and 12 unrelated controls, excludes token position zero from SAE training, trains the Top-K SAE using local CUDA PyTorch when available, and ranks candidate features by subject/control activation gap and prevalence.

Outputs are written locally to `sae_runs/subject_dinosaurs/`. The SAE checkpoint and JSON report are not committed.

## Important limitation

This is the local capture + SAE training + feature-ranking stage. It does not yet perform SAE decoder-vector intervention during llama.cpp generation. The existing scalar-dimension intervention program is not equivalent to injecting an SAE feature. Do not describe a ranked feature as steering the model until the decoder-vector callback and autoregressive generation path have been implemented and validated. Feature ranking here is performed on the same prompts used for training; use separate held-out prompts for scientific validation.

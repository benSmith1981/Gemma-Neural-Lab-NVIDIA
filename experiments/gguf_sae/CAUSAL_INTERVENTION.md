# Causal residual-stream intervention

This experiment tests whether residual-stream coordinate 1038 causally affects Gemma 3 1B Q4_K_M next-token logits at `l_out-12` and `l_out-20`.

## Run on Windows

Pull the latest repository changes, open PowerShell at the repository root, and run:

```powershell
.\experiments\gguf_sae\run_causal_intervention_windows.ps1
```

The default run evaluates six prompts at layers 12 and 20 under four conditions: baseline (coordinate unchanged), coordinate 1038 zeroed, coordinate 1038 halved, and a zeroed control coordinate (500). This is 48 model evaluations and reloads the GGUF for each condition. The script rebuilds `llama-eval-callback` using the intervention callback.

Optional:

```powershell
.\experiments\gguf_sae\run_causal_intervention_windows.ps1 -Layers @(12)
.\experiments\gguf_sae\run_causal_intervention_windows.ps1 -ControlDimension 700
```

## Outputs

- `sae_runs/causal_intervention/<prompt>/layer_<N>_<condition>.csv`: complete next-token logit vector.
- `manifest.csv`: run conditions and file paths.
- `intervention_metrics.csv`: top-1 changes, top-5 overlap, logit RMSE, maximum absolute logit change and KL divergence from baseline.

## Interpretation and limitations

- A change relative to baseline means the intervention at that callback point changed the next-token logits for that prompt.
- Compare the dimension-1038 interventions with the control-coordinate intervention. A much larger effect for 1038 is evidence that this coordinate has unusual causal influence at that point.
- A top-1 token change is not required for a causal effect: the distribution can change while the most likely token remains the same.
- This is a next-token-logit test, not a full generated-answer comparison.
- The experiment uses a quantized GGUF checkpoint and the current local llama.cpp build. Conclusions are specific to this checkpoint and runtime.
- The callback requests the `l_out-N` tensor and edits it after its node has been evaluated. It requires a contiguous F32, F16 or BF16 tensor and aborts if the layout differs. The backend tensor read/write APIs are used for GPU-safe transfer.
- The callback API documents `ask=true` as an observation request and `ask=false` as the evaluated tensor callback. Validate the observed intervention count and inspect logs before interpreting results.
- If the build fails because the upstream llama.cpp API has changed, do not change the model or data. Share the compiler output so the callback can be adapted to that exact checkout.

The test does not establish that dimension 1038 has a particular semantic meaning.
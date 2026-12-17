# Causal validation and token-position experiment

This follow-up checks repeatability, prompt sensitivity and whether coordinate 1038 acts through the final prompt token or across the entire residual sequence.

## Run

```powershell
.\experiments\gguf_sae\run_causal_validation_windows.ps1
```

It runs six prompts with deliberately varied endings, at layers 12 and 20. Conditions include two identical baseline runs, zeroing dimension 1038 across all positions, zeroing it only at the final token position, halving it only at the final position, and zeroing three control dimensions (500, 700 and 900) across all positions.

Total: 96 evaluations (6 prompts x 2 layers x 8 conditions).

## Output

`sae_runs/causal_validation/intervention_metrics.csv` contains repeat-baseline comparisons and intervention effects.

## Interpretation

- Baseline repeat RMSE should be zero (or extremely close to zero) and top-1 should match. If not, investigate nondeterminism or execution differences.
- Prompt baselines should be compared by their full logit vectors and top tokens. Repeated top-1 token IDs are not automatically a bug, but varied prompt endings make the check more informative.
- Compare final-token-only effects with all-position effects. A smaller final-token effect suggests that earlier prompt positions contribute to the intervention effect.
- Compare dimension 1038 against three control coordinates. One control is not enough to characterize ordinary coordinate sensitivity.
- `GEMMA_INT_TOKEN=-1` means all token positions, `-2` means only the final token position, and a non-negative value selects that zero-based position.
- This still measures next-token logits after a single prompt prefill. It is not a full autoregressive generation test.

The callback changes the evaluated `l_out-N` tensor. Treat results as specific to this quantized GGUF and llama.cpp build until independently replicated.
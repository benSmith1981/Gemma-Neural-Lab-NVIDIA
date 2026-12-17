"""Analyse multi-prompt GGUF activation captures without training an SAE."""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path
import numpy as np

def analyse_capture(raw_path: Path, metadata_path: Path, dimension: int) -> dict:
    meta = json.loads(metadata_path.read_text(encoding="utf-8"))
    hidden, tokens = int(meta["hidden_size"]), int(meta["token_count"])
    values = np.fromfile(raw_path, dtype=np.float32)
    if values.size != hidden * tokens:
        raise ValueError(f"{raw_path}: expected {hidden*tokens} values, found {values.size}")
    if not np.isfinite(values).all(): raise ValueError(f"{raw_path}: non-finite values")
    if not 0 <= dimension < hidden: raise ValueError(f"Dimension {dimension} outside hidden size {hidden}")
    x = values.reshape(tokens, hidden)
    if tokens < 2: raise ValueError(f"{raw_path}: only {tokens} token; cannot exclude first position")
    ordinary = x[1:]
    means = ordinary.mean(axis=0)
    abs_means = np.abs(ordinary).mean(axis=0)
    order = np.argsort(abs_means)[::-1]
    rank = int(np.flatnonzero(order == dimension)[0]) + 1
    return {"prompt_id": raw_path.parent.name, "layer": int(meta["layer_index_zero_based"]),
        "tensor_name": meta["tensor_name"], "token_count": tokens, "ordinary_token_count": tokens-1,
        "target_dimension": dimension, "target_signed_mean": float(means[dimension]),
        "target_mean_absolute": float(abs_means[dimension]), "target_std": float(ordinary[:,dimension].std()),
        "target_rank_by_mean_absolute": rank,
        "target_to_runner_up_ratio": float(abs_means[dimension] / max(abs_means[order[1]], 1e-12)),
        "top_dimension": int(order[0]), "top_dimension_mean_absolute": float(abs_means[order[0]]),
        "second_dimension": int(order[1]), "second_dimension_mean_absolute": float(abs_means[order[1]]),
        "position_zero_target_activation": float(x[0,dimension]),
        "ordinary_target_min": float(ordinary[:,dimension].min()),
        "ordinary_target_max": float(ordinary[:,dimension].max())}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="sae_runs/outlier_channel_study")
    parser.add_argument("--dimension", type=int, default=1038)
    args = parser.parse_args()
    root = Path(args.root)
    records, errors = [], []
    for meta_path in sorted(root.glob("*/layer_*.json")):
        raw_path = meta_path.with_suffix(".f32")
        if not raw_path.exists(): errors.append(f"Missing {raw_path}"); continue
        try: records.append(analyse_capture(raw_path, meta_path, args.dimension))
        except Exception as exc: errors.append(f"{meta_path}: {exc}")
    if not records: raise SystemExit("No valid captures found. " + "; ".join(errors))
    detail = root / "capture_metrics.csv"
    with detail.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)
    summary = []
    for layer in sorted({r["layer"] for r in records}):
        group = [r for r in records if r["layer"] == layer]
        ranks = [r["target_rank_by_mean_absolute"] for r in group]
        ratios = [r["target_to_runner_up_ratio"] for r in group]
        acts = [r["target_mean_absolute"] for r in group]
        summary.append({"layer": layer, "prompt_count": len(group),
            "dimension_1038_top_rank_count": sum(v == 1 for v in ranks),
            "dimension_1038_median_rank": float(np.median(ranks)),
            "dimension_1038_median_mean_absolute": float(np.median(acts)),
            "dimension_1038_median_runner_up_ratio": float(np.median(ratios)),
            "dimension_1038_min_runner_up_ratio": float(np.min(ratios))})
    summary_path = root / "layer_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0])); writer.writeheader(); writer.writerows(summary)
    print(f"Analysed {len(records)} captures; {len(errors)} issues.")
    print("LAYER SUMMARY (each prompt weighted equally)")
    for r in summary:
        print(f"Layer {r['layer']:2d} | prompts {r['prompt_count']:2d} | rank-1 {r['dimension_1038_top_rank_count']:2d}/{r['prompt_count']:2d} | median rank {r['dimension_1038_median_rank']:5.1f} | median abs {r['dimension_1038_median_mean_absolute']:10.2f} | median ratio {r['dimension_1038_median_runner_up_ratio']:7.2f}x")
    print(f"Details: {detail}")
    print(f"Summary: {summary_path}")
    for error in errors: print("ISSUE:", error)

if __name__ == "__main__": main()
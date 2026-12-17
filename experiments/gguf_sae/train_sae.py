"""Train the repository TopK SAE on activation vectors captured from a GGUF model."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

# Add the repository root so the shared sae_lab.py module is importable
# when this script is launched from its experiments/gguf_sae directory.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from sae_lab import train_topk_sae

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", default="sae_runs/gguf_layer12/activations",
                        help="Capture file prefix, without .f32 or .json")
    parser.add_argument("--expansion", type=int, default=4)
    parser.add_argument("--k", type=int, default=32)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--output", default="sae_runs/gguf_layer12/trained_sae.pt")
    args = parser.parse_args()

    prefix = Path(args.prefix)
    raw_path, meta_path = prefix.with_suffix(".f32"), prefix.with_suffix(".json")
    if not raw_path.is_file() or not meta_path.is_file():
        raise FileNotFoundError(f"Expected both {raw_path} and {meta_path}. Run capture first.")
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    hidden, token_count = int(metadata["hidden_size"]), int(metadata["token_count"])
    if hidden != 1152:
        raise ValueError(f"Expected Gemma 3 1B hidden size 1152, received {hidden}.")
    values = np.fromfile(raw_path, dtype=np.float32)
    expected = token_count * hidden
    if values.size != expected:
        raise ValueError(f"Activation file has {values.size} values; metadata requires {expected}.")
    if token_count < 2:
        raise ValueError("At least two token vectors are required to train an SAE.")
    if not np.isfinite(values).all():
        raise ValueError("Activation file contains NaN or infinite values.")

    activations = torch.from_numpy(values.reshape(token_count, hidden).copy())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sae, metrics = train_topk_sae(
        activations, expansion=args.expansion, k=args.k, steps=args.steps,
        seed=args.seed, device=device
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "sae_state_dict": {key: value.detach().cpu() for key, value in sae.state_dict().items()},
        "metrics": metrics,
        "capture_metadata": metadata,
        "training": {"expansion": args.expansion, "k": args.k, "steps": args.steps,
                     "seed": args.seed, "device": device}
    }, output)
    report_path = output.with_suffix(".json")
    report_path.write_text(json.dumps({
        "capture": metadata,
        "training": {"expansion": args.expansion, "k": args.k, "steps": args.steps,
                     "seed": args.seed, "device": device},
        "metrics": metrics,
        "scientific_note": (
            "This SAE is trained on the activation stream exported by the GGUF/llama.cpp callback. "
            "GGUF weight quantization can change activations relative to full-precision Gemma weights. "
            "A single prompt is a smoke test, not a representative feature-discovery corpus."
        )
    }, indent=2), encoding="utf-8")
    print(f"Saved SAE checkpoint: {output}")
    print(f"Saved metrics: {report_path}")
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()

import argparse, csv, math
from pathlib import Path
import numpy as np

def read_logits(path):
    a=np.genfromtxt(path, delimiter=",", names=True)
    return a["logit"].astype(np.float64)

def softmax(x):
    z=x-np.max(x); e=np.exp(z); return e/e.sum()

def metrics(base, test):
    pb=softmax(base); pt=softmax(test)
    eps=1e-12
    kl=float(np.sum(pb*np.log((pb+eps)/(pt+eps))))
    topb=np.argsort(base)[-5:][::-1]; topt=np.argsort(test)[-5:][::-1]
    return {
        "baseline_top1":int(topb[0]), "intervention_top1":int(topt[0]),
        "top1_changed":int(topb[0]!=topt[0]),
        "top5_overlap":len(set(topb.tolist()) & set(topt.tolist())),
        "logit_rmse":float(np.sqrt(np.mean((base-test)**2))),
        "max_abs_logit_change":float(np.max(np.abs(base-test))),
        "kl_baseline_to_intervention":kl,
        "baseline_top1_probability":float(pb[topb[0]]),
        "intervention_baseline_token_probability":float(pt[topb[0]])
    }

p=argparse.ArgumentParser(); p.add_argument("--root",default="sae_runs/causal_intervention"); a=p.parse_args()
root=Path(a.root); rows=[]
with (root/"manifest.csv").open(newline="",encoding="utf-8-sig") as f: manifest=list(csv.DictReader(f))
groups={}
for r in manifest: groups[(r["PromptId"],int(r["Layer"]))]={**groups.get((r["PromptId"],int(r["Layer"])),{}),r["Case"]:r["File"]}
for (prompt,layer), cases in sorted(groups.items()):
    if "baseline" not in cases: continue
    base=read_logits(cases["baseline"])
    for case in ("zero_1038","half_1038","zero_control"):
        if case not in cases: continue
        test=read_logits(cases[case])
        if len(base)!=len(test): raise ValueError(f"Vocab size mismatch for {prompt}/{layer}/{case}")
        rows.append({"prompt_id":prompt,"layer":layer,"condition":case,**metrics(base,test)})
out=root/"intervention_metrics.csv"
with out.open("w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print(f"Wrote {out} ({len(rows)} comparisons)")
for layer in sorted({r["layer"] for r in rows}):
    print(f"\nLayer {layer}")
    for case in ("zero_1038","half_1038","zero_control"):
        rr=[r for r in rows if r["layer"]==layer and r["condition"]==case]
        if rr:
            print(f"  {case:14s} top-1 flips {sum(x["top1_changed"] for x in rr)}/{len(rr)}; mean KL {np.mean([x["kl_baseline_to_intervention"] for x in rr]):.6g}; mean logit RMSE {np.mean([x["logit_rmse"] for x in rr]):.6g}")
print("\nInterpretation: changes in next-token logits show a causal effect at the measured residual-stream point; they do not by themselves identify a semantic feature.")
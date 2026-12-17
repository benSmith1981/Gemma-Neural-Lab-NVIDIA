import argparse, csv
from pathlib import Path
import numpy as np

def read_logits(path):
    a=np.genfromtxt(path,delimiter=",",names=True)
    return np.asarray(a["logit"],dtype=np.float64)
def softmax(x):
    z=x-np.max(x); e=np.exp(z); return e/e.sum()
def metrics(base,test):
    pb=softmax(base); pt=softmax(test); eps=1e-12
    ib=int(np.argmax(base)); it=int(np.argmax(test))
    tb=set(np.argsort(base)[-5:].tolist()); tt=set(np.argsort(test)[-5:].tolist())
    return {"baseline_top1":ib,"intervention_top1":it,"top1_changed":int(ib!=it),"top5_overlap":len(tb&tt),
      "logit_rmse":float(np.sqrt(np.mean((base-test)**2))),"max_abs_logit_change":float(np.max(np.abs(base-test))),
      "kl_baseline_to_intervention":float(np.sum(pb*np.log((pb+eps)/(pt+eps)))),
      "baseline_top1_probability":float(pb[ib]),"intervention_baseline_token_probability":float(pt[ib])}
p=argparse.ArgumentParser(); p.add_argument("--root",default="sae_runs/causal_intervention"); a=p.parse_args(); root=Path(a.root)
with (root/"manifest.csv").open(newline="",encoding="utf-8-sig") as f: manifest=list(csv.DictReader(f))
groups={}
for r in manifest: groups.setdefault((r["PromptId"],int(r["Layer"])),{})[r["Case"]]=r["File"]
rows=[]
for (prompt,layer),cases in sorted(groups.items()):
    if "baseline_a" in cases and "baseline_b" in cases:
        x=read_logits(cases["baseline_a"]); y=read_logits(cases["baseline_b"])
        if len(x)!=len(y): raise ValueError("Repeat baseline vocabulary mismatch")
        rows.append({"prompt_id":prompt,"layer":layer,"condition":"baseline_repeat","baseline_top1":int(np.argmax(x)),"intervention_top1":int(np.argmax(y)),
          "top1_changed":int(np.argmax(x)!=np.argmax(y)),"top5_overlap":len(set(np.argsort(x)[-5:])&set(np.argsort(y)[-5:])),
          "logit_rmse":float(np.sqrt(np.mean((x-y)**2))),"max_abs_logit_change":float(np.max(np.abs(x-y))),
          "kl_baseline_to_intervention":float(np.sum(softmax(x)*np.log((softmax(x)+1e-12)/(softmax(y)+1e-12)))),
          "baseline_top1_probability":float(np.max(softmax(x))),"intervention_baseline_token_probability":float(softmax(y)[np.argmax(x)])})
    basekey="baseline_a" if "baseline_a" in cases else "baseline"
    if basekey not in cases: continue
    base=read_logits(cases[basekey])
    for case,path in cases.items():
        if case in ("baseline_a","baseline_b","baseline"): continue
        test=read_logits(path)
        if len(base)!=len(test): raise ValueError(f"Vocab mismatch: {prompt}/{layer}/{case}")
        rows.append({"prompt_id":prompt,"layer":layer,"condition":case,**metrics(base,test)})
if not rows: raise RuntimeError("No comparable logits found.")
with (root/"intervention_metrics.csv").open("w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print("Wrote {} ({} comparisons)".format(root / "intervention_metrics.csv", len(rows)))
for layer in sorted({r["layer"] for r in rows}):
    print("\\nLayer {}".format(layer))
    for case in sorted({r["condition"] for r in rows}):
        rr=[r for r in rows if r["layer"]==layer and r["condition"]==case]
        if rr:
            flips=sum(x["top1_changed"] for x in rr)
            mean_kl=float(np.mean([x["kl_baseline_to_intervention"] for x in rr]))
            mean_rmse=float(np.mean([x["logit_rmse"] for x in rr]))
            print("  {:18s} top-1 changes {}/{}; mean KL {:.6g}; RMSE {:.6g}".format(case,flips,len(rr),mean_kl,mean_rmse))

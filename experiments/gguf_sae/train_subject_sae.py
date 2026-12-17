"""Train and rank a local GGUF SAE using captured Ollama Gemma activations."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import sys
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
import numpy as np
import torch
from sae_lab import train_topk_sae

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",default="sae_runs/subject_dinosaurs")
    p.add_argument("--expansion",type=int,default=4)
    p.add_argument("--k",type=int,default=32)
    p.add_argument("--steps",type=int,default=1000)
    p.add_argument("--output",default="sae_runs/subject_dinosaurs/subject_sae.pt")
    a=p.parse_args()
    root=Path(a.root)
    manifest=json.loads((root/"manifest.json").read_text(encoding="utf-8-sig"))
    rows=[]; groups=[]
    hidden=None
    for item in manifest:
        prefix=root/item["id"]/"layer"
        raw=prefix.with_suffix(".f32"); meta_path=prefix.with_suffix(".json")
        if not raw.exists() or not meta_path.exists():
            raise FileNotFoundError(f"Missing capture for {item['id']}: {raw}")
        meta=json.loads(meta_path.read_text(encoding="utf-8"))
        h,n=int(meta["hidden_size"]),int(meta["token_count"])
        if hidden is None: hidden=h
        if h!=hidden: raise ValueError("Capture hidden dimensions differ.")
        values=np.fromfile(raw,dtype=np.float32)
        if values.size!=h*n or not np.isfinite(values).all():
            raise ValueError(f"Invalid activation capture: {raw}")
        # Exclude BOS at position zero consistently with the earlier outlier analysis.
        x=values.reshape(n,h)[1:]
        if len(x): rows.append(torch.from_numpy(x.copy())); groups.extend([item["group"]]*len(x))
    if not rows: raise ValueError("No activation rows found.")
    acts=torch.cat(rows,dim=0)
    device="cuda" if torch.cuda.is_available() else "cpu"
    sae,metrics=train_topk_sae(acts,expansion=a.expansion,k=a.k,steps=a.steps,device=device,seed=17)
    with torch.no_grad():
        codes=[]
        for start in range(0,len(acts),512):
            codes.append(sae.encode(acts[start:start+512].to(device))[0].cpu())
        codes=torch.cat(codes)
    labels=np.asarray(groups)
    subject=codes[torch.from_numpy(labels=="subject")]
    control=codes[torch.from_numpy(labels=="control")]
    sm=subject.mean(0); cm=control.mean(0)
    sp=(subject>0).float().mean(0); cp=(control>0).float().mean(0)
    pooled=torch.sqrt((subject.var(0,unbiased=False)+control.var(0,unbiased=False))/2).clamp_min(1e-6)
    d=(sm-cm)/pooled
    order=torch.argsort(d,descending=True)[:100]
    ranked=[{"feature":int(i),"subject_mean_activation":float(sm[i]),"control_mean_activation":float(cm[i]),
             "activation_gap":float(sm[i]-cm[i]),"standardised_gap":float(d[i]),
             "subject_active_fraction":float(sp[i]),"control_active_fraction":float(cp[i]),
             "prevalence_gap":float(sp[i]-cp[i])} for i in order]
    output=Path(a.output); output.parent.mkdir(parents=True,exist_ok=True)
    torch.save({"sae_state_dict":{k:v.detach().cpu() for k,v in sae.state_dict().items()},
                "metrics":metrics,"ranked_features":ranked,"training":vars(a)},output)
    report={"source":"local Ollama GGUF through llama.cpp callback","layer":manifest[0]["layer"],
            "hidden_size":hidden,"activation_vectors":len(acts),"subject_prompts":sum(x["group"]=="subject" for x in manifest),
            "control_prompts":sum(x["group"]=="control" for x in manifest),"metrics":metrics,
            "ranked_features":ranked,"note":"Ranking uses training prompts; validate shortlisted features on new held-out prompts."}
    output.with_suffix(".json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps({"checkpoint":str(output),"report":str(output.with_suffix(".json")),
                      "device":device,"metrics":metrics,"top_features":ranked[:10]},indent=2))
if __name__=="__main__": main()

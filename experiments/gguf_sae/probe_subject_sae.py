"""Probe an existing local GGUF SAE on new prompt groups."""
from __future__ import annotations
import argparse, json, os, subprocess, tempfile, sys
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
import numpy as np
import torch
from sae_lab import TopKSAE

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",default=".")
    p.add_argument("--layer",type=int,default=12)
    p.add_argument("--model",default=os.path.expandvars(r"%USERPROFILE%\.ollama\models\blobs\sha256-7cd4618c1faf8b7233c6c906dac1694b6a47684b37b8895d470ac688520b9c01"))
    p.add_argument("--prompts",required=True,help="JSON file: {positive:[...], negative:[...]}")
    p.add_argument("--output",default="sae_runs/general_concepts/prompt_probe.json")
    a=p.parse_args()
    root=Path(a.root).resolve()
    exe_candidates=[root/"tools/llama.cpp/build/bin/Release/llama-eval-callback.exe",root/"tools/llama.cpp/build/bin/llama-eval-callback.exe"]
    exe=next((x for x in exe_candidates if x.exists()),None)
    if exe is None: raise FileNotFoundError("llama-eval-callback.exe is missing. Run the local subject SAE experiment once to build it.")
    model=Path(os.path.expandvars(a.model))
    if not model.exists(): raise FileNotFoundError(f"Local Ollama GGUF blob not found: {model}")
    ckpt=root/"sae_runs/general_concepts/subject_sae.pt"
    if not ckpt.exists(): raise FileNotFoundError(f"General-purpose SAE checkpoint not found: {ckpt}. In the app, click Build / refresh general SAE first, or use Investigate concept to trigger automatic training.")
    with open(a.prompts,encoding="utf-8") as f: groups=json.load(f)
    for name in ("positive","negative"):
        if not groups.get(name): raise ValueError(f"Add at least one {name} prompt.")
    training_report=root/"sae_runs/general_concepts/subject_sae.json"
    if not training_report.exists(): raise FileNotFoundError("SAE training report is missing; retrain the SAE first.")
    trained_layer=int(json.loads(training_report.read_text(encoding="utf-8"))["layer"])
    if trained_layer != a.layer: raise ValueError(f"The saved SAE was trained on layer {trained_layer}, but this probe selected layer {a.layer}. Select layer {trained_layer} or retrain the SAE at the new layer.")
    try: payload=torch.load(ckpt,map_location="cpu",weights_only=True)
    except TypeError: payload=torch.load(ckpt,map_location="cpu")
    metrics=payload["metrics"]; state=payload["sae_state_dict"]
    sae=TopKSAE(int(metrics["d_in"]),int(metrics["d_sae"]),int(metrics["k"]))
    sae.load_state_dict(state); sae.eval()
    device="cuda" if torch.cuda.is_available() else "cpu"; sae.to(device)
    rows=[]
    with tempfile.TemporaryDirectory(prefix="gemma_sae_probe_") as tmp:
        for group in ("positive","negative"):
            for index,prompt in enumerate(groups[group],1):
                prefix=Path(tmp)/f"{group}_{index:02d}"/"layer"
                prefix.parent.mkdir(parents=True,exist_ok=True)
                env=os.environ.copy(); env["GEMMA_SAE_LAYER"]=str(a.layer); env["GEMMA_SAE_OUTPUT_PREFIX"]=str(prefix)
                result=subprocess.run([str(exe),"-m",str(model),"-p",prompt,"-ngl","99"],cwd=root,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
                if result.returncode: raise RuntimeError(f"Capture failed for {group} prompt {index}:\n{result.stdout[-5000:]}")
                meta=json.loads(prefix.with_suffix(".json").read_text(encoding="utf-8"))
                h,n=int(meta["hidden_size"]),int(meta["token_count"])
                x=np.fromfile(prefix.with_suffix(".f32"),dtype=np.float32)
                if x.size!=h*n: raise ValueError(f"Invalid capture size for {group} prompt {index}.")
                activations=torch.from_numpy(x.reshape(n,h)[1:].copy()).to(device)
                with torch.no_grad(): codes=sae.encode(activations)[0].cpu()
                rows.append({"group":group,"prompt":prompt,"mean_codes":codes.mean(0).numpy(),"active_fraction":(codes>0).float().mean(0).numpy()})
    pos=[r for r in rows if r["group"]=="positive"]; neg=[r for r in rows if r["group"]=="negative"]
    pm=np.mean([r["mean_codes"] for r in pos],axis=0); nm=np.mean([r["mean_codes"] for r in neg],axis=0)
    pa=np.mean([r["active_fraction"] for r in pos],axis=0); na=np.mean([r["active_fraction"] for r in neg],axis=0)
    pooled=np.sqrt((np.var([r["mean_codes"] for r in pos],axis=0)+np.var([r["mean_codes"] for r in neg],axis=0))/2).clip(1e-6)
    gap=pm-nm; score=gap/pooled
    ids=np.argsort(score)[::-1][:30]
    ranked=[]
    for fid in ids:
        top=sorted(rows,key=lambda r:r["mean_codes"][fid],reverse=True)[:3]
        ranked.append({"feature":int(fid),"positive_mean":float(pm[fid]),"negative_mean":float(nm[fid]),"activation_gap":float(gap[fid]),"standardised_gap":float(score[fid]),"positive_active_fraction":float(pa[fid]),"negative_active_fraction":float(na[fid]),"top_prompt_examples":[{"group":r["group"],"prompt":r["prompt"],"mean_activation":float(r["mean_codes"][fid])} for r in top]})
    report={"layer":a.layer,"device":device,"positive_prompt_count":len(pos),"negative_prompt_count":len(neg),"ranked_features":ranked,"prompt_scores":[{"group":r["group"],"prompt":r["prompt"],"top_features":[int(i) for i in np.argsort(r["mean_codes"])[-10:][::-1]]} for r in rows],"caveat":"These are SAE features associated with the supplied prompt sets, not definitive semantic labels. Use balanced and held-out prompts."}
    out=root/a.output; out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps({"output":str(out),"device":device,"ranked_features":ranked[:15]},indent=2))
if __name__=="__main__": main()

"""Sparse autoencoder tools for Gemma Neural Lab.

A Top-K SAE learns a sparse set of feature directions from real residual-stream
activations. It is an exploratory dictionary, not a guaranteed semantic ontology.
"""
from __future__ import annotations
import numpy as np
import torch
from torch import nn

class TopKSAE(nn.Module):
    def __init__(self, d_in: int, d_sae: int, k: int):
        super().__init__()
        self.encoder = nn.Linear(d_in, d_sae)
        self.decoder = nn.Linear(d_sae, d_in, bias=False)
        self.decoder.bias = nn.Parameter(torch.zeros(d_in))
        self.k = int(k)
        nn.init.kaiming_uniform_(self.encoder.weight, a=np.sqrt(5))
        nn.init.kaiming_uniform_(self.decoder.weight, a=np.sqrt(5))
    def forward(self, x):
        pre = self.encoder(x - self.decoder.bias)
        positive = torch.relu(pre)
        values, indices = torch.topk(positive, k=min(self.k, positive.shape[-1]), dim=-1)
        sparse = torch.zeros_like(positive).scatter_(-1, indices, values)
        reconstruction = self.decoder(sparse)
        return reconstruction, sparse, pre

def collect_activations(tok, model, device, texts, layer, max_length=192):
    rows, labels = [], []
    for text in texts:
        encoded = tok(text, return_tensors="pt", truncation=True, max_length=max_length).to(device)
        with torch.no_grad():
            out = model(**encoded, output_hidden_states=True, use_cache=False, return_dict=True)
        h = out.hidden_states[layer + 1][0].float().detach()
        rows.append(h.cpu())
        labels.extend(tok.convert_ids_to_tokens(encoded["input_ids"][0].detach().cpu().tolist()))
    return torch.cat(rows, dim=0), labels

def train_topk_sae(activations, expansion=2, k=32, steps=500, learning_rate=1e-3, seed=17):
    torch.manual_seed(int(seed))
    x = activations.float()
    device = x.device
    d_in = x.shape[-1]
    sae = TopKSAE(d_in, d_in * int(expansion), int(k)).to(device)
    opt = torch.optim.Adam(sae.parameters(), lr=float(learning_rate))
    history = []
    batch_size = min(256, x.shape[0])
    for step in range(int(steps)):
        idx = torch.randint(0, x.shape[0], (batch_size,), device=device)
        batch = x[idx]
        recon, sparse, _ = sae(batch)
        mse = torch.mean((recon - batch) ** 2)
        # Top-K enforces exact activation sparsity; auxiliary L1 discourages
        # unnecessarily large feature magnitudes without replacing Top-K.
        loss = mse + 1e-4 * sparse.abs().mean()
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(sae.parameters(), 1.0)
        opt.step()
        if (step + 1) % max(1, int(steps) // 20) == 0 or step == 0:
            history.append({"step": step + 1, "loss": float(loss.detach().cpu()),
                            "mse": float(mse.detach().cpu()),
                            "l0": float((sparse > 0).float().sum(-1).mean().detach().cpu())})
    with torch.no_grad():
        recon, sparse, _ = sae(x)
        mse = float(torch.mean((recon-x)**2).cpu())
        variance = float(torch.var(x, unbiased=False).cpu())
        explained = 1.0 - mse / max(variance, 1e-12)
        norms = torch.linalg.vector_norm(sae.decoder.weight, dim=0).clamp_min(1e-8)
        sae.decoder.weight.div_(norms.unsqueeze(0))
        # Rescale encoder columns inversely to preserve the represented function.
        sae.encoder.weight.mul_(norms.unsqueeze(1))
    return sae, {"mse": mse, "variance": variance, "explained_variance": explained,
                 "n_samples": int(x.shape[0]), "d_in": int(d_in),
                 "d_sae": int(d_in*int(expansion)), "k": int(k),
                 "history": history, "feature_density": float((sparse > 0).float().mean().cpu())}

def feature_summary(sae, activations, token_labels, top_n=24):
    with torch.no_grad():
        _, acts, _ = sae(activations.float())
        mean = acts.mean(0)
        active = (acts > 0).float().mean(0)
        values, ids = torch.topk(mean, min(int(top_n), mean.numel()))
        rows=[]
        for value, fid in zip(values.cpu().tolist(), ids.cpu().tolist()):
            scores=acts[:,fid].cpu().numpy()
            top=np.argsort(scores)[-min(8,len(scores)):][::-1]
            rows.append({"feature":int(fid),"mean_activation":float(value),
                         "active_fraction":float(active[fid].cpu()),
                         "top_tokens":[{"token":str(token_labels[i]),"activation":float(scores[i])} for i in top]})
    return rows, acts.detach()


def probe_features(tok, model, device, text, layer_index, sae, top_per_token=5):
    """Find SAE features activated by each token in a user-supplied example."""
    encoded = tok(text, return_tensors="pt", truncation=True, max_length=192).to(device)
    with torch.no_grad():
        out = model(**encoded, output_hidden_states=True, use_cache=False, return_dict=True)
        vectors = out.hidden_states[layer_index + 1][0].float()
        _, sparse, _ = sae.to(device)(vectors)
    tokens = tok.convert_ids_to_tokens(encoded["input_ids"][0].detach().cpu().tolist())
    rows = []
    for position, token in enumerate(tokens):
        values, ids = torch.topk(sparse[position], min(int(top_per_token), sparse.shape[-1]))
        for value, feature_id in zip(values.detach().cpu().tolist(), ids.detach().cpu().tolist()):
            if value > 0:
                rows.append({"position": int(position), "token": str(token),
                             "feature": int(feature_id), "activation": float(value)})
    return rows

def steer_with_sae_feature(tok, model, device, prompt, layer_index, sae, feature_id, strength=1.0, max_new_tokens=100):
    """Intervene on one SAE code, decode the change, and add it to the residual stream.

    strength is measured in units of the selected feature's mean positive
    activation on the current layer output. Positive values amplify; negative
    values suppress. The intervention is temporary and does not change weights.
    """
    formatted = format_prompt(tok, prompt)
    inputs = tok(formatted, return_tensors="pt", truncation=True, max_length=256).to(device)
    sae = sae.to(device)
    sae.eval()
    blocks = find_layers(model)
    if layer_index < 0 or layer_index >= len(blocks):
        raise ValueError("Layer index is outside the transformer.")
    feature_id = int(feature_id)
    if feature_id < 0 or feature_id >= sae.decoder.weight.shape[1]:
        raise ValueError("Feature index is outside the SAE dictionary.")
    diagnostics = {}
    def hook(_module, _inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        original_dtype = hidden.dtype
        x = hidden.float()
        with torch.no_grad():
            pre = sae.encoder(x - sae.decoder.bias)
            positive = torch.relu(pre)
            values, indices = torch.topk(positive, k=min(sae.k, positive.shape[-1]), dim=-1)
            sparse = torch.zeros_like(positive).scatter_(-1, indices, values)
            baseline_reconstruction = sae.decoder(sparse)
            before = sparse[..., feature_id]
            reference = before[before > 0].mean() if torch.any(before > 0) else positive.mean().clamp_min(1e-4)
            after = torch.clamp(before + float(strength) * reference, min=0.0)
            changed_sparse = sparse.clone()
            changed_sparse[..., feature_id] = after
            edited_reconstruction = sae.decoder(changed_sparse)
            delta = edited_reconstruction - baseline_reconstruction
            changed = (x + delta).to(original_dtype)
            diagnostics.update({
                "feature": feature_id,
                "mean_feature_activation_before": float(before.mean().cpu()),
                "mean_feature_activation_after": float(after.mean().cpu()),
                "mean_residual_delta_norm": float(torch.linalg.vector_norm(delta, dim=-1).mean().cpu()),
                "active_token_fraction": float((before > 0).float().mean().cpu())
            })
        return (changed,) + output[1:] if isinstance(output, tuple) else changed
    handle=blocks[layer_index].register_forward_hook(hook)
    try:
        with torch.no_grad():
            generated=model.generate(**inputs,max_new_tokens=int(max_new_tokens),do_sample=False,use_cache=False)
        answer=tok.decode(generated[0,inputs["input_ids"].shape[1]:],skip_special_tokens=True).strip()
    finally:
        handle.remove()
    return answer, diagnostics

def find_layers(model):
    for obj in [getattr(getattr(model,"model",None),"layers",None),
                getattr(getattr(getattr(model,"language_model",None),"model",None),"layers",None),
                getattr(getattr(model,"language_model",None),"layers",None)]:
        if obj is not None: return obj
    raise RuntimeError("Could not locate transformer blocks.")

def format_prompt(tok, prompt):
    try: return tok.apply_chat_template([{"role":"user","content":prompt}],tokenize=False,add_generation_prompt=True)
    except Exception: return prompt

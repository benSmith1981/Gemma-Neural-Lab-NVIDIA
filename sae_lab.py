"""Sparse autoencoder tools for Gemma Neural Lab.

This is a compact experimental Top-K SAE. It excludes tokenizer special tokens
from training, retains source context for feature interpretation, and reports
reconstruction and feature-usage diagnostics separately.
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
        return self.decoder(sparse), sparse, pre


def collect_activations(tok, model, device, texts, layer, max_length=192, return_metadata=False):
    """Collect ordinary-text token activations, excluding BOS/EOS and chat markers."""
    rows, labels, metadata = [], [], []
    special_ids = set(getattr(tok, "all_special_ids", []) or [])
    for source_index, text in enumerate(texts):
        encoded = tok(text, return_tensors="pt", truncation=True, max_length=max_length,
                      add_special_tokens=False).to(device)
        with torch.no_grad():
            out = model(**encoded, output_hidden_states=True, use_cache=False, return_dict=True)
        vectors = out.hidden_states[layer + 1][0].float().detach().cpu()
        token_ids = encoded["input_ids"][0].detach().cpu().tolist()
        tokens = tok.convert_ids_to_tokens(token_ids)
        for position, (token_id, token) in enumerate(zip(token_ids, tokens)):
            if token_id in special_ids:
                continue
            rows.append(vectors[position:position + 1])
            labels.append(str(token))
            metadata.append({"source_index": source_index, "source_text": str(text),
                             "token_position": position, "token": str(token)})
    if not rows:
        raise ValueError("No ordinary text tokens were collected. Check the training examples and tokenizer.")
    activations = torch.cat(rows, dim=0)
    return (activations, labels, metadata) if return_metadata else (activations, labels)


def train_topk_sae(activations, expansion=2, k=32, steps=500, learning_rate=1e-3,
                   seed=17, device=None):
    """Train on the requested accelerator, keeping the dataset on CPU until batches are sampled."""
    torch.manual_seed(int(seed))
    target = torch.device(device) if device else activations.device
    x_cpu = activations.detach().float().cpu()
    d_in = x_cpu.shape[-1]
    sae = TopKSAE(d_in, d_in * int(expansion), int(k)).to(target)
    opt = torch.optim.Adam(sae.parameters(), lr=float(learning_rate))
    history = []
    batch_size = min(256, x_cpu.shape[0])
    for step in range(int(steps)):
        idx = torch.randint(0, x_cpu.shape[0], (batch_size,))
        batch = x_cpu[idx].to(target)
        recon, sparse, _ = sae(batch)
        mse = torch.mean((recon - batch) ** 2)
        loss = mse + 1e-4 * sparse.abs().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(sae.parameters(), 1.0)
        opt.step()
        if (step + 1) % max(1, int(steps) // 20) == 0 or step == 0:
            history.append({"step": step + 1, "loss": float(loss.detach().cpu()),
                            "mse": float(mse.detach().cpu()),
                            "l0": float((sparse > 0).float().sum(-1).mean().detach().cpu())})
    with torch.no_grad():
        all_codes = []
        all_recon_errors = []
        for start in range(0, len(x_cpu), 512):
            batch = x_cpu[start:start + 512].to(target)
            recon, sparse, _ = sae(batch)
            all_codes.append(sparse.detach().cpu())
            all_recon_errors.append(((recon - batch) ** 2).mean(dim=-1).detach().cpu())
        codes = torch.cat(all_codes, dim=0)
        per_token_mse = torch.cat(all_recon_errors, dim=0)
        recon_mse = float(per_token_mse.mean())
        variance = float(torch.var(x_cpu, unbiased=False))
        explained = 1.0 - recon_mse / max(variance, 1e-12)
        active_fraction = (codes > 0).float().mean(dim=0)
        mean_activation = codes.mean(dim=0)
        dead = int((active_fraction == 0).sum())
        sae.eval()
    metrics = {
        "mse": recon_mse, "variance": variance, "explained_variance": explained,
        "n_samples": int(x_cpu.shape[0]), "d_in": int(d_in),
        "d_sae": int(d_in * int(expansion)), "k": int(k),
        "history": history, "feature_density": float((codes > 0).float().mean()),
        "active_features": int((active_fraction > 0).sum()),
        "dead_features": dead,
        "median_active_fraction": float(active_fraction.median()),
        "max_active_fraction": float(active_fraction.max()),
        "mean_token_mse": recon_mse,
        "p95_token_mse": float(torch.quantile(per_token_mse, 0.95)),
        "training_device": str(target)
    }
    return sae, metrics


def feature_summary(sae, activations, token_labels, contexts=None, top_n=24):
    with torch.no_grad():
        codes = []
        x = activations.float()
        for start in range(0, len(x), 512):
            _, sparse, _ = sae(x[start:start + 512].to(next(sae.parameters()).device))
            codes.append(sparse.detach().cpu())
        acts = torch.cat(codes, dim=0)
        mean = acts.mean(0)
        active = (acts > 0).float().mean(0)
        values, ids = torch.topk(mean, min(int(top_n), mean.numel()))
        rows = []
        for value, fid in zip(values.tolist(), ids.tolist()):
            scores = acts[:, fid].numpy()
            top = np.argsort(scores)[-min(8, len(scores)):][::-1]
            examples = []
            for i in top:
                item = {"token": str(token_labels[i]), "activation": float(scores[i])}
                if contexts and i < len(contexts):
                    item.update(contexts[i])
                examples.append(item)
            rows.append({"feature": int(fid), "mean_activation": float(value),
                         "active_fraction": float(active[fid]), "top_tokens": examples})
    return rows, acts


def probe_features(tok, model, device, text, layer_index, sae, top_per_token=5):
    encoded = tok(text, return_tensors="pt", truncation=True, max_length=192,
                  add_special_tokens=False).to(device)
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
                             "feature": int(feature_id), "activation": float(value),
                             "source_text": str(text)})
    return rows


def format_prompt(tok, prompt):
    try:
        return tok.apply_chat_template([{"role": "user", "content": prompt}],
                                       tokenize=False, add_generation_prompt=True)
    except Exception:
        return prompt


def inspect_feature_on_prompt(tok, model, device, prompt, layer_index, sae, feature_id, max_length=256):
    formatted = format_prompt(tok, prompt)
    inputs = tok(formatted, return_tensors="pt", truncation=True, max_length=max_length).to(device)
    sae = sae.to(device)
    sae.eval()
    with torch.no_grad():
        out = model(**inputs, output_hidden_states=True, use_cache=False, return_dict=True)
        vectors = out.hidden_states[layer_index + 1][0].float()
        _, sparse, _ = sae(vectors)
    tokens = tok.convert_ids_to_tokens(inputs["input_ids"][0].detach().cpu().tolist())
    special_ids = set(getattr(tok, "all_special_ids", []) or [])
    fid = int(feature_id)
    rows = []
    for pos, (token_id, token) in enumerate(zip(inputs["input_ids"][0].detach().cpu().tolist(), tokens)):
        value = float(sparse[pos, fid].detach().cpu())
        top_values, top_ids = torch.topk(sparse[pos], min(5, sparse.shape[-1]))
        rows.append({"position": pos, "token": str(token), "activation": value,
                     "active": bool(value > 0), "is_special_token": token_id in special_ids,
                     "top_features": [{"feature": int(i), "activation": float(v)}
                                      for v, i in zip(top_values.detach().cpu().tolist(),
                                                      top_ids.detach().cpu().tolist())]})
    return rows


def steer_with_sae_feature(tok, model, device, prompt, layer_index, sae, feature_id,
                           strength=1.0, max_new_tokens=100, scope="active_prompt_tokens"):
    """Temporarily edit one SAE code at prompt positions; generated tokens are not directly edited."""
    formatted = format_prompt(tok, prompt)
    inputs = tok(formatted, return_tensors="pt", truncation=True, max_length=256).to(device)
    prompt_len = int(inputs["input_ids"].shape[1])
    sae = sae.to(device)
    sae.eval()
    blocks = find_layers(model)
    if layer_index < 0 or layer_index >= len(blocks):
        raise ValueError("Layer index is outside the transformer.")
    feature_id = int(feature_id)
    if feature_id < 0 or feature_id >= sae.decoder.weight.shape[1]:
        raise ValueError("Feature index is outside the SAE dictionary.")
    if scope not in ("active_prompt_tokens", "all_prompt_tokens"):
        raise ValueError("Unknown steering scope.")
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
            prompt_before = before[:, :prompt_len]
            input_ids = inputs["input_ids"][0].detach().cpu().tolist()
            special_ids = set(getattr(tok, "all_special_ids", []) or [])
            ordinary_mask = torch.tensor([[token_id not in special_ids for token_id in input_ids]],
                                          device=prompt_before.device, dtype=torch.bool)
            active_mask = (prompt_before > 0) & ordinary_mask
            mask = active_mask if scope == "active_prompt_tokens" else ordinary_mask
            positive_values = prompt_before[active_mask]
            reference = positive_values.mean() if positive_values.numel() else prompt_before.new_tensor(0.0)
            prompt_after = torch.clamp(prompt_before + float(strength) * reference, min=0.0)
            prompt_after = torch.where(mask, prompt_after, prompt_before)
            after = before.clone()
            after[:, :prompt_len] = prompt_after
            changed_sparse = sparse.clone()
            changed_sparse[..., feature_id] = after
            delta = sae.decoder(changed_sparse) - baseline_reconstruction
            changed = (x + delta).to(original_dtype)
            applied = mask & (reference > 0)
            applied_delta = delta[:, :prompt_len]
            applied_norms = torch.linalg.vector_norm(applied_delta, dim=-1)[applied]
            mean_applied_norm = float(applied_norms.mean().cpu()) if applied_norms.numel() else 0.0
            max_applied_norm = float(applied_norms.max().cpu()) if applied_norms.numel() else 0.0
            diagnostics.update({
                "feature": feature_id, "scope": scope, "strength": float(strength),
                "prompt_token_count": prompt_len,
                "active_prompt_token_count": int(active_mask.sum().cpu()),
                "intervened_prompt_token_count": int(applied.sum().cpu()),
                "special_tokens_excluded": int((~ordinary_mask).sum().cpu()),
                "mean_feature_activation_before": float(prompt_before.mean().cpu()),
                "mean_feature_activation_after": float(prompt_after.mean().cpu()),
                "reference_activation": float(reference.cpu()),
                "mean_residual_delta_norm": mean_applied_norm,
                "max_residual_delta_norm": max_applied_norm
            })
        return (changed,) + output[1:] if isinstance(output, tuple) else changed

    handle = blocks[layer_index].register_forward_hook(hook)
    try:
        with torch.no_grad():
            generated = model.generate(**inputs, max_new_tokens=int(max_new_tokens),
                                       do_sample=False, use_cache=False)
        answer = tok.decode(generated[0, prompt_len:], skip_special_tokens=True).strip()
    finally:
        handle.remove()
    return answer, diagnostics


def find_layers(model):
    for obj in [getattr(getattr(model, "model", None), "layers", None),
                getattr(getattr(getattr(model, "language_model", None), "model", None), "layers", None),
                getattr(getattr(model, "language_model", None), "layers", None)]:
        if obj is not None:
            return obj
    raise RuntimeError("Could not locate transformer blocks.")

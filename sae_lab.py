"""Research-oriented Top-K SAE utilities for Gemma Neural Lab.

This remains an experimental single-layer SAE, not a production-scale SAE.
It mean-centres residual activations, reports a mean-baseline-normalised
reconstruction score, monitors dead features, and supports activation,
ablation, and feature-specificity probes.
"""
from __future__ import annotations
import numpy as np
import torch
from torch import nn


class TopKSAE(nn.Module):
    def __init__(self, d_in: int, d_sae: int, k: int, activation_mean=None):
        super().__init__()
        self.encoder = nn.Linear(d_in, d_sae)
        self.decoder = nn.Linear(d_sae, d_in, bias=False)
        self.decoder.bias = nn.Parameter(torch.zeros(d_in))
        self.register_buffer("activation_mean", torch.zeros(d_in) if activation_mean is None else activation_mean.detach().float().clone())
        self.k = int(k)
        nn.init.kaiming_uniform_(self.encoder.weight, a=np.sqrt(5))
        nn.init.kaiming_uniform_(self.decoder.weight, a=np.sqrt(5))
        self.normalize_decoder_()

    def normalize_decoder_(self):
        with torch.no_grad():
            self.decoder.weight.div_(self.decoder.weight.norm(dim=0, keepdim=True).clamp_min(1e-8))

    def encode(self, x):
        pre = self.encoder(x - self.activation_mean)
        positive = torch.relu(pre)
        values, indices = torch.topk(positive, k=min(self.k, positive.shape[-1]), dim=-1)
        return torch.zeros_like(positive).scatter_(-1, indices, values), pre

    def decode(self, codes):
        return self.decoder(codes) + self.activation_mean

    def forward(self, x):
        codes, pre = self.encode(x)
        return self.decode(codes), codes, pre


def collect_activations(tok, model, device, texts, layer, max_length=256, return_metadata=False):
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
        raise ValueError("No ordinary text tokens were collected.")
    activations = torch.cat(rows, dim=0)
    return (activations, labels, metadata) if return_metadata else (activations, labels)


def _revive_dead_features(sae, optimizer, residual_batch, dead_ids):
    if not dead_ids or residual_batch.numel() == 0:
        return 0
    device = sae.encoder.weight.device
    residual = residual_batch.to(device)
    norms = residual.norm(dim=-1)
    chosen = residual[torch.argsort(norms, descending=True)[:len(dead_ids)]]
    with torch.no_grad():
        for j, fid in enumerate(dead_ids):
            direction = chosen[j % len(chosen)]
            sae.encoder.weight[fid].copy_(direction / direction.norm().clamp_min(1e-8))
            sae.encoder.bias[fid].copy_(torch.tensor(0.1, device=device))
            sae.decoder.weight[:, fid].copy_(direction / direction.norm().clamp_min(1e-8))
            for parameter in (sae.encoder.weight, sae.encoder.bias, sae.decoder.weight):
                state = optimizer.state.get(parameter, {})
                for value in state.values():
                    if torch.is_tensor(value) and value.shape == parameter.shape:
                        if parameter is sae.encoder.weight:
                            value[fid].zero_()
                        elif parameter is sae.encoder.bias:
                            value[fid].zero_()
                        else:
                            value[:, fid].zero_()
    sae.normalize_decoder_()
    return len(dead_ids)


def train_topk_sae(activations, expansion=4, k=32, steps=1500, learning_rate=3e-4,
                   seed=17, device=None, revive_every=100, dead_patience=3):
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    target = torch.device(device) if device else activations.device
    x_cpu = activations.detach().float().cpu()
    if x_cpu.ndim != 2 or x_cpu.shape[0] < 2:
        raise ValueError("Training requires at least two token activation vectors.")
    d_in = x_cpu.shape[-1]
    mean = x_cpu.mean(0)
    sae = TopKSAE(d_in, d_in * int(expansion), int(k), mean).to(target)
    opt = torch.optim.Adam(sae.parameters(), lr=float(learning_rate))
    history, dead_streak = [], torch.zeros(d_in * int(expansion), dtype=torch.long)
    batch_size = min(512, x_cpu.shape[0])
    for step in range(int(steps)):
        idx = torch.randint(0, x_cpu.shape[0], (batch_size,))
        batch = x_cpu[idx].to(target)
        recon, codes, _ = sae(batch)
        mse = (recon - batch).pow(2).mean()
        # A small sparsity penalty complements the hard Top-K constraint.
        loss = mse + 1e-5 * codes.abs().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(sae.parameters(), 1.0)
        opt.step()
        sae.normalize_decoder_()
        if revive_every and (step + 1) % int(revive_every) == 0:
            with torch.no_grad():
                probe = x_cpu[torch.randint(0, len(x_cpu), (min(1024, len(x_cpu)),))].to(target)
                rec, probe_codes, _ = sae(probe)
                active_now = (probe_codes > 0).any(0).detach().cpu()
                dead_streak = torch.where(active_now, torch.zeros_like(dead_streak), dead_streak + 1)
                dead_ids = torch.where(dead_streak >= int(dead_patience))[0].tolist()
                if dead_ids:
                    residual = probe - rec
                    revived = _revive_dead_features(sae, opt, residual, dead_ids)
                    dead_streak[dead_ids] = 0
                else:
                    revived = 0
        else:
            revived = 0
        if (step + 1) % max(1, int(steps) // 25) == 0 or step == 0:
            history.append({"step": step + 1, "loss": float(loss.detach().cpu()),
                            "mse": float(mse.detach().cpu()),
                            "l0": float((codes > 0).float().sum(-1).mean().detach().cpu()),
                            "revived_features": int(revived)})
    with torch.no_grad():
        code_chunks, error_chunks = [], []
        for start in range(0, len(x_cpu), 512):
            batch = x_cpu[start:start + 512].to(target)
            rec, code, _ = sae(batch)
            code_chunks.append(code.cpu())
            error_chunks.append((rec - batch).pow(2).mean(-1).cpu())
        codes = torch.cat(code_chunks)
        per_token_mse = torch.cat(error_chunks)
        mse = float(per_token_mse.mean())
        centred_var = float((x_cpu - mean).pow(2).mean())
        zero_baseline_mse = centred_var
        r2 = 1.0 - mse / max(zero_baseline_mse, 1e-12)
        active_fraction = (codes > 0).float().mean(0)
        metrics = {
            "mse": mse, "variance": centred_var, "zero_baseline_mse": zero_baseline_mse,
            "explained_variance": r2, "mean_baseline_r2": r2,
            "n_samples": int(x_cpu.shape[0]), "d_in": int(d_in),
            "d_sae": int(d_in * int(expansion)), "k": int(k), "history": history,
            "feature_density": float((codes > 0).float().mean()),
            "active_features": int((active_fraction > 0).sum()),
            "dead_features": int((active_fraction == 0).sum()),
            "median_active_fraction": float(active_fraction.median()),
            "max_active_fraction": float(active_fraction.max()),
            "mean_token_mse": mse, "p95_token_mse": float(torch.quantile(per_token_mse, .95)),
            "training_device": str(target),
            "normalization": "mean-centred; decoder output adds activation mean",
            "revival_interval": int(revive_every), "dead_patience": int(dead_patience)
        }
        sae.eval()
    return sae, metrics


def feature_summary(sae, activations, token_labels, contexts=None, top_n=32):
    with torch.no_grad():
        chunks = []
        for start in range(0, len(activations), 512):
            codes, _ = sae.encode(activations[start:start + 512].float().to(next(sae.parameters()).device))
            chunks.append(codes.cpu())
        acts = torch.cat(chunks)
        mean, active = acts.mean(0), (acts > 0).float().mean(0)
        ids = torch.argsort(mean, descending=True)[:min(int(top_n), mean.numel())]
        rows = []
        for fid in ids.tolist():
            scores = acts[:, fid].numpy()
            top = np.argsort(scores)[-min(10, len(scores)):][::-1]
            examples = []
            for i in top:
                item = {"token": str(token_labels[i]), "activation": float(scores[i])}
                if contexts and i < len(contexts):
                    item.update(contexts[i])
                examples.append(item)
            rows.append({"feature": int(fid), "mean_activation": float(mean[fid]),
                         "active_fraction": float(active[fid]), "top_tokens": examples})
    return rows, acts


def probe_features(tok, model, device, text, layer_index, sae, top_per_token=8):
    encoded = tok(text, return_tensors="pt", truncation=True, max_length=256,
                  add_special_tokens=False).to(device)
    with torch.no_grad():
        out = model(**encoded, output_hidden_states=True, use_cache=False, return_dict=True)
        codes, _ = sae.to(device).encode(out.hidden_states[layer_index + 1][0].float())
    tokens = tok.convert_ids_to_tokens(encoded["input_ids"][0].detach().cpu().tolist())
    return [{"position": p, "token": str(t), "feature": int(fid), "activation": float(val),
             "source_text": str(text)}
            for p, t, row in zip(range(len(tokens)), tokens, codes)
            for val, fid in zip(*[x.detach().cpu().tolist() for x in torch.topk(row, min(top_per_token, row.numel()))])
            if val > 0]


def format_prompt(tok, prompt):
    try:
        return tok.apply_chat_template([{"role": "user", "content": prompt}],
                                       tokenize=False, add_generation_prompt=True)
    except Exception:
        return prompt


def inspect_feature_on_prompt(tok, model, device, prompt, layer_index, sae, feature_id, max_length=256):
    formatted = format_prompt(tok, prompt)
    inputs = tok(formatted, return_tensors="pt", truncation=True, max_length=max_length).to(device)
    with torch.no_grad():
        out = model(**inputs, output_hidden_states=True, use_cache=False, return_dict=True)
        codes, _ = sae.to(device).encode(out.hidden_states[layer_index + 1][0].float())
    tokens = tok.convert_ids_to_tokens(inputs["input_ids"][0].detach().cpu().tolist())
    special = set(getattr(tok, "all_special_ids", []) or [])
    rows = []
    for pos, (tid, token) in enumerate(zip(inputs["input_ids"][0].detach().cpu().tolist(), tokens)):
        vals, ids = torch.topk(codes[pos], min(8, codes.shape[-1]))
        rows.append({"position": pos, "token": str(token), "activation": float(codes[pos, int(feature_id)].cpu()),
                     "active": bool(codes[pos, int(feature_id)] > 0), "is_special_token": tid in special,
                     "top_features": [{"feature": int(i), "activation": float(v)}
                                      for v, i in zip(vals.cpu().tolist(), ids.cpu().tolist())]})
    return rows


def evaluate_feature_sets(tok, model, device, sae, layer, feature_id, prompt_sets, top_n=12):
    """Compare mean feature activation and prevalence across labelled prompt groups."""
    results = []
    for label, prompts in prompt_sets.items():
        per_prompt = []
        for prompt in prompts:
            rows = inspect_feature_on_prompt(tok, model, device, prompt, layer, sae, feature_id)
            ordinary = [r for r in rows if not r["is_special_token"]]
            values = [r["activation"] for r in ordinary]
            per_prompt.append({"prompt": prompt, "mean_activation": float(np.mean(values)) if values else 0.0,
                               "active_fraction": float(np.mean([v > 0 for v in values])) if values else 0.0})
        results.append({"group": label, "prompts": per_prompt,
                        "mean_activation": float(np.mean([p["mean_activation"] for p in per_prompt])) if per_prompt else 0.0,
                        "active_fraction": float(np.mean([p["active_fraction"] for p in per_prompt])) if per_prompt else 0.0})
    return results


def steer_with_sae_feature(tok, model, device, prompt, layer_index, sae, feature_id,
                           strength=1.0, max_new_tokens=100, scope="active_prompt_tokens", mode="activate",
                           reference_activation=None):
    """Steer a learned SAE feature in prompt tokens or continuously across generated tokens."""
    if mode not in ("activate", "ablate"):
        raise ValueError("mode must be activate or ablate")
    formatted = format_prompt(tok, prompt)
    inputs = tok(formatted, return_tensors="pt", truncation=True, max_length=256).to(device)
    prompt_len = int(inputs["input_ids"].shape[1])
    sae = sae.to(device); sae.eval()
    blocks = find_layers(model)
    if layer_index < 0 or layer_index >= len(blocks):
        raise ValueError("Layer index is outside the transformer.")
    feature_id = int(feature_id)
    if feature_id < 0 or feature_id >= sae.decoder.weight.shape[1]:
        raise ValueError("Feature index is outside the SAE dictionary.")
    if scope not in ("active_prompt_tokens", "all_prompt_tokens", "all_tokens"):
        raise ValueError("Unknown steering scope.")
    diagnostics = {}

    def hook(_module, _inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        dtype = hidden.dtype
        x = hidden.float()
        with torch.no_grad():
            codes, _ = sae.encode(x)
            recon = sae.decode(codes)
            before = codes[..., feature_id]
            prompt_before = before[:, :prompt_len]
            ids = inputs["input_ids"][0].detach().cpu().tolist()
            special = set(getattr(tok, "all_special_ids", []) or [])
            ordinary = torch.tensor([[i not in special for i in ids]], device=x.device, dtype=torch.bool)
            active_prompt = (prompt_before > 0) & ordinary
            natural = prompt_before[active_prompt]
            if reference_activation is not None:
                reference = before.new_tensor(float(reference_activation))
            else:
                reference = natural.mean() if natural.numel() else before[before > 0].mean() if (before > 0).any() else before.new_tensor(0.)
            if scope == "active_prompt_tokens":
                mask = torch.zeros_like(before, dtype=torch.bool)
                mask[:, :prompt_len] = active_prompt
            elif scope == "all_prompt_tokens":
                mask = torch.zeros_like(before, dtype=torch.bool)
                mask[:, :prompt_len] = ordinary
            else:
                # This is the key distinction for persistent topic steering:
                # every generated token is also modified on each forward pass.
                mask = torch.ones_like(before, dtype=torch.bool)
            if mode == "activate":
                after = torch.where(mask, torch.clamp(before + float(strength) * reference, min=0), before)
            else:
                after = torch.where(mask & (before > 0), torch.zeros_like(before), before)
            changed_codes = codes.clone()
            changed_codes[..., feature_id] = after
            delta = sae.decode(changed_codes) - recon
            applied = mask if mode == "activate" else (mask & (before > 0))
            norms = torch.linalg.vector_norm(delta, dim=-1)[applied]
            diagnostics.update({
                "feature": feature_id, "mode": mode, "scope": scope, "strength": float(strength),
                "prompt_token_count": prompt_len,
                "active_prompt_token_count": int(active_prompt.sum().cpu()),
                "intervened_token_count": int(applied.sum().cpu()),
                "generated_positions_seen": max(0, int(hidden.shape[1]) - prompt_len),
                "reference_activation": float(reference.cpu()),
                "mean_feature_activation_before": float(prompt_before.mean().cpu()),
                "mean_feature_activation_after": float(after[:, :prompt_len].mean().cpu()),
                "mean_residual_delta_norm": float(norms.mean().cpu()) if norms.numel() else 0.,
                "max_residual_delta_norm": float(norms.max().cpu()) if norms.numel() else 0.
            })
            changed = x + delta
            changed = changed.to(dtype)
            return (changed,) + output[1:] if isinstance(output, tuple) else changed

    handle = blocks[layer_index].register_forward_hook(hook)
    try:
        with torch.no_grad():
            generated = model.generate(**inputs, max_new_tokens=int(max_new_tokens), do_sample=False, use_cache=False)
        answer = tok.decode(generated[0, prompt_len:], skip_special_tokens=True).strip()
    finally:
        handle.remove()
    return answer, diagnostics


def find_layers(model):
    candidates = [
        getattr(getattr(model, "model", None), "layers", None),
        getattr(getattr(getattr(model, "language_model", None), "model", None), "layers", None),
        getattr(getattr(model, "language_model", None), "layers", None),
    ]
    for layers in candidates:
        if layers is not None:
            return layers
    raise RuntimeError("Could not locate transformer blocks.")


def rank_subject_features(tok, model, device, sae, layer, subject_prompts, control_prompts, max_length=192):
    """Rank SAE features by held-out subject-vs-control prompt selectivity."""
    import torch

    def group_stats(prompts):
        per_prompt = []
        special = set(getattr(tok, "all_special_ids", []) or [])
        for prompt in prompts:
            encoded = tok(prompt, return_tensors="pt", truncation=True, max_length=max_length,
                          add_special_tokens=False).to(device)
            with torch.no_grad():
                out = model(**encoded, output_hidden_states=True, use_cache=False, return_dict=True)
                codes, _ = sae.to(device).encode(out.hidden_states[layer + 1][0].float())
            ids = encoded["input_ids"][0].detach().cpu().tolist()
            ordinary = torch.tensor([int(t) not in special for t in ids], device=codes.device)
            selected = codes[ordinary]
            if selected.numel() == 0:
                continue
            per_prompt.append({
                "mean": selected.mean(0).detach().cpu(),
                "prevalence": (selected > 0).float().mean(0).detach().cpu()
            })
        if not per_prompt:
            raise ValueError("No ordinary tokens were available in one of the prompt groups.")
        return (torch.stack([x["mean"] for x in per_prompt]).mean(0),
                torch.stack([x["prevalence"] for x in per_prompt]).mean(0),
                torch.stack([x["mean"] for x in per_prompt]))

    subject_mean, subject_prev, subject_each = group_stats(subject_prompts)
    control_mean, control_prev, control_each = group_stats(control_prompts)
    pooled_std = torch.sqrt((subject_each.var(0, unbiased=False) + control_each.var(0, unbiased=False)) / 2).clamp_min(1e-6)
    gap = subject_mean - control_mean
    d = gap / pooled_std
    order = torch.argsort(d, descending=True)
    rows = []
    for fid in order[:min(100, len(order))].tolist():
        rows.append({
            "feature": int(fid),
            "subject_mean_activation": float(subject_mean[fid]),
            "control_mean_activation": float(control_mean[fid]),
            "activation_gap": float(gap[fid]),
            "standardised_gap": float(d[fid]),
            "subject_active_fraction": float(subject_prev[fid]),
            "control_active_fraction": float(control_prev[fid]),
            "prevalence_gap": float(subject_prev[fid] - control_prev[fid])
        })
    return rows

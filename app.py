import os, json, time, re, requests
from datetime import datetime, timezone
import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.decomposition import PCA

OLLAMA_URL = os.getenv('OLLAMA_URL', 'http://localhost:11434')
DEFAULT_HF_MODEL = os.getenv('HF_MODEL', 'google/gemma-3-1b-it')

st.set_page_config(page_title='Gemma Neural Lab NVIDIA', page_icon='🧠', layout='wide')
st.title('🧠 Gemma Neural Lab — NVIDIA Edition')
st.caption('NVIDIA CUDA accelerated transformer inspection, real activation interventions, attention maps and Ollama vector-space exploration.')

@st.cache_data(ttl=15)
def ollama_tags():
    r = requests.get(f'{OLLAMA_URL}/api/tags', timeout=4); r.raise_for_status()
    return [m['name'] for m in r.json().get('models', [])]

def ollama_chat(model, messages, temperature=0.4):
    r = requests.post(f'{OLLAMA_URL}/api/chat', json={'model':model,'messages':messages,'stream':False,'options':{'temperature':temperature}}, timeout=180)
    r.raise_for_status(); return r.json()['message']['content']

@st.cache_resource(show_spinner=False)
def load_interpreter(model_id, token_marker):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    token = os.getenv('HF_TOKEN') or None
    tok = AutoTokenizer.from_pretrained(model_id, token=token)
    requested_device = os.getenv('TORCH_DEVICE', 'auto').lower()
    if requested_device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
    else:
        device = requested_device
    if device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('TORCH_DEVICE requests CUDA, but torch.cuda.is_available() is False. Install a CUDA-enabled PyTorch build and check your NVIDIA driver.')
    if device == 'cuda':
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    elif device == 'mps':
        dtype = torch.float16
    else:
        dtype = torch.float32
    kwargs = {'torch_dtype': dtype, 'low_cpu_mem_usage': True, 'token': token}
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, attn_implementation='eager', **kwargs)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    model.to(device)
    model.eval()
    if device == 'cuda':
        st.sidebar.success(f'Neural inspection device: NVIDIA CUDA ({torch.cuda.get_device_name(0)})')
    return tok, model, device

def inspect_text(text, model_id, max_tokens=64):
    import torch
    tok, model, device = load_interpreter(model_id, bool(os.getenv('HF_TOKEN')))
    batch = tok(text, return_tensors='pt', truncation=True, max_length=max_tokens).to(device)
    with torch.no_grad():
        out = model(**batch, output_hidden_states=True, output_attentions=True, use_cache=False, return_dict=True)
    ids = batch['input_ids'][0].detach().cpu().tolist()
    tokens = tok.convert_ids_to_tokens(ids)
    hs = np.stack([x[0].float().detach().cpu().numpy() for x in out.hidden_states], axis=0)
    attn = None
    if getattr(out, 'attentions', None):
        attn = out.attentions[-1][0].float().mean(dim=0).detach().cpu().numpy()
    return tokens, hs, attn


SAE_RUN_DIR = os.getenv('SAE_RUN_DIR', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'sae_runs'))

def persist_sae_run(data=None, sae=None, snapshot_name='latest'):
    """Persist SAE weights, activation tensors and experiment outputs locally."""
    import torch
    data = data or st.session_state.get('sae_data')
    sae = sae or st.session_state.get('sae_model')
    if not data or sae is None:
        return
    os.makedirs(SAE_RUN_DIR, exist_ok=True)
    safe_name = re.sub(r'[^a-zA-Z0-9_-]+', '_', str(snapshot_name)).strip('_') or 'latest'
    tensor_path = os.path.join(SAE_RUN_DIR, safe_name + '.pt')
    meta_path = os.path.join(SAE_RUN_DIR, safe_name + '.json')
    tensor_payload = {
        'sae_state_dict': {k: v.detach().cpu() for k, v in sae.state_dict().items()},
        'activations': data['activations'].detach().cpu(),
        'encoded': data['encoded'].detach().cpu() if hasattr(data.get('encoded'), 'detach') else torch.tensor([])
    }
    torch.save(tensor_payload, tensor_path)
    metadata = {
        'saved_at_utc': datetime.now(timezone.utc).isoformat(),
        'data': {k: v for k, v in data.items() if k not in ('activations', 'encoded')},
        'probe_rows': st.session_state.get('sae_probe_rows', []),
        'prompt_inspection': st.session_state.get('sae_prompt_inspection'),
        'result': st.session_state.get('sae_result'),
        'sweep_result': st.session_state.get('sae_sweep_result'),
        'causal_validation': st.session_state.get('sae_causal_validation'),
        'ablation_result': st.session_state.get('sae_ablation_result'),
        'selectivity_result': st.session_state.get('sae_selectivity_result')
    }
    with open(meta_path, 'w', encoding='utf-8') as handle:
        json.dump(metadata, handle, indent=2, default=lambda value: value.item() if hasattr(value, 'item') else str(value))

def restore_latest_sae_run():
    """Restore the latest local SAE checkpoint without rerunning model activation collection."""
    import torch
    tensor_path = os.path.join(SAE_RUN_DIR, 'latest.pt')
    meta_path = os.path.join(SAE_RUN_DIR, 'latest.json')
    if not (os.path.isfile(tensor_path) and os.path.isfile(meta_path)):
        return False
    try:
        with open(meta_path, 'r', encoding='utf-8') as handle:
            metadata = json.load(handle)
        try:
            payload = torch.load(tensor_path, map_location='cpu', weights_only=True)
        except TypeError:
            payload = torch.load(tensor_path, map_location='cpu')
        import sae_lab
        saved = metadata['data']
        state = payload['sae_state_dict']
        d_in = int(saved['metrics']['d_in'])
        d_sae = int(saved['metrics']['d_sae'])
        k = int(saved.get('k', saved['metrics'].get('k', 32)))
        sae = sae_lab.TopKSAE(d_in, d_sae, k)
        sae.load_state_dict(state, strict=False)  # also accepts checkpoints created before activation_mean was added
        device = 'cuda' if str(saved.get('device', '')).startswith('cuda') and torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
        sae.to(device).eval()
        saved['activations'] = payload['activations']
        saved['encoded'] = payload.get('encoded', torch.tensor([]))
        st.session_state['sae_model'] = sae
        st.session_state['sae_data'] = saved
        st.session_state['sae_probe_rows'] = metadata.get('probe_rows', [])
        st.session_state['sae_prompt_inspection'] = metadata.get('prompt_inspection')
        st.session_state['sae_result'] = metadata.get('result')
        st.session_state['sae_sweep_result'] = metadata.get('sweep_result')
        st.session_state['sae_causal_validation'] = metadata.get('causal_validation')
        st.session_state['sae_ablation_result'] = metadata.get('ablation_result')
        st.session_state['sae_selectivity_result'] = metadata.get('selectivity_result')
        return True
    except Exception as exc:
        st.warning(f'Could not restore saved SAE run: {type(exc).__name__}: {exc}')
        return False

def safe_tokens(tokens):
    return [str(t).replace('▁','␠').replace('Ġ','␠') for t in tokens]

def transformer_layers(model):
    candidates = [
        getattr(getattr(model, 'model', None), 'layers', None),
        getattr(getattr(getattr(model, 'language_model', None), 'model', None), 'layers', None),
        getattr(getattr(model, 'language_model', None), 'layers', None),
    ]
    for layers in candidates:
        if layers is not None:
            return layers
    raise RuntimeError('Could not locate transformer layers in this model.')

def make_steering_vector(positive_text, negative_text, model_id, layer_index):
    import torch
    tok, model, device = load_interpreter(model_id, bool(os.getenv('HF_TOKEN')))
    layers = transformer_layers(model)
    if layer_index < 0 or layer_index >= len(layers):
        raise ValueError(f'Choose a layer from 0 to {len(layers)-1}.')
    def mean_activation(text):
        batch = tok(text, return_tensors='pt', truncation=True, max_length=160).to(device)
        with torch.no_grad():
            out = model(**batch, output_hidden_states=True, use_cache=False, return_dict=True)
        return out.hidden_states[layer_index + 1][0].float().mean(dim=0).detach()
    direction = mean_activation(positive_text) - mean_activation(negative_text)
    direction = direction / torch.linalg.vector_norm(direction).clamp_min(1e-8)
    return tok, model, device, direction, len(layers)


def capture_prompt_space(prompt, model_id, layer_index):
    import torch
    tok, model, device = load_interpreter(model_id, bool(os.getenv('HF_TOKEN')))
    layers = transformer_layers(model)
    if layer_index < 0 or layer_index >= len(layers):
        raise ValueError(f'Choose a layer from 0 to {len(layers)-1}.')
    formatted = format_model_prompt(tok, prompt)
    batch = tok(formatted, return_tensors='pt', truncation=True, max_length=256).to(device)
    with torch.no_grad():
        out = model(**batch, output_hidden_states=True, use_cache=False, return_dict=True)
    vectors = out.hidden_states[layer_index + 1][0].float().detach().cpu().numpy()
    token_ids = batch['input_ids'][0].detach().cpu().tolist()
    tokens = tok.convert_ids_to_tokens(token_ids)
    return tok, model, device, tokens, vectors

def get_contextual_token_activation(tok, model, device, text, term, occurrence, layer_index):
    import torch
    formatted = format_model_prompt(tok, text)
    encoded = tok(formatted, return_tensors='pt', truncation=True, max_length=256, return_offsets_mapping=True)
    offsets = encoded.pop('offset_mapping')[0].tolist()
    batch = {k:v.to(device) for k,v in encoded.items()}
    matches = list(re.finditer(r'\b'+re.escape(term)+r'\b', formatted, flags=re.IGNORECASE))
    if occurrence >= len(matches):
        raise ValueError(f'Could not find occurrence {occurrence+1} of “{term}” in the formatted text.')
    start,end = matches[occurrence].span()
    token_positions = [i for i,(a,b) in enumerate(offsets) if b>a and a<end and b>start]
    if not token_positions:
        raise ValueError(f'Could not map “{term}” to tokenizer positions.')
    with torch.no_grad():
        out = model(**batch, output_hidden_states=True, use_cache=False, return_dict=True)
    layer_vectors = out.hidden_states[layer_index+1][0].float()
    return torch.stack([layer_vectors[i] for i in token_positions]).mean(dim=0).detach(), token_positions[0], len(matches)

def run_financial_bank_override(prompt, reference_text, model_id, layer_index, strength, max_new_tokens=120):
    import torch
    tok, model, device = load_interpreter(model_id, bool(os.getenv('HF_TOKEN')))
    current_vector, token_position, count = get_contextual_token_activation(tok, model, device, prompt, 'bank', 0, layer_index)
    financial_vector, _, _ = get_contextual_token_activation(tok, model, device, reference_text, 'bank', 0, layer_index)
    direction = financial_vector - current_vector
    baseline = generate_model_text(tok, model, device, prompt, max_new_tokens=max_new_tokens)
    changed = generate_with_token_edits(tok, model, device, prompt, layer_index, {token_position: direction * float(strength)}, max_new_tokens=max_new_tokens)
    return baseline, changed, token_position, float(torch.linalg.vector_norm(direction).item()), count


def get_global_token_variants(tok, word):
    # Gemma/SentencePiece may use different IDs for a word at a boundary,
    # after whitespace, or next to punctuation. Collect exact single-token variants.
    variants={}
    for surface in [word, ' '+word, '\\n'+word, '('+word, '"'+word, "'"+word]:
        ids=tok.encode(surface, add_special_tokens=False)
        if len(ids)==1:
            variants[int(ids[0])]=tok.convert_ids_to_tokens(int(ids[0]))
    return variants

def get_global_token_id(tok, word):
    variants=get_global_token_variants(tok,word)
    if not variants:
        ids=tok.encode(word,add_special_tokens=False)
        return None,ids
    # Prefer the whitespace-prefixed form, which is common inside sentences.
    preferred=tok.encode(' '+word,add_special_tokens=False)
    if len(preferred)==1:
        return int(preferred[0]),preferred
    token_id=next(iter(variants))
    return token_id,[token_id]

def nearest_vocab_tokens(tok, model, word, top_k=100):
    import torch
    token_id, ids = get_global_token_id(tok, word)
    if token_id is None:
        return None, ids, []
    weight = model.get_input_embeddings().weight.detach().float()
    query = torch.nn.functional.normalize(weight[token_id:token_id+1], dim=-1)
    # Chunk the vocabulary matrix to avoid allocating a second full-size copy
    # of the embedding table on memory-constrained machines.
    best_scores=torch.empty(0,dtype=torch.float32)
    best_indices=torch.empty(0,dtype=torch.long)
    chunk_size=8192
    for start in range(0,weight.shape[0],chunk_size):
        chunk=weight[start:start+chunk_size]
        scores=torch.nn.functional.normalize(chunk,dim=-1) @ query.T
        scores=scores.squeeze(-1)
        indices=torch.arange(start,start+len(scores),dtype=torch.long)
        best_scores=torch.cat([best_scores,scores.cpu()])
        best_indices=torch.cat([best_indices,indices])
        if best_scores.numel()>top_k+1:
            best_scores,order=torch.topk(best_scores,top_k+1)
            best_indices=best_indices[order]
    values,order=torch.topk(best_scores,min(top_k+1,best_scores.numel()))
    indices=best_indices[order]
    results=[]
    for score,idx in zip(values.tolist(),indices.tolist()):
        if idx!=token_id:
            results.append((int(idx),tok.convert_ids_to_tokens(int(idx)),float(score)))
        if len(results)>=top_k: break
    return token_id,ids,results

def capture_layerwise_word_representations(tok,model,device,prompt,word):
    import torch
    try:
        encoded=tok(prompt,return_tensors='pt',return_offsets_mapping=True,truncation=True,max_length=256)
        offsets=encoded.pop('offset_mapping')[0].tolist()
        char_start=prompt.lower().find(word.lower())
        if char_start<0: raise ValueError(f'Word “{word}” was not found in the prompt.')
        char_end=char_start+len(word)
        positions=[i for i,(a,b) in enumerate(offsets) if b>a and a<char_end and b>char_start]
    except (TypeError,NotImplementedError):
        encoded=tok(prompt,return_tensors='pt',truncation=True,max_length=256)
        ids=encoded['input_ids'][0].tolist()
        word_ids=tok.encode(' '+word,add_special_tokens=False)
        positions=[]
        for i in range(len(ids)-len(word_ids)+1):
            if ids[i:i+len(word_ids)]==word_ids:
                positions.extend(range(i,i+len(word_ids))); break
    encoded={k:v.to(device) for k,v in encoded.items()}
    with torch.no_grad():
        out=model(**encoded,output_hidden_states=True,use_cache=False,return_dict=True)
    if not positions:
        raise ValueError(f'Could not locate token positions for “{word}” in this prompt.')
    layer_vectors=[]
    for layer_index,state in enumerate(out.hidden_states):
        vector=state[0,positions,:].float().mean(dim=0).detach().cpu().numpy()
        layer_vectors.append(vector)
    return positions,np.asarray(layer_vectors)

def find_word_positions(tok, text, word):
    encoded=tok(text,return_tensors='pt',return_offsets_mapping=True,truncation=True,max_length=256)
    offsets=encoded.pop('offset_mapping')[0].tolist()
    start=text.lower().find(word.lower())
    if start<0:
        raise ValueError(f'Could not find “{word}” in: {text}')
    end=start+len(word)
    positions=[i for i,(a,b) in enumerate(offsets) if b>a and a<end and b>start]
    if not positions:
        raise ValueError(f'No tokenizer positions matched “{word}”.')
    return encoded,positions

def learn_contrastive_word_directions(tok,model,device,positive_examples,negative_examples,word):
    import torch
    def capture(text):
        formatted=format_model_prompt(tok,text)
        encoded,positions=find_word_positions(tok,formatted,word)
        batch={k:v.to(device) for k,v in encoded.items()}
        with torch.no_grad():
            out=model(**batch,output_hidden_states=True,use_cache=False,return_dict=True)
        return torch.stack([state[0,positions,:].float().mean(dim=0).cpu() for state in out.hidden_states[1:]])
    pos=torch.stack([capture(x) for x in positive_examples]).mean(dim=0)
    neg=torch.stack([capture(x) for x in negative_examples]).mean(dim=0)
    directions=pos-neg
    directions=directions/torch.linalg.vector_norm(directions,dim=-1,keepdim=True).clamp_min(1e-8)
    return directions.numpy(),len(transformer_layers(model))

def generate_with_layerwise_steering(tok,model,device,prompt,word,directions,layers,strength,scope='word',relative=True):
    import torch
    formatted=format_model_prompt(tok,prompt)
    encoded,positions=find_word_positions(tok,formatted,word)
    batch={k:v.to(device) for k,v in encoded.items()}
    handles=[]
    diagnostics={}
    def make_hook(layer_index,direction):
        def hook(_module,_inputs,output):
            hidden=output[0] if isinstance(output,tuple) else output
            changed=hidden.clone()
            valid=[p for p in positions if p<changed.shape[1]]
            if scope=='word':
                selected=valid
            else:
                selected=list(range(min(batch['input_ids'].shape[1],changed.shape[1])))
            if selected:
                before=hidden[0,selected,:].float()
                direction_tensor=torch.as_tensor(direction,device=hidden.device,dtype=torch.float32)
                if relative:
                    scale=torch.linalg.vector_norm(before,dim=-1).mean()
                    delta=direction_tensor*float(strength)*scale
                else:
                    delta=direction_tensor*float(strength)
                changed[:,selected,:]+=delta.to(dtype=hidden.dtype).view(1,1,-1)
                diagnostics[layer_index]={'activation_norm':float(torch.linalg.vector_norm(before,dim=-1).mean().cpu()),'delta_norm':float(torch.linalg.vector_norm(delta).cpu()),'relative_change':float((torch.linalg.vector_norm(delta)/(torch.linalg.vector_norm(before,dim=-1).mean()+1e-8)).cpu()),'positions':selected}
            return (changed,)+output[1:] if isinstance(output,tuple) else changed
        return hook
    try:
        blocks=transformer_layers(model)
        for layer_index in layers:
            handles.append(blocks[layer_index].register_forward_hook(make_hook(layer_index,directions[layer_index])))
        with torch.no_grad():
            generated=model.generate(**batch,max_new_tokens=120,do_sample=False,use_cache=False)
        answer=tok.decode(generated[0,batch['input_ids'].shape[1]:],skip_special_tokens=True).strip()
        return answer,diagnostics
    finally:
        for handle in handles: handle.remove()

def semantic_bias_score(text):
    financial={'money','finance','financial','banker','account','accounts','loan','loans','mortgage','investment','investments','credit','deposit','deposited','savings','capital','interest'}
    river={'river','water','shore','shoreline','fisherman','fishermen','muddy','grassy','stream','lake','boat','flood','flooded','riverbank'}
    words=set(re.findall(r"[a-z]+",text.lower()))
    f=len(words & financial); r=len(words & river)
    return {'financial_terms':f,'river_terms':r,'bias_score':(f-r)/(f+r) if f+r else 0.0}

def capture_context_trajectory(tok,model,device,text,word):
    import torch
    formatted=format_model_prompt(tok,text)
    encoded,positions=find_word_positions(tok,formatted,word)
    batch={k:v.to(device) for k,v in encoded.items()}
    with torch.no_grad():
        out=model(**batch,output_hidden_states=True,use_cache=False,return_dict=True)
    vectors=np.asarray([state[0,positions,:].float().mean(dim=0).cpu().numpy() for state in out.hidden_states])
    return vectors,positions,formatted

def generate_with_context_transfer(tok,model,device,target_text,donor_text,word,layer_index,strength,max_new_tokens=120):
    import torch
    target_formatted=format_model_prompt(tok,target_text)
    donor_formatted=format_model_prompt(tok,donor_text)
    target_encoded,target_positions=find_word_positions(tok,target_formatted,word)
    donor_encoded,donor_positions=find_word_positions(tok,donor_formatted,word)
    target_batch={k:v.to(device) for k,v in target_encoded.items()}
    donor_batch={k:v.to(device) for k,v in donor_encoded.items()}
    layer=transformer_layers(model)[layer_index]
    captured={}
    def capture_hook(_module,_inputs,output):
        hidden=output[0] if isinstance(output,tuple) else output
        captured['vector']=hidden[0,donor_positions,:].float().mean(dim=0).detach()
    handle=layer.register_forward_hook(capture_hook)
    try:
        with torch.no_grad():
            model(**donor_batch,use_cache=False,return_dict=True)
    finally:
        handle.remove()
    donor_vector=captured['vector']
    target_capture={}
    def target_hook(_module,_inputs,output):
        hidden=output[0] if isinstance(output,tuple) else output
        target_capture['vector']=hidden[0,target_positions,:].float().mean(dim=0).detach()
    handle=layer.register_forward_hook(target_hook)
    try:
        with torch.no_grad():
            model(**target_batch,use_cache=False,return_dict=True)
    finally:
        handle.remove()
    delta=(donor_vector-target_capture['vector'])*float(strength)
    def transfer_hook(_module,_inputs,output):
        hidden=output[0] if isinstance(output,tuple) else output
        changed=hidden.clone()
        changed[:,target_positions,:]+=delta.to(device=hidden.device,dtype=hidden.dtype).view(1,1,-1)
        return (changed,)+output[1:] if isinstance(output,tuple) else changed
    handle=layer.register_forward_hook(transfer_hook)
    try:
        with torch.no_grad():
            generated=model.generate(**target_batch,max_new_tokens=max_new_tokens,do_sample=False,use_cache=False)
        answer=tok.decode(generated[0,target_batch['input_ids'].shape[1]:],skip_special_tokens=True).strip()
    finally:
        handle.remove()
    return answer,float(torch.linalg.vector_norm(delta).cpu())

def generate_with_global_embedding_edits(tok, model, device, prompt, edits, max_new_tokens=120):
    import torch
    inputs = tok(format_model_prompt(tok, prompt), return_tensors='pt', truncation=True, max_length=256).to(device)
    prompt_ids=inputs['input_ids'][0].detach().cpu().tolist()
    match_counts={int(token_id):sum(1 for x in prompt_ids if x==int(token_id)) for token_id in edits}
    embedding = model.get_input_embeddings()
    def edit_embedding(_module, module_inputs, output):
        input_ids = module_inputs[0]
        changed = output.clone()
        for source_id, delta in edits.items():
            mask = (input_ids == int(source_id)).unsqueeze(-1)
            changed = changed + mask.to(changed.dtype) * delta.to(device=changed.device, dtype=changed.dtype).view(1,1,-1)
        return changed
    handle = embedding.register_forward_hook(edit_embedding)
    try:
        with torch.no_grad():
            generated = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, use_cache=False)
        answer=tok.decode(generated[0, inputs['input_ids'].shape[1]:], skip_special_tokens=True).strip()
        return answer, match_counts
    finally:
        handle.remove()

def generate_with_token_edits(tok, model, device, prompt, layer_index, edits, max_new_tokens=100):
    import torch
    formatted = format_model_prompt(tok, prompt)
    inputs = tok(formatted, return_tensors='pt', truncation=True, max_length=256).to(device)
    valid_edits = {int(pos): delta for pos, delta in edits.items() if 0 <= int(pos) < inputs['input_ids'].shape[1]}
    if not valid_edits:
        raise ValueError('No valid token edits were supplied.')
    module = transformer_layers(model)[layer_index]
    def edit_tokens(_module, _inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        changed = hidden.clone()
        for position, delta in valid_edits.items():
            if position < changed.shape[1]:
                changed[:, position, :] += delta.to(device=hidden.device, dtype=hidden.dtype)
        return (changed,) + output[1:] if isinstance(output, tuple) else changed
    handle = module.register_forward_hook(edit_tokens)
    try:
        with torch.no_grad():
            generated = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, use_cache=False)
        return tok.decode(generated[0, inputs['input_ids'].shape[1]:], skip_special_tokens=True).strip()
    finally:
        handle.remove()

def format_model_prompt(tok, prompt):
    messages = [{'role': 'user', 'content': prompt}]
    if hasattr(tok, 'apply_chat_template'):
        try:
            return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except Exception:
            pass
    return prompt

def generate_model_text(tok, model, device, prompt, layer_index=None, direction=None, strength=0.0, max_new_tokens=120):
    import torch
    handle = None
    if direction is not None and strength != 0:
        module = transformer_layers(model)[layer_index]
        def hook(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            delta = direction.to(device=hidden.device, dtype=hidden.dtype).view(1, 1, -1) * float(strength)
            changed = hidden + delta
            return (changed,) + output[1:] if isinstance(output, tuple) else changed
        handle = module.register_forward_hook(hook)
    try:
        inputs = tok(format_model_prompt(tok, prompt), return_tensors='pt').to(device)
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, use_cache=False)
        return tok.decode(output[0, inputs['input_ids'].shape[1]:], skip_special_tokens=True).strip()
    finally:
        if handle is not None:
            handle.remove()

try:
    models = ollama_tags()
    connected = True
except Exception:
    models, connected = [], False

with st.sidebar:
    st.header('Local model')
    st.write('Ollama API:', '🟢 connected' if connected else '🔴 unavailable')
    if not connected: st.error('Start Ollama: open the Ollama app, then retry.')
    if models:
        default_idx = next((i for i,m in enumerate(models) if 'gemma3' in m.lower()), 0)
        ollama_model = st.selectbox('Ollama model', models, index=default_idx)
    else:
        ollama_model = st.text_input('Ollama model name', 'gemma3:1b')
    st.divider()
    st.subheader('Neural inspection model')
    hf_model = st.text_input('Hugging Face model ID', DEFAULT_HF_MODEL, help='Gemma downloads may require accepting Google’s licence on Hugging Face and setting HF_TOKEN.')
    st.caption('Ollama generates agent replies. Transformers loads corresponding Hugging Face weights to inspect hidden states.')

agents_tab, compare_tab, network_tab, vector_tab, steering_tab, token3d_tab, global_vocab_tab, context_lab_tab, semantic_lab_tab, sae_tab, subject_tab, guide_tab = st.tabs(['🤖 Agent experiment', '🔬 Compare words & questions', '🕸️ Neural activity explorer', '🌌 Vector space explorer', '🧪 Feature steering lab', '🧊 3D token manipulation', '🌐 Global vocabulary space', '🧭 Context trajectory lab', '🧠 Semantic Confusion Lab', '🧬 Sparse Autoencoder Lab', '🎯 Subject obsession experiment', '📘 How to interpret this'])

with agents_tab:
    st.subheader('Watch agents reason together')
    st.write('Each role is a separate call to your local Ollama model. Transcript is real model output; neural panels capture activations separately.')
    topic = st.text_area('Experiment question', 'Should a city replace some car lanes with protected cycle lanes?', height=90)
    rounds = st.slider('Discussion rounds', 1, 3, 2)
    roles = [
      ('Researcher','Identify the strongest evidence, assumptions and uncertainties. Be concise.'),
      ('Critic','Challenge the previous answer. Find weak assumptions, missing evidence and counterexamples.'),
      ('Synthesiser','Compare the positions and produce a balanced conclusion. State what would change your mind.')]
    if st.button('▶ Run agent experiment', type='primary', disabled=not connected):
        transcript=[]; context=''
        panel=st.container()
        with st.spinner('Agents are exchanging messages through Ollama…'):
            for rnd in range(rounds):
                for name, instruction in roles:
                    prompt=f'Experiment: {topic}\nRound: {rnd+1}\nPrevious discussion:\n{context[-6500:]}\n\nYour role: {instruction}\nRespond to the discussion, not just the original question.'
                    answer=ollama_chat(ollama_model,[{'role':'user','content':prompt}])
                    item={'round':rnd+1,'agent':name,'message':answer}; transcript.append(item)
                    context += f"\n{name}: {answer}\n"
                    with panel:
                        with st.chat_message(name.lower()):
                            st.markdown(f'**Round {rnd+1} · {name}**\n\n{answer}')
        st.session_state['agent_transcript']=transcript
        st.success('Experiment complete. Transcript saved below.')
    if st.session_state.get('agent_transcript'):
        st.download_button('Download agent transcript (JSON)', json.dumps(st.session_state['agent_transcript'],indent=2), 'agent_transcript.json','application/json')
        st.markdown('**Inspect the neural response to any agent message**')
        choices=[f"R{x['round']} · {x['agent']}" for x in st.session_state['agent_transcript']]
        selected=st.selectbox('Choose message',range(len(choices)),format_func=lambda i:choices[i])
        chosen=st.session_state['agent_transcript'][selected]
        st.text_area('Selected agent text',chosen['message'],height=100,key='agent_selected_text')
        if st.button('Capture this message in the neural explorer'):
            st.session_state['inspect_text']=chosen['message']
            st.info('Message copied to the comparison tab input.')

with compare_tab:
    st.subheader('Does one word produce a different internal representation?')
    c1,c2=st.columns(2)
    with c1: text_a=st.text_area('Input A','The animal sat on the bank.',height=100)
    with c2: text_b=st.text_area('Input B','The investor visited the bank.',height=100)
    st.caption('A useful controlled test changes one word or surrounding context.')
    if st.button('🔬 Compare actual activations', type='primary'):
        try:
            with st.spinner('Loading model and capturing hidden states… first run may download weights.'):
                ta,ha,aa=inspect_text(text_a,hf_model); tb,hb,ab=inspect_text(text_b,hf_model)
            st.session_state['comparison']={'ta':ta,'ha':ha,'aa':aa,'tb':tb,'hb':hb,'ab':ab,'a':text_a,'b':text_b}
            st.success('Captured real hidden-state tensors from the model.')
        except Exception as e:
            st.error(f'Could not load or inspect the model: {e}')
            st.info('Gemma access may require accepting the model licence at huggingface.co/google/gemma-3-1b-it and setting HF_TOKEN.')
    if 'comparison' in st.session_state:
        d=st.session_state['comparison']; ha,hb=d['ha'],d['hb']
        va=ha.mean(axis=1); vb=hb.mean(axis=1)
        n=min(len(va),len(vb)); diff=np.linalg.norm(va[:n]-vb[:n],axis=1)
        st.markdown('**Layer-by-layer representation difference**')
        st.plotly_chart(px.line(x=list(range(n)),y=diff,markers=True,labels={'x':'Layer (0 = embedding)','y':'L2 distance'},title='Difference between mean token representations'),use_container_width=True)
        st.caption('Distance between mean token hidden-state vectors; not a measure of meaning or confidence.')
        layer=st.slider('Layer to inspect',0,n-1,min(n-1,n//2),key='cmp_layer')
        xa=ha[layer]; xb=hb[layer]; joined=np.concatenate([xa,xb],axis=0)
        coords=PCA(n_components=2).fit_transform(joined)
        frame=pd.DataFrame({'PC1':coords[:,0],'PC2':coords[:,1],'Token':safe_tokens(d['ta'])+safe_tokens(d['tb']),'Input':['A']*len(xa)+['B']*len(xb)})
        st.plotly_chart(px.scatter(frame,x='PC1',y='PC2',color='Input',hover_data=['Token'],text='Token',title=f'Token representations at layer {layer}'),use_container_width=True)
        if d['aa'] is not None and d['ab'] is not None:
            a,b=st.columns(2)
            with a: st.plotly_chart(px.imshow(d['aa'],x=safe_tokens(d['ta']),y=safe_tokens(d['ta']),aspect='auto',title='Input A · mean attention heads',labels={'x':'Key token','y':'Query token','color':'Attention'}),use_container_width=True)
            with b: st.plotly_chart(px.imshow(d['ab'],x=safe_tokens(d['tb']),y=safe_tokens(d['tb']),aspect='auto',title='Input B · mean attention heads',labels={'x':'Key token','y':'Query token','color':'Attention'}),use_container_width=True)
        st.markdown('**Raw activation values**')
        which=st.radio('Input',['A','B'],horizontal=True,key='rawwhich')
        arr=ha if which=='A' else hb; toks=d['ta'] if which=='A' else d['tb']
        view=arr[layer][:,:min(128,arr.shape[2])]
        st.plotly_chart(px.imshow(view.T,x=safe_tokens(toks),y=[f'unit {i}' for i in range(view.shape[1])],aspect='auto',color_continuous_scale='RdBu_r',title=f'Hidden-state values · layer {layer}'),use_container_width=True)

with network_tab:
    st.subheader('Layer × token activation map')
    st.write('Each cell is the RMS magnitude of the hidden-state vector for one token at one layer.')
    prompt=st.text_area('Text to inspect',st.session_state.get('inspect_text','Why does the same word mean different things in different sentences?'),height=90,key='network_prompt')
    if st.button('⚡ Illuminate network',type='primary'):
        try:
            with st.spinner('Running forward pass and collecting hidden states…'):
                tokens,hs,att=inspect_text(prompt,hf_model)
            st.session_state['single']={'tokens':tokens,'hs':hs,'att':att,'prompt':prompt}
            st.success(f'Captured {hs.shape[0]-1} transformer layers and {hs.shape[1]} tokens.')
        except Exception as e:
            st.error(f'Activation capture failed: {e}')
            st.info('Check Hugging Face model access and HF_TOKEN. Start with google/gemma-3-1b-it on a 16GB Mac.')
    if 'single' in st.session_state:
        d=st.session_state['single']; hs=d['hs']; tokens=safe_tokens(d['tokens'])
        rms=np.sqrt(np.mean(np.square(hs),axis=2))
        st.plotly_chart(px.imshow(rms,x=tokens,y=[f'Layer {i}' for i in range(hs.shape[0])],aspect='auto',color_continuous_scale='Viridis',title='Hidden-state RMS · layer × token'),use_container_width=True)
        layer=st.slider('Choose layer',0,hs.shape[0]-1,hs.shape[0]-1,key='single_layer')
        vec=hs[layer]
        st.plotly_chart(px.bar(x=tokens,y=np.linalg.norm(vec,axis=1),labels={'x':'Token','y':'Hidden-state L2 norm'},title=f'Activation magnitude per token · layer {layer}'),use_container_width=True)
        if d['att'] is not None:
            st.plotly_chart(px.imshow(d['att'],x=tokens,y=tokens,aspect='auto',title='Final-layer attention · averaged across heads',labels={'x':'Key token','y':'Query token','color':'Attention'}),use_container_width=True)
        st.download_button('Download captured activations (NumPy)',data=hs.astype('float32').tobytes(),file_name='hidden_states_float32.bin',mime='application/octet-stream')

with vector_tab:
    st.subheader('Explore Gemma text vectors in 3D')
    st.write('Compare one vector per complete sentence. The lab uses Ollama embeddings when supported, or falls back to mean-pooled Gemma hidden states when Ollama returns HTTP 501.')
    st.caption('Uses Ollama /api/embed when supported. If Ollama returns HTTP 501, falls back to mean-pooled final-layer token states from the selected Hugging Face Gemma model.')
    default_texts=['The investor visited the bank.','The fisherman sat beside the bank.','The river flooded the bank.','The bank approved the loan.','The river flowed through the valley.','The dog chased the cat.','The cat chased the dog.','Python is used to train neural networks.','An algorithm sorts a list of numbers.','I feel happy and excited.','I feel sad and disappointed.','Gravity attracts objects with mass.']
    vector_input=st.text_area('One sentence per line','\n'.join(default_texts),height=230,key='vector_input')
    projection=st.selectbox('Projection method',['PCA','t-SNE'],key='vector_projection')
    if st.button('🌌 Extract and plot vectors',type='primary',key='extract_vectors'):
        try:
            lines=[line.strip() for line in vector_input.splitlines() if line.strip()]
            if len(lines)<3: st.warning('Enter at least three sentences.')
            else:
                vectors=[]; progress=st.progress(0); vector_source='Ollama embedding endpoint'
                # Try Ollama's native embedding API first. Some model/server combinations
                # return HTTP 501 because the loaded model does not implement embeddings.
                try:
                    for i,line in enumerate(lines):
                        response=requests.post(f'{OLLAMA_URL}/api/embed',json={'model':ollama_model,'input':line},timeout=180)
                        response.raise_for_status()
                        vectors.append(response.json()['embeddings'][0])
                        progress.progress((i+1)/len(lines))
                except requests.RequestException as ollama_error:
                    status = getattr(getattr(ollama_error, 'response', None), 'status_code', None)
                    if status != 501:
                        raise
                    # Fallback: derive sentence vectors from the same Gemma checkpoint
                    # used by the neural inspector, by mean-pooling final-layer token states.
                    vector_source='Gemma mean-pooled final-layer hidden states (Transformers fallback)'
                    vectors=[]; progress.progress(0)
                    for i,line in enumerate(lines):
                        tokens, hidden_states, attention = inspect_text(line, hf_model, max_tokens=256)
                        sentence_vector=hidden_states[-1].mean(axis=0)
                        vectors.append(sentence_vector)
                        progress.progress((i+1)/len(lines))
                    st.warning('Ollama returned 501 for /api/embed. Using mean-pooled Gemma hidden states from the Hugging Face model instead. This is a different, clearly labelled measurement.')
                matrix=np.asarray(vectors,dtype=np.float32)
                if matrix.shape[0] < 3 or matrix.shape[1] < 3:
                    raise ValueError('The embedding vectors do not have enough dimensions for a 3D projection.')
                if projection=='PCA': coords=PCA(n_components=3).fit_transform(matrix)
                else:
                    from sklearn.manifold import TSNE
                    perplexity=min(10,max(2,(len(lines)-1)//3))
                    coords=TSNE(n_components=3,perplexity=perplexity,init='pca',learning_rate='auto',random_state=7).fit_transform(matrix)
                frame=pd.DataFrame({'PC1':coords[:,0],'PC2':coords[:,1],'PC3':coords[:,2],'Sentence':lines})
                fig=px.scatter_3d(frame,x='PC1',y='PC2',z='PC3',hover_name='Sentence',title=f'{projection} projection · {vector_source}')
                fig.update_traces(marker=dict(size=6,opacity=.85)); fig.update_layout(height=650,margin=dict(l=0,r=0,t=45,b=0))
                st.plotly_chart(fig,use_container_width=True)
                from sklearn.preprocessing import normalize
                similarity=normalize(matrix)@normalize(matrix).T
                st.subheader('Cosine similarity')
                st.dataframe(pd.DataFrame(similarity,index=lines,columns=lines).style.format('{:.3f}'),use_container_width=True)
                st.download_button('Download vectors CSV',pd.DataFrame(matrix).to_csv(index=False).encode(),'gemma_text_vectors.csv','text/csv')
                st.session_state['vector_matrix']=matrix; st.session_state['vector_texts']=lines
                st.session_state['vector_source']=vector_source
                st.success(f'Extracted {len(lines)} vectors, each with {matrix.shape[1]} dimensions. Source: {vector_source}.')
        except Exception as e:
            st.error(f'Could not extract text vectors: {e}')
            st.info('If the Hugging Face fallback is required, check that the selected model can be downloaded and that HF_TOKEN is configured if access is gated.')
    if 'vector_matrix' in st.session_state:
        matrix=st.session_state['vector_matrix']; texts=st.session_state['vector_texts']
        chosen=st.selectbox('Inspect a saved text vector',range(len(texts)),format_func=lambda i:texts[i],key='vector_inspect')
        st.line_chart(pd.Series(matrix[chosen],name='Embedding value'))
        st.caption(f'Vector dimensions: {matrix.shape[1]}')


with steering_tab:
    st.subheader('Intervene on a learned activation direction')
    st.write('Build a direction from contrasting examples, then add or subtract it at a selected transformer layer during generation.')
    st.warning('This changes activations in the Hugging Face Transformers model for this generation only. It does not alter Ollama weights or permanently retrain Gemma. The direction is distributed across the hidden dimensions; it is not assumed to be one neuron.')
    pos_text=st.text_area('Positive examples · financial-bank meaning','The bank approved the mortgage.\nShe deposited money at the bank.\nThe financial institution offered a loan.',height=110,key='steer_positive')
    neg_text=st.text_area('Contrast examples · river-bank meaning','The fisherman sat on the river bank.\nThe river overflowed its bank after the storm.\nWe walked along the grassy bank.',height=110,key='steer_negative')
    target_prompt=st.text_area('Question to ask Gemma','Explain what happens when a fisherman sits on the bank of a river.',height=90,key='steer_prompt')
    layer_index=st.number_input('Transformer layer (zero-based)',min_value=0,max_value=63,value=12,step=1,key='steer_layer')
    strength=st.slider('Steering strength',min_value=-5.0,max_value=5.0,value=2.0,step=0.25,help='Positive pushes towards the positive examples; negative pushes towards the contrast examples.',key='steer_strength')
    if st.button('🧪 Build direction and compare outputs',type='primary',key='run_steering'):
        try:
            with st.spinner('Measuring contrast activations and generating baseline and steered answers…'):
                tok,model,device,direction,total_layers=make_steering_vector(pos_text,neg_text,hf_model,int(layer_index))
                baseline=generate_model_text(tok,model,device,target_prompt)
                steered=generate_model_text(tok,model,device,target_prompt,int(layer_index),direction,strength)
                st.session_state['steering_result']={'baseline':baseline,'steered':steered,'layer':int(layer_index),'strength':float(strength),'layers':total_layers}
            st.success(f'Intervention complete. Model has {total_layers} transformer layers.')
        except Exception as e:
            st.error(f'Could not run feature-steering experiment: {e}')
            st.info('Check Hugging Face model access and choose a layer within the model range. This experiment uses Transformers, not Ollama.')
    if st.session_state.get('steering_result'):
        result=st.session_state['steering_result']
        left,right=st.columns(2)
        with left:
            st.markdown('**Baseline · no intervention**')
            st.write(result['baseline'])
        with right:
            st.markdown(f"**Steered · layer {result['layer']} · strength {result['strength']:+.2f}**")
            st.write(result['steered'])
        st.caption('A changed answer demonstrates an effect of this intervention, not proof that a single neuron represents the concept. Repeat with several prompts and strengths to test reliability.')


with token3d_tab:
    st.subheader('Word association & 3D representation editor')
    st.write('Choose individual token occurrences and pull each one towards another token representation, or give it its own independent 3D displacement. You can edit many tokens in the same experiment.')
    st.warning('These are temporary interventions on contextual token activations at one transformer layer. The graph is a 3D PCA projection of a much larger space; edits approximate movement along those three PCA directions. This does not rewrite the model weights or permanently change word meanings.')
    token_prompt=st.text_area('Sentence or prompt to investigate','The fisherman sat on the bank of the river. Explain what the bank means in this sentence.',height=90,key='token3d_prompt')
    token_layer=st.number_input('Transformer layer to inspect',min_value=0,max_value=63,value=12,step=1,key='token3d_layer')
    st.markdown('### Targeted experiment: make “bank” mean the financial institution')
    st.write('This experiment does not move bank towards the unrelated token “money”. It compares the activation of the first bank in your prompt with the activation of bank in a reference sentence where it clearly means a financial institution, then transfers that contextual difference onto the prompt occurrence.')
    financial_reference=st.text_input('Financial meaning reference sentence','The customer sat inside the bank where he keeps his money.',key='bank_financial_reference')
    override_strength=st.slider('Financial-context transfer strength',0.0,2.0,1.0,0.1,key='bank_override_strength',help='1.0 transfers the full measured activation difference at the selected layer; higher values amplify it.')
    if st.button('🏦 Run financial-bank override experiment',type='primary',key='run_bank_override'):
        try:
            with st.spinner('Capturing financial and river-context bank activations, then generating both answers…'):
                base,changed,position,delta_norm,occurrences=run_financial_bank_override(token_prompt,financial_reference,hf_model,int(token_layer),override_strength)
                st.session_state['bank_override_result']={'baseline':base,'changed':changed,'position':position,'delta_norm':delta_norm,'strength':override_strength,'layer':int(token_layer),'occurrences':occurrences,'reference':financial_reference}
            st.success('Financial-context intervention completed.')
        except Exception as e:
            st.error(f'Could not run the financial-bank override: {e}')
            st.info('Use a prompt containing the word “bank”. The experiment targets the first occurrence in the prompt and requires a fast tokenizer with offset mappings.')
    if st.session_state.get('bank_override_result'):
        result=st.session_state['bank_override_result']
        st.markdown('**Original vs financial-context intervention**')
        left,right=st.columns(2)
        with left:
            st.markdown('**Original answer**')
            st.write(result['baseline'])
        with right:
            st.markdown('**After financial-bank intervention**')
            st.write(result['changed'])
        st.caption(f"Changed first “bank” occurrence at token position {result['position']}, layer {result['layer']}, transfer strength {result['strength']:.1f}. Reference activation difference norm: {result['delta_norm']:.3f}.")
    st.divider()
    if st.button('🔍 Capture word representations',type='primary',key='capture_3d_tokens'):
        try:
            with st.spinner('Capturing contextual token activations and building the 3D projection…'):
                tok,model,device,tokens,vectors=capture_prompt_space(token_prompt,hf_model,int(token_layer))
                if len(tokens)<4: raise ValueError('Prompt produced too few tokens.')
                pca=PCA(n_components=3)
                raw_coords=pca.fit_transform(vectors)
                coord_scale=np.maximum(raw_coords.std(axis=0),1e-6)
                coords=raw_coords/coord_scale
                display_tokens=safe_tokens(tokens)
                st.session_state['token3d']={'tokens':tokens,'vectors':vectors,'coords':coords,'raw_coords':raw_coords,'coord_scale':coord_scale,'pca':pca,'prompt':token_prompt,'layer':int(token_layer)}
            st.success(f'Captured {len(tokens)} token positions at layer {int(token_layer)}.')
        except Exception as e:
            st.error(f'Could not capture token representations: {e}')
    if st.session_state.get('token3d'):
        data=st.session_state['token3d']
        display_tokens=safe_tokens(data['tokens'])
        labels=[f'{i}: {token}' for i,token in enumerate(display_tokens)]
        st.markdown('**Choose an experiment or edit tokens manually**')
        preset=st.selectbox('Preset movement experiment',[
            'Manual editing',
            'Disambiguation: question occurrence of bank → river',
            'Override: first bank occurrence → money',
            'Swap: first bank → money; second bank → river',
            'Context shift: fisherman → investor',
            'Contrast: river → money'
        ],key='token3d_preset')
        def find_token_occurrences(term):
            found=[]
            for i,t in enumerate(display_tokens):
                clean=re.sub(r'[^a-zA-Z]+','',str(t).replace('␠','').lower())
                if clean==term.lower():
                    found.append(i)
            return found
        preset_edits={}
        preset_shifts={}
        preset_summary=[]
        if preset!='Manual editing':
            bank_positions=find_token_occurrences('bank')
            river_positions=find_token_occurrences('river')
            money_positions=find_token_occurrences('money')
            fisherman_positions=find_token_occurrences('fisherman')
            investor_positions=find_token_occurrences('investor')
            def add_preset(source_idx,target_idx,strength,label):
                shift=(data['coords'][target_idx]-data['coords'][source_idx])*strength
                preset_edits[source_idx]=data['pca'].components_.T @ (shift*data['coord_scale'])
                preset_shifts[source_idx]=shift
                preset_summary.append({'token':display_tokens[source_idx],'target':display_tokens[target_idx],'strength':strength,'experiment':label})
            try:
                if preset.startswith('Disambiguation'):
                    if len(bank_positions)<2 or not river_positions: raise ValueError('This preset needs two occurrences of “bank” and at least one “river”.')
                    add_preset(bank_positions[1],river_positions[0],0.65,'Question bank towards river')
                elif preset.startswith('Override'):
                    if not bank_positions or not money_positions: raise ValueError('This preset needs “bank” and “money” in the prompt.')
                    add_preset(bank_positions[0],money_positions[0],0.75,'First bank towards money')
                elif preset.startswith('Swap'):
                    if len(bank_positions)<2 or not money_positions or not river_positions: raise ValueError('This preset needs two “bank” occurrences plus “money” and “river”.')
                    add_preset(bank_positions[0],money_positions[0],0.75,'First bank towards money')
                    add_preset(bank_positions[1],river_positions[0],0.75,'Second bank towards river')
                elif preset.startswith('Context shift'):
                    if not fisherman_positions or not investor_positions: raise ValueError('This preset needs “fisherman” and “investor” in the prompt.')
                    add_preset(fisherman_positions[0],investor_positions[0],0.6,'Fisherman towards investor')
                elif preset.startswith('Contrast'):
                    if not river_positions or not money_positions: raise ValueError('This preset needs “river” and “money” in the prompt.')
                    add_preset(river_positions[0],money_positions[0],0.8,'River towards money')
            except ValueError as e:
                st.warning(str(e))
            selected_indices=list(preset_edits)
            edit_vectors=preset_edits.copy()
            edit_summary=preset_summary.copy()
            st.caption('Preset edits are automatically applied to the matching token occurrences. The prompt must contain the words named by the preset.')
        else:
            selected_labels=st.multiselect('Tokens to manipulate (select several)',labels,key='token3d_multi')
            selected_indices=[labels.index(label) for label in selected_labels]
            edit_vectors={}
            edit_summary=[]
        frame=pd.DataFrame(data['coords'],columns=['PC1','PC2','PC3'])
        frame['Token']=display_tokens
        frame['Status']='Unchanged'
        for edited_index, edited_shift in preset_shifts.items():
            frame.loc[edited_index,['PC1','PC2','PC3']]=data['coords'][edited_index]+edited_shift
            frame.loc[edited_index,'Status']='Edited'
        if preset=='Manual editing' and selected_indices:
            st.markdown('**Configure each selected token independently**')
            st.caption('For each selected token, choose a different target token and an association strength. Positive strength pulls its activation towards the target; negative strength pushes it away.')
            for idx in selected_indices:
                with st.expander(f'Edit {labels[idx]}',expanded=True):
                    other_labels=[label for j,label in enumerate(labels) if j!=idx]
                    target_label=st.selectbox('Associate this token with', ['No association']+other_labels,key=f't3_target_{idx}')
                    mode=st.radio('Edit type',['Associate towards target','Independent movement'],horizontal=True,key=f't3_mode_{idx}')
                    if mode=='Associate towards target' and target_label!='No association':
                        target_idx=labels.index(target_label)
                        strength=st.slider('Association strength',-1.0,2.0,0.5,0.05,key=f't3_strength_{idx}')
                        shift=(data['coords'][target_idx]-data['coords'][idx])*strength
                    else:
                        st.caption('Move this token independently in the projected space.')
                        ux,uy,uz=st.columns(3)
                        with ux: mx=st.slider('PC1 offset',-2.0,2.0,0.0,0.05,key=f't3_mx_{idx}')
                        with uy: my=st.slider('PC2 offset',-2.0,2.0,0.0,0.05,key=f't3_my_{idx}')
                        with uz: mz=st.slider('PC3 offset',-2.0,2.0,0.0,0.05,key=f't3_mz_{idx}')
                        shift=np.array([mx,my,mz],dtype=np.float32)
                    edit_vectors[idx]=data['pca'].components_.T @ (shift*data['coord_scale'])
                    frame.loc[idx,['PC1','PC2','PC3']]=data['coords'][idx]+shift
                    frame.loc[idx,'Status']='Edited'
                    edit_summary.append({'token':display_tokens[idx],'target':target_label if mode=='Associate towards target' else 'Independent offset','strength_or_shift':float(np.linalg.norm(shift))})
        frame['Label']=frame.apply(lambda r:f"{r['Token']} · {r['Status']}",axis=1)
        fig=px.scatter_3d(frame,x='PC1',y='PC2',z='PC3',color='Status',text='Token',hover_data=['Token','Status'],title='Contextual token representations · individual edits')
        fig.update_traces(marker=dict(size=6))
        st.plotly_chart(fig,use_container_width=True)
        st.caption('Each dot is a token occurrence in this prompt, not a universal word embedding. Repeated words can have different contextual representations.')
        if edit_vectors:
            for edited_index in edit_vectors:
                frame.loc[edited_index,'Status']='Edited'
            st.markdown('**Intervention summary**')
            st.dataframe(pd.DataFrame(edit_summary),use_container_width=True,hide_index=True)
            if st.button('▶ Generate with edited representations',type='primary',key='apply_token_move'):
                try:
                    with st.spinner('Running baseline and individually edited generations…'):
                        tok,model,device=load_interpreter(hf_model,bool(os.getenv('HF_TOKEN')))
                        baseline=generate_model_text(tok,model,device,token_prompt)
                        import torch
                        tensor_edits={idx:torch.tensor(delta,dtype=torch.float32) for idx,delta in edit_vectors.items()}
                        changed=generate_with_token_edits(tok,model,device,token_prompt,data['layer'],tensor_edits)
                    st.session_state['token3d_output']={'baseline':baseline,'changed':changed,'edits':edit_summary,'layer':data['layer']}
                except Exception as e:
                    st.error(f'Could not generate with edited representations: {e}')
        if st.session_state.get('token3d_output'):
            out=st.session_state['token3d_output']
            left,right=st.columns(2)
            with left:
                st.markdown('**Original model output**')
                st.write(out['baseline'])
            with right:
                st.markdown('**Output after editing token representations**')
                st.write(out['changed'])
            st.caption(f"Applied {len(out['edits'])} individual token edits at layer {out['layer']}. Compare across multiple prompts and layers before drawing conclusions.")


with global_vocab_tab:
    st.subheader('Global vocabulary space · change word associations')
    st.write('Explore the model’s actual input-token embedding table. These are global vocabulary vectors, shared wherever a token occurs. Move selected tokens towards other vocabulary tokens and test the effect on a complete prompt.')
    st.warning('This edits input embeddings temporarily in memory for one generation. It does not permanently rewrite the model. Many words are split into multiple tokenizer pieces; this first version only applies edits to words represented by a single token, and reports multi-token words rather than silently editing the wrong thing.')
    vocab_words=st.text_input('Words to explore (comma-separated)','bank, money, finance, investment, river, fisherman, water, account',key='global_vocab_words')
    vocab_prompt=st.text_area('Prompt to test','The fisherman sat on the bank of the river. Explain what the bank means in this sentence.',height=90,key='global_vocab_prompt')
    vocab_targets=[w.strip() for w in vocab_words.split(',') if w.strip()]
    if st.button('🌐 Load global word representations',type='primary',key='load_global_vocab'):
        try:
            with st.spinner('Reading Gemma vocabulary embeddings and finding nearest neighbours…'):
                tok,model,device=load_interpreter(hf_model,bool(os.getenv('HF_TOKEN')))
                records=[]; word_data={}
                for word in vocab_targets:
                    token_id, pieces, neighbours=nearest_vocab_tokens(tok,model,word,500)
                    variants=get_global_token_variants(tok,word)
                    if token_id is None or not variants:
                        records.append({'Word':word,'Token pieces':str(tok.convert_ids_to_tokens(pieces)),'Status':'No single-token variant found; cannot safely edit'})
                    else:
                        vector=model.get_input_embeddings().weight[token_id].detach().float().cpu().numpy()
                        variant_vectors={vid:model.get_input_embeddings().weight[vid].detach().float().cpu().numpy() for vid in variants}
                        word_data[word]={'id':token_id,'token_ids':list(variants.keys()),'variant_tokens':variants,'vector':vector,'variant_vectors':variant_vectors,'neighbours':neighbours}
                        records.append({'Word':word,'Token':tok.convert_ids_to_tokens(token_id),'Token IDs edited':str([(vid,variants[vid]) for vid in variants]),'Status':'Editable across detected word-boundary variants'})
                st.session_state['global_vocab_data']={'words':word_data,'records':records,'model_id':hf_model}
            st.success(f'Loaded {len(word_data)} editable single-token words from the model vocabulary.')
        except Exception as e:
            st.error(f'Could not inspect global vocabulary embeddings: {e}')
    if st.session_state.get('global_vocab_data'):
        gd=st.session_state['global_vocab_data']
        st.dataframe(pd.DataFrame(gd['records']),use_container_width=True,hide_index=True)
        if gd['words']:
            # Build a local 3D view from the chosen vocabulary tokens and their nearest neighbours.
            vocab_vectors=[]; vocab_labels=[]; vocab_roles=[]
            tok,model,device=load_interpreter(hf_model,bool(os.getenv('HF_TOKEN')))
            for word,info in gd['words'].items():
                vocab_vectors.append(info['vector']); vocab_labels.append(word); vocab_roles.append('Selected vocabulary word')
                for neighbour_id, neighbour_token, similarity in info['neighbours'][:5]:
                    neighbour_vector=model.get_input_embeddings().weight[neighbour_id].detach().float().cpu().numpy()
                    vocab_vectors.append(neighbour_vector)
                    vocab_labels.append(neighbour_token)
                    vocab_roles.append('Nearest vocabulary neighbour')
            unique={}
            for vector,label,role in zip(vocab_vectors,vocab_labels,vocab_roles):
                unique[label]=(vector,label,role)
            vocab_vectors=[x[0] for x in unique.values()]
            vocab_labels=[x[1] for x in unique.values()]
            vocab_roles=[x[2] for x in unique.values()]
            if len(vocab_vectors)>=3:
                vocab_pca=PCA(n_components=3)
                vocab_coords=vocab_pca.fit_transform(np.asarray(vocab_vectors))
                vocab_frame=pd.DataFrame(vocab_coords,columns=['PC1','PC2','PC3'])
                vocab_frame['Token']=vocab_labels; vocab_frame['Type']=vocab_roles
                fig=px.scatter_3d(vocab_frame,x='PC1',y='PC2',z='PC3',color='Type',text='Token',hover_data=['Token'],title='Global input-embedding space · selected words and nearest neighbours')
                fig.update_traces(marker=dict(size=6))
                st.plotly_chart(fig,use_container_width=True)
                st.caption('This is a local projection of selected entries from Gemma’s full vocabulary table, not a 3D rendering of every vocabulary token.')
            st.markdown('**Nearest neighbours in Gemma’s original input-embedding space**')
            source_word=st.selectbox('Choose a word to inspect',list(gd['words']),key='global_vocab_source')
            src=gd['words'][source_word]
            neighbour_limit=st.select_slider('Number of nearest vocabulary entries to display',[10,25,50,100,250,500],value=100,key='global_neighbour_limit')
            neighbour_rows=[{'Token ID':i,'Token':t,'Cosine similarity':round(score,5)} for i,t,score in src['neighbours'][:neighbour_limit]]
            st.dataframe(pd.DataFrame(neighbour_rows),use_container_width=True,hide_index=True)
            st.caption('Cosine similarity is calculated directly from the selected input-embedding vector and vocabulary vectors. It is a geometric similarity, not a guaranteed synonym or human-readable definition.')
            if len(src['neighbours'])>=3:
                st.markdown('**3D map of nearest vocabulary entries**')
                n_vectors=[src['vector']]
                n_labels=[source_word]
                n_scores=[1.0]
                for nid,ntoken,nscore in src['neighbours'][:neighbour_limit]:
                    n_vectors.append(model.get_input_embeddings().weight[nid].detach().float().cpu().numpy())
                    n_labels.append(ntoken); n_scores.append(nscore)
                n_coords=PCA(n_components=3).fit_transform(np.asarray(n_vectors))
                n_frame=pd.DataFrame(n_coords,columns=['PC1','PC2','PC3'])
                n_frame['Token']=n_labels; n_frame['Cosine similarity']=n_scores
                n_frame['Role']=['Selected word']+['Nearest neighbour']*len(src['neighbours'][:neighbour_limit])
                n_fig=px.scatter_3d(n_frame,x='PC1',y='PC2',z='PC3',color='Role',size='Cosine similarity',text='Token',hover_data=['Token','Cosine similarity'],title=f'{source_word}: nearest {neighbour_limit} vocabulary vectors')
                st.plotly_chart(n_fig,use_container_width=True)
            st.markdown('**How this word changes through Gemma’s transformer layers**')
            context_word=st.text_input('Word to trace in the test prompt',source_word,key='layer_trace_word')
            if st.button('🧬 Trace contextual representation through every layer',key='trace_word_layers'):
                try:
                    with st.spinner('Capturing this word’s hidden state at every transformer layer…'):
                        trace_tok,trace_model,trace_device=load_interpreter(hf_model,bool(os.getenv('HF_TOKEN')))
                        positions,layer_vectors=capture_layerwise_word_representations(trace_tok,trace_model,trace_device,vocab_prompt,context_word)
                        st.session_state['global_layer_trace']={'word':context_word,'positions':positions,'vectors':layer_vectors,'prompt':vocab_prompt}
                    st.success(f'Traced {context_word} at {len(layer_vectors)} representation stages; token positions: {positions}.')
                except Exception as e:
                    st.error(f'Could not trace contextual representations: {e}')
            if st.session_state.get('global_layer_trace'):
                trace=st.session_state['global_layer_trace']
                layer_vectors=trace['vectors']
                if len(layer_vectors)>=3:
                    layer_coords=PCA(n_components=3).fit_transform(layer_vectors)
                    layer_frame=pd.DataFrame(layer_coords,columns=['PC1','PC2','PC3'])
                    layer_frame['Layer']=[f'Embedding / layer {i}' for i in range(len(layer_vectors))]
                    layer_frame['Index']=list(range(len(layer_vectors)))
                    layer_fig=px.line_3d(layer_frame,x='PC1',y='PC2',z='PC3',markers=True,text='Layer',hover_data=['Index'],title=f'Contextual trajectory of “{trace["word"]}” through Gemma')
                    st.plotly_chart(layer_fig,use_container_width=True)
                # Compare each contextual state to the original vocabulary embedding table.
                st.markdown('**Nearest vocabulary tokens to this contextual representation at each layer**')
                trace_tok,trace_model,trace_device=load_interpreter(hf_model,bool(os.getenv('HF_TOKEN')))
                emb=trace_model.get_input_embeddings().weight.detach().float()
                trace_rows=[]
                import torch
                for li,vector in enumerate(trace['vectors']):
                    q=torch.tensor(vector,dtype=torch.float32,device=emb.device)
                    q=torch.nn.functional.normalize(q.unsqueeze(0),dim=-1)
                    best_scores=torch.empty(0); best_ids=torch.empty(0,dtype=torch.long)
                    for start in range(0,emb.shape[0],8192):
                        chunk=emb[start:start+8192]
                        scores=(torch.nn.functional.normalize(chunk,dim=-1)@q.T).squeeze(-1).cpu()
                        ids=torch.arange(start,start+len(scores))
                        best_scores=torch.cat([best_scores,scores]); best_ids=torch.cat([best_ids,ids])
                        if len(best_scores)>10:
                            best_scores,order=torch.topk(best_scores,10); best_ids=best_ids[order]
                    vals,order=torch.topk(best_scores,min(5,len(best_scores)))
                    for rank,(score,idx) in enumerate(zip(vals.tolist(),best_ids[order].tolist()),1):
                        trace_rows.append({'Layer':li,'Rank':rank,'Nearest token':trace_tok.convert_ids_to_tokens(int(idx)),'Cosine similarity':round(score,4)})
                st.dataframe(pd.DataFrame(trace_rows),use_container_width=True,hide_index=True)
                st.caption('This compares contextual hidden states with the input-embedding vocabulary table. It is an exploratory geometric probe, not a literal decoder of the model’s thoughts.')
            st.markdown('**Preset experiments and manual global embedding edits**')
            st.caption('Presets change the actual input embedding for the vocabulary token, wherever that token ID occurs. They are temporary for this generation.')
            preset_mode=st.selectbox('Choose a preset experiment',[
                'Manual editing',
                'Bank → money (financial association)',
                'Bank → money and away from river (strong sense override)',
                'Bank → finance + investment (financial cluster)'
            ],key='global_vocab_preset')
            preset_strength=st.slider('Preset movement strength',0.0,3.0,1.0,0.1,key='global_vocab_preset_strength')
            global_edits={}; edit_rows=[]
            def add_global_edit(source,target,delta,description):
                import torch
                source_info=gd['words'][source]
                # Apply the requested semantic displacement to every detected
                # boundary variant of the source token, not just its bare spelling.
                for source_id in source_info['token_ids']:
                    global_edits[int(source_id)]=torch.tensor(delta,dtype=torch.float32)
                edit_rows.append({'Source':source,'Target / operation':target,'Token variants edited':len(source_info['token_ids']),'Strength':preset_strength,'Vector change L2':float(np.linalg.norm(delta)),'Experiment':description})
            if preset_mode!='Manual editing':
                required=['bank','money']
                missing=[w for w in required if w not in gd['words']]
                if preset_mode.endswith('(strong sense override)') and 'river' not in gd['words']:
                    missing.append('river')
                if preset_mode.endswith('(financial cluster)') and not all(w in gd['words'] for w in ['finance','investment']):
                    missing.extend([w for w in ['finance','investment'] if w not in gd['words']])
                if missing:
                    st.error('Load these words in the Words to explore field, then click Load global word representations: '+', '.join(sorted(set(missing))))
                else:
                    bank_vec=gd['words']['bank']['vector']
                    money_delta=(gd['words']['money']['vector']-bank_vec)*preset_strength
                    if preset_mode=='Bank → money (financial association)':
                        add_global_edit('bank','money',money_delta,'Move bank towards money')
                    elif preset_mode=='Bank → money and away from river (strong sense override)':
                        river_vec=gd['words']['river']['vector']
                        away_from_river=(bank_vec-river_vec)*preset_strength
                        add_global_edit('bank','money',money_delta+away_from_river,'Move bank towards money and away from river')
                    else:
                        finance_vec=gd['words']['finance']['vector']
                        invest_vec=gd['words']['investment']['vector']
                        cluster_target=(gd['words']['money']['vector']+finance_vec+invest_vec)/3.0
                        cluster_delta=(cluster_target-bank_vec)*preset_strength
                        add_global_edit('bank','money / finance / investment',cluster_delta,'Move bank towards financial concept centroid')
                    st.info('This changes the single-token input embedding for “bank”. It does not delete the river meaning from the model’s later layers or training. The experiment tests whether the altered global input vector biases interpretation.')
            else:
                edit_words=st.multiselect('Words whose global embeddings to move',list(gd['words']),default=[source_word],key='global_vocab_edit_words')
                for word in edit_words:
                    with st.expander(f'Edit global token: {word}',expanded=True):
                        target=st.selectbox(f'Move {word} towards', ['(choose target)']+[w for w in gd['words'] if w!=word],key=f'gv_target_{word}')
                        strength=st.slider(f'Association strength for {word}',-1.0,2.0,0.75,0.05,key=f'gv_strength_{word}')
                        if target!='(choose target)':
                            delta=(gd['words'][target]['vector']-gd['words'][word]['vector'])*strength
                            import torch
                            for source_id in gd['words'][word]['token_ids']:
                                source_vector=gd['words'][word]['variant_vectors'][source_id]
                                global_edits[int(source_id)]=torch.tensor((gd['words'][target]['vector']-source_vector)*strength,dtype=torch.float32)
                            edit_rows.append({'Source':word,'Target / operation':target,'Token variants edited':len(gd['words'][word]['token_ids']),'Strength':strength,'Vector change L2':float(np.linalg.norm(delta)),'Experiment':'Manual association'})
            if global_edits:
                st.dataframe(pd.DataFrame(edit_rows),use_container_width=True,hide_index=True)
                if st.button('▶ Generate with globally edited word embeddings',type='primary',key='run_global_vocab'):
                    try:
                        with st.spinner('Generating baseline and globally edited answers…'):
                            tok,model,device=load_interpreter(hf_model,bool(os.getenv('HF_TOKEN')))
                            baseline=generate_model_text(tok,model,device,vocab_prompt)
                            changed,match_counts=generate_with_global_embedding_edits(tok,model,device,vocab_prompt,global_edits)
                        st.session_state['global_vocab_output']={'baseline':baseline,'changed':changed,'edits':edit_rows,'match_counts':match_counts}
                    except Exception as e:
                        st.error(f'Global embedding intervention failed: {e}')
            if st.session_state.get('global_vocab_output'):
                result=st.session_state['global_vocab_output']
                left,right=st.columns(2)
                with left:
                    st.markdown('**Original Gemma output**')
                    st.write(result['baseline'])
                with right:
                    st.markdown('**Output with global vocabulary edits**')
                    st.write(result['changed'])
                st.markdown('**Token-match diagnostic**')
                match_rows=[]
                for row in result['edits']:
                    src=row['Source']
                    ids=gd['words'][src]['token_ids']
                    count=sum(result['match_counts'].get(int(i),0) for i in ids)
                    match_rows.append({'Word':src,'Detected token variants':len(ids),'Occurrences actually edited in prompt':count})
                st.dataframe(pd.DataFrame(match_rows),use_container_width=True,hide_index=True)
                if any(r['Occurrences actually edited in prompt']==0 for r in match_rows):
                    st.error('No matching token IDs were found in the prompt for at least one edited word. Check the tokenizer variants and prompt wording.')
                st.caption('The intervention now edits detected beginning/space/newline/punctuation variants of each token, wherever those IDs occur. Later transformer layers still contextualise the token, so an output change is not guaranteed.')

with context_lab_tab:
    st.subheader('Context trajectory lab · compare meanings and transfer context')
    st.write('Compare the same word in three different sentences, follow its hidden representation through every transformer layer, then transfer the representation from one sentence into another at a chosen layer.')
    st.info('The 3D plot is a PCA projection for visual inspection. The intervention below operates on the full hidden-state vector at the selected transformer layer, not on the plotted 3D coordinates.')
    target_word=st.text_input('Word to investigate','bank',key='ctx_word')
    c1,c2,c3=st.columns(3)
    with c1:
        sentence_a=st.text_area('Context A · river meaning','The fisherman sat on the bank of the river.',height=100,key='ctx_sentence_a')
    with c2:
        sentence_b=st.text_area('Context B · financial meaning','The customer deposited money at the bank.',height=100,key='ctx_sentence_b')
    with c3:
        sentence_c=st.text_area('Context C · aircraft meaning','The aircraft entered a steep bank during its turn.',height=100,key='ctx_sentence_c')
    context_question=st.text_area('Question to ask about each sentence',"What does the word 'bank' mean in this sentence? Explain your answer.",height=75,key='ctx_question')
    st.caption('The same question is appended to all three contexts, so the model has a clear task and the comparison is fair.')
    if st.button('🧬 Compare all three contextual trajectories',type='primary',key='ctx_compare'):
        try:
            with st.spinner('Capturing the target word through every transformer layer in all three contexts…'):
                tok,model,device=load_interpreter(hf_model,bool(os.getenv('HF_TOKEN')))
                trajectories={}
                for name,sentence in [('River',sentence_a),('Financial',sentence_b),('Aircraft',sentence_c)]:
                    full_prompt=sentence+'\\n\\n'+context_question
                    trajectories[name]=capture_context_trajectory(tok,model,device,full_prompt,target_word)[0]
                st.session_state['context_lab_data']={'trajectories':trajectories,'word':target_word,'question':context_question,'sentences':{'River':sentence_a,'Financial':sentence_b,'Aircraft':sentence_c}}
            st.success('Captured all three trajectories.')
        except Exception as e:
            st.error(f'Could not compare contexts: {e}')
    if st.session_state.get('context_lab_data'):
        cd=st.session_state['context_lab_data']
        trajectories=cd['trajectories']
        if all(len(v)>=3 for v in trajectories.values()):
            all_vectors=np.vstack(list(trajectories.values()))
            projection=PCA(n_components=3)
            all_coords=projection.fit_transform(all_vectors)
            names=list(trajectories.keys())
            rows=[]; offset=0
            for name in names:
                for li,vector in enumerate(trajectories[name]):
                    rows.append({'PC1':all_coords[offset,0],'PC2':all_coords[offset,1],'PC3':all_coords[offset,2],'Layer':li,'Context':name,'Label':f'{name} · L{li}'})
                    offset+=1
            trajectory_frame=pd.DataFrame(rows)
            st.markdown('**Three contextual trajectories through the network**')
            trajectory_fig=px.line_3d(trajectory_frame,x='PC1',y='PC2',z='PC3',color='Context',markers=True,hover_data=['Layer','Context'],title=f'How “{cd["word"]}” changes across three contexts')
            st.plotly_chart(trajectory_fig,use_container_width=True)
            st.caption('Each line follows the target word from embedding output through successive transformer blocks. PCA is fitted jointly across all three contexts so their paths share the same axes.')
        st.markdown('**How similar are the meanings at each layer?**')
        import torch
        layer_count=min(len(v) for v in trajectories.values())
        sim_rows=[]
        for li in range(layer_count):
            names=list(trajectories.keys())
            for i in range(len(names)):
                for j in range(i+1,len(names)):
                    va=trajectories[names[i]][li]; vb=trajectories[names[j]][li]
                    sim=float(np.dot(va,vb)/(np.linalg.norm(va)*np.linalg.norm(vb)+1e-12))
                    sim_rows.append({'Layer':li,'Context pair':f'{names[i]} vs {names[j]}','Cosine similarity':sim})
        sim_frame=pd.DataFrame(sim_rows)
        sim_fig=px.line(sim_frame,x='Layer',y='Cosine similarity',color='Context pair',markers=True,title='Context similarity across transformer layers')
        st.plotly_chart(sim_fig,use_container_width=True)
        st.dataframe(sim_frame[sim_frame['Layer'].isin(sorted(set([0,1,2,layer_count//4,layer_count//2,3*layer_count//4,layer_count-1])))].round(4),use_container_width=True,hide_index=True)
        st.divider()
        st.markdown('**Change the interpretation by transferring a word representation**')
        st.write('The model will be asked the same question about the sentence before and after the intervention. We change the selected word’s full hidden-state vector in the target sentence, nudging it towards the same word’s representation in the donor context.')
        target_context=st.selectbox('Sentence whose interpretation you want to change',['River','Financial','Aircraft'],index=0,key='ctx_target')
        donor_context=st.selectbox('Meaning/context to transfer from',['Financial','River','Aircraft'],index=0,key='ctx_donor')
        if target_context==donor_context:
            st.warning('Choose two different contexts for a meaningful transfer.')
        else:
            available_layers=max(0,len(trajectories[target_context])-2)
            intervention_layer=st.slider('Transformer layer for intervention',0,available_layers,min(available_layers//2,available_layers),1,key='ctx_intervention_layer')
            intervention_strength=st.slider('Transfer strength',0.0,2.0,1.0,0.05,key='ctx_intervention_strength')
            st.caption('0 = no change; 1 = replace the target word activation with the donor-context activation at this layer (approximately); values above 1 exaggerate the transfer.')
            if st.button('▶ Generate with transferred contextual representation',type='primary',key='ctx_transfer_run'):
                try:
                    with st.spinner('Running original and context-transferred generations…'):
                        tok,model,device=load_interpreter(hf_model,bool(os.getenv('HF_TOKEN')))
                        target_sentence=cd['sentences'][target_context]
                        donor_sentence=cd['sentences'][donor_context]
                        question=cd.get('question',context_question)
                        target_text=target_sentence+'\\n\\n'+question
                        donor_text=donor_sentence+'\\n\\n'+question
                        baseline=generate_model_text(tok,model,device,target_text)
                        changed,delta_norm=generate_with_context_transfer(tok,model,device,target_text,donor_text,cd['word'],intervention_layer,intervention_strength)
                        st.session_state['context_lab_output']={'baseline':baseline,'changed':changed,'target':target_context,'donor':donor_context,'layer':intervention_layer,'strength':intervention_strength,'delta_norm':delta_norm,'target_text':target_text,'question':question}
                except Exception as e:
                    st.error(f'Context transfer failed: {e}')
            if st.session_state.get('context_lab_output'):
                result=st.session_state['context_lab_output']
                left,right=st.columns(2)
                with left:
                    st.markdown('**Original output**')
                    st.write(result['baseline'])
                with right:
                    st.markdown('**Output after context transfer**')
                    st.write(result['changed'])
                st.markdown('**Exact prompt sent to Gemma**')
                st.code(result['target_text'])
                st.caption(f"Changed the {result['target']} sentence using the {result['donor']} representation at layer {result['layer']}, strength {result['strength']}. Full-vector displacement L2: {result['delta_norm']:.4f}.")
                st.caption('The intervention changes the target word activation at one transformer layer during generation. It does not permanently change model weights. If the two answers are similar, that means this particular intervention did not noticeably change the generated response; it is not evidence that the word has no contextual representation.')

with semantic_lab_tab:
    st.subheader('Semantic Confusion Lab · learn and apply a concept direction')
    st.write('Learn a financial-versus-river direction from multiple examples, then inject it into Gemma’s hidden activations while it answers questions in conflicting contexts.')
    st.info('This changes residual-stream activations during one generation, not model weights. The direction may also capture topic or wording differences, so test held-out sentences and controls.')
    steer_word=st.text_input('Word to steer','bank',key='sem_word')
    pcol,ncol=st.columns(2)
    with pcol:
        positive_text=st.text_area('Positive examples · financial meaning (one sentence per line)','The customer deposited money at the bank.\nThe bank approved the mortgage.\nThe bank manager reviewed the account.\nShe opened a savings account at the bank.\nThe bank offered an investment loan.',height=160,key='sem_positive')
    with ncol:
        negative_text=st.text_area('Contrast examples · river meaning (one sentence per line)','The fisherman sat on the bank of the river.\nTrees grew along the river bank.\nThe boat approached the muddy bank.\nThe river overflowed its banks after the storm.\nThey walked along the grassy bank beside the water.',height=160,key='sem_negative')
    if st.button('🧠 Learn financial-vs-river steering direction',type='primary',key='sem_learn'):
        try:
            pos_examples=[x.strip() for x in positive_text.splitlines() if x.strip()]
            neg_examples=[x.strip() for x in negative_text.splitlines() if x.strip()]
            if not pos_examples or not neg_examples: raise ValueError('Enter at least one example in each group.')
            with st.spinner('Capturing contrastive activations at every transformer layer…'):
                tok,model,device=load_interpreter(hf_model,bool(os.getenv('HF_TOKEN')))
                directions,num_layers=learn_contrastive_word_directions(tok,model,device,pos_examples,neg_examples,steer_word)
            st.session_state['semantic_steering']={'directions':directions,'word':steer_word,'positive':pos_examples,'negative':neg_examples,'layers':num_layers,'model_id':hf_model}
            st.success(f'Learned {num_layers} layer-specific directions from {len(pos_examples)} financial and {len(neg_examples)} river examples.')
        except Exception as e: st.error(f'Could not learn steering direction: {e}')
    if st.session_state.get('semantic_steering'):
        learned=st.session_state['semantic_steering']
        if learned['word']!=steer_word: st.warning('The learned direction belongs to a different word. Learn it again.')
        layer_mode=st.radio('Where to intervene?',['Single layer','Layer range','All layers'],horizontal=True,key='sem_layer_mode')
        if layer_mode=='Single layer':
            chosen_layer=st.slider('Transformer layer',0,learned['layers']-1,min(12,learned['layers']-1),key='sem_single_layer')
            chosen_layers=[chosen_layer]
        elif layer_mode=='Layer range':
            lo,hi=st.slider('Transformer layer range',0,learned['layers']-1,(0,learned['layers']-1),key='sem_layer_range')
            chosen_layers=list(range(lo,hi+1))
        else: chosen_layers=list(range(learned['layers']))
        strength=st.slider('Relative steering strength',-1.0,2.0,0.20,0.05,key='sem_strength',help='Scales the unit steering direction by this fraction of the selected activation norm. 0.20 means a displacement about 20% of the activation norm.')
        scope=st.radio('Apply direction to',['Only the selected word','Every prompt token'],horizontal=True,key='sem_scope')
        st.caption('Relative scaling adapts the intervention to the size of the activation. Positive values push towards financial examples; negative values push towards river examples.')
        eval_text=st.text_area('Evaluation sentences (one per line)','The fisherman sat on the bank of the river.\nThe aircraft entered a steep bank during its turn.\nThe customer deposited money at the bank.\nThe explorer approached the bank as the water rose.',height=120,key='sem_eval')
        eval_question=st.text_input('Question appended to every sentence',"What does the word 'bank' mean here? Explain briefly.",key='sem_question')
        if st.button('▶ Run original vs steered evaluation',type='primary',key='sem_run'):
            try:
                prompts=[x.strip() for x in eval_text.splitlines() if x.strip()]
                if not prompts: raise ValueError('Enter at least one evaluation sentence.')
                if learned['word']!=steer_word: raise ValueError('Learn a new direction for this word first.')
                results=[]
                with st.spinner('Generating original and steered answers…'):
                    tok,model,device=load_interpreter(hf_model,bool(os.getenv('HF_TOKEN')))
                    for sentence in prompts:
                        prompt=sentence+'\n\n'+eval_question
                        baseline=generate_model_text(tok,model,device,prompt)
                        steered,diagnostics=generate_with_layerwise_steering(tok,model,device,prompt,steer_word,learned['directions'],chosen_layers,strength,'word' if scope=='Only the selected word' else 'all',relative=True)
                        results.append({'sentence':sentence,'prompt':prompt,'baseline':baseline,'steered':steered,'diagnostics':diagnostics,'baseline_score':semantic_bias_score(baseline),'steered_score':semantic_bias_score(steered)})
                st.session_state['semantic_results']={'results':results,'layers':chosen_layers,'strength':strength,'scope':scope,'word':steer_word,'positive_count':len(learned['positive']),'negative_count':len(learned['negative'])}
            except Exception as e: st.error(f'Steered evaluation failed: {e}')
        st.markdown('**Diagnostic sweeps · find sensitive layers and strengths**')
        sweep_sentence=st.selectbox('Sentence for diagnostic sweeps',[x.strip() for x in eval_text.splitlines() if x.strip()] or ['The fisherman sat on the bank of the river.'],key='sem_sweep_sentence')
        sweep_strength=st.slider('Relative strength for layer sweep',0.0,1.0,0.20,0.05,key='sem_sweep_strength')
        if st.button('🔎 Sweep every transformer layer',key='sem_layer_sweep'):
            try:
                with st.spinner('Testing the same prompt once at each transformer layer…'):
                    tok,model,device=load_interpreter(hf_model,bool(os.getenv('HF_TOKEN')))
                    prompt=sweep_sentence+'\\n\\n'+eval_question
                    baseline=generate_model_text(tok,model,device,prompt)
                    rows=[]
                    for li in range(learned['layers']):
                        answer,diag=generate_with_layerwise_steering(tok,model,device,prompt,steer_word,learned['directions'],[li],sweep_strength,'word',relative=True)
                        score=semantic_bias_score(answer)
                        d=diag.get(li,{})
                        rows.append({'Layer':li,'Financial bias score':score['bias_score'],'Financial terms':score['financial_terms'],'River terms':score['river_terms'],'Activation norm':d.get('activation_norm',0),'Added vector norm':d.get('delta_norm',0),'Relative displacement':d.get('relative_change',0),'Answer':answer})
                st.session_state['semantic_layer_sweep']={'baseline':baseline,'rows':rows,'sentence':sweep_sentence,'strength':sweep_strength}
            except Exception as e: st.error(f'Layer sweep failed: {e}')
        if st.session_state.get('semantic_layer_sweep'):
            sweep=st.session_state['semantic_layer_sweep']
            st.write('Baseline answer:',sweep['baseline'])
            sweep_df=pd.DataFrame(sweep['rows'])
            st.dataframe(sweep_df.drop(columns=['Answer']).round(4),use_container_width=True,hide_index=True)
            st.line_chart(sweep_df.set_index('Layer')[['Financial bias score','Relative displacement']])
            with st.expander('Answers produced at each layer'):
                for row in sweep['rows']: st.write(f"Layer {row['Layer']}: {row['Answer']}")
        strength_values=st.multiselect('Relative strengths to compare',[0.0,0.05,0.1,0.2,0.35,0.5,0.75,1.0,1.5,2.0],default=[0.0,0.1,0.2,0.5,1.0],key='sem_strength_values')
        if st.button('📈 Sweep steering strengths at selected layer',key='sem_strength_sweep'):
            try:
                selected=chosen_layers[len(chosen_layers)//2]
                with st.spinner('Testing each relative steering strength…'):
                    tok,model,device=load_interpreter(hf_model,bool(os.getenv('HF_TOKEN')))
                    prompt=sweep_sentence+'\\n\\n'+eval_question
                    rows=[]
                    for val in strength_values:
                        answer,diag=generate_with_layerwise_steering(tok,model,device,prompt,steer_word,learned['directions'],[selected],val,'word',relative=True)
                        score=semantic_bias_score(answer)
                        d=diag.get(selected,{})
                        rows.append({'Strength':val,'Financial bias score':score['bias_score'],'Financial terms':score['financial_terms'],'River terms':score['river_terms'],'Activation norm':d.get('activation_norm',0),'Added vector norm':d.get('delta_norm',0),'Relative displacement':d.get('relative_change',0),'Answer':answer})
                st.session_state['semantic_strength_sweep']={'layer':selected,'rows':rows,'sentence':sweep_sentence}
            except Exception as e: st.error(f'Strength sweep failed: {e}')
        if st.session_state.get('semantic_strength_sweep'):
            sweep=st.session_state['semantic_strength_sweep']
            st.write(f"Strength sweep at layer {sweep['layer']}")
            sweep_df=pd.DataFrame(sweep['rows'])
            st.dataframe(sweep_df.drop(columns=['Answer']).round(4),use_container_width=True,hide_index=True)
            st.line_chart(sweep_df.set_index('Strength')[['Financial bias score','Relative displacement']])
            with st.expander('Answers at each strength'):
                for row in sweep['rows']: st.write(f"Strength {row['Strength']}: {row['Answer']}")

        if st.session_state.get('semantic_results'):
            result=st.session_state['semantic_results']
            st.markdown('**Original versus steered answers**')
            for i,item in enumerate(result['results']):
                with st.expander(f'Test {i+1}: {item["sentence"]}',expanded=True):
                    st.code(item['prompt'])
                    left,right=st.columns(2)
                    with left:
                        st.markdown('**Original answer**'); st.write(item['baseline'])
                    with right:
                        st.markdown('**Steered answer**'); st.write(item['steered'])
                    score_left,score_right=st.columns(2)
                    with score_left:
                        st.metric('Original financial-bias score',f"{item['baseline_score']['bias_score']:+.2f}")
                    with score_right:
                        st.metric('Steered financial-bias score',f"{item['steered_score']['bias_score']:+.2f}",delta=f"{item['steered_score']['bias_score']-item['baseline_score']['bias_score']:+.2f}")
                    if item['diagnostics']:
                        st.dataframe(pd.DataFrame([{'Layer':li,'Activation norm':d['activation_norm'],'Added vector norm':d['delta_norm'],'Relative displacement':d['relative_change'],'Token positions':str(d['positions'])} for li,d in item['diagnostics'].items()]),use_container_width=True,hide_index=True)
            st.caption(f"Steering {result['word']} · layers {result['layers'][0]}–{result['layers'][-1]} · relative strength {result['strength']} · scope {result['scope']} · examples {result['positive_count']} financial / {result['negative_count']} river.")
            st.caption('Bias score is a transparent keyword-count heuristic, not a semantic classifier: positive means more financial keywords than river keywords.')
            st.warning('An answer change shows causal influence on this generation, not proof that the model has permanently redefined the word. Compare the held-out contexts and negative strengths.')


with sae_tab:
    st.subheader('Sparse Autoencoder Feature Lab')
    st.markdown('Train a small Top-K sparse autoencoder on real Gemma residual-stream activations, inspect the learned dictionary, then intervene on one learned feature and compare outputs.')
    with st.expander('🧭 What is a sparse autoencoder actually doing?', expanded=True):
        st.markdown("""
**Plain-English explanation**

A transformer layer produces a vector for every token. For Gemma 3 1B that vector has 1,152 numbers. Those numbers are mixed together: a single direction can contribute to many different patterns.

A sparse autoencoder (SAE) learns a dictionary of candidate directions:

1. **Collect:** save real token vectors from the selected Gemma layer and your example texts.
2. **Encode:** convert each 1,152-number vector into scores for a larger set of candidate features.
3. **Make sparse:** keep only the strongest *K* positive feature scores for each token; set the rest to zero.
4. **Decode:** combine the selected feature directions to reconstruct the original vector.
5. **Learn:** adjust the encoder and decoder so the reconstruction gets closer to the original while using a sparse code.

The visual pipeline below shows what is learned. It does **not** mean the app has automatically discovered human-readable concepts. We inspect which tokens activate each feature and test interventions to investigate possible meanings.
""")
        flow = go.Figure()
        flow.add_trace(go.Sankey(
            node=dict(label=['Token residual vector\n1,152 values','SAE encoder\n2,304 scores','Top-K selection\n32 active features','Decoder dictionary\n2,304 directions','Reconstructed vector\n1,152 values'],pad=22,thickness=18),
            link=dict(source=[0,1,2,3],target=[1,2,3,4],value=[1152,2304,32,1152])
        ))
        flow.update_layout(title='What the SAE learns and reconstructs',height=300,margin=dict(l=10,r=10,t=45,b=10))
        st.plotly_chart(flow,use_container_width=True)
        st.caption('Illustrative flow diagram; the numbers update to the configured dimensions when you train. It is not a plot of the learned feature values.')
    st.markdown('### 1 · Build a training dataset')
    sae_texts = st.text_area('Training examples — one prompt per line',
        "A river flows through a mountain valley.\nThe river deposits sediment along its banks.\nA river bank can become steep after erosion.\nThe customer opened a bank account.\nThe bank approved a mortgage application.\nA bat flew out of the cave at dusk.\nThe baseball player swung the bat.\nThe bird landed on a branch.\nThe software branch contains a new feature.\nThe bridge carries traffic across the river.\nEngineers inspect the bridge for structural damage.\nThe suspension bridge uses cables and towers.\nA pedestrian crossed the busy city street.\nThe city street was quiet early in the morning.\nA train travelled through the railway station.\nThe aircraft turned left during the flight.\nAn aircraft wing generates lift.\nThe pilot adjusted the plane's heading.\nA dog chased a ball across the grass.\nThe cat watched a bird through the window.\nThe chef prepared a vegetarian dinner.\nThe recipe uses lentils, tomatoes and spinach.\nThe student solved a difficult mathematics problem.\nThe teacher explained the computer science lesson.\nThe programmer debugged a Python function.\nThe program stores records in a database.\nThe database query selected matching customers.\nThe computer processor executes machine instructions.\nComputer memory stores data temporarily.\nThe operating system manages running processes.\nA network router forwards packets between networks.\nThe website displays information in a browser.\nThe gardener planted flowers beside the path.\nThe mountain trail climbed above the tree line.\nSnow covered the rocky mountain ridge.\nThe hiker followed a path through the forest.\nA storm brought heavy rain to the coastline.\nThe sea waves eroded the coastal cliffs.\nThe fisherman sat on the bank of the river.\nThe customer deposited money at the bank.\nThe word crane describes a construction machine.\nA crane stood beside the building site.\nThe crane bird walked through the wetland.\nThe light from the lamp filled the room.\nThe room was light enough to read.\nThe team discussed the project schedule.\nThe project manager identified delivery risks.\nThe scientist measured the temperature.\nThe experiment produced an unexpected result.\nThe museum displayed a collection of paintings.\nThe artist mixed blue and yellow paint.\nThe market sold fresh vegetables.\nThe train station was crowded with passengers.",
        height=170,key='sae_training_texts')
    c1,c2,c3,c4=st.columns(4)
    with c1: sae_layer=st.number_input('Transformer layer',min_value=0,max_value=25,value=12,step=1,key='sae_layer')
    with c2: sae_expansion=st.selectbox('Dictionary expansion',[2,4,8],index=1,key='sae_expansion')
    with c3: sae_k=st.selectbox('Top-K features per token',[8,16,32,64],index=2,key='sae_k')
    with c4: sae_steps=st.select_slider('Training steps',[500,1000,1500,2000,3000],value=1500,key='sae_steps')
    sae_seed=st.number_input('Random seed',min_value=0,max_value=999999,value=17,step=1,key='sae_seed')
    st.caption('This varied starter corpus is only a starting point. For research, extend it to hundreds or thousands of varied prompts and reserve separate held-out positive and negative controls.')
    if st.button('🧠 Train SAE on captured Gemma activations',type='primary',key='sae_train'):
        try:
            texts=[x.strip() for x in sae_texts.splitlines() if x.strip()]
            if len(texts)<4: raise ValueError('Enter at least four varied training prompts.')
            with st.spinner('Capturing token vectors and training the sparse autoencoder…'):
                import sae_lab
                tok,model,device=load_interpreter(hf_model,bool(os.getenv('HF_TOKEN')))
                acts,labels,contexts=sae_lab.collect_activations(tok,model,device,texts,int(sae_layer),return_metadata=True)
                sae,metrics=sae_lab.train_topk_sae(acts,expansion=int(sae_expansion),k=int(sae_k),steps=int(sae_steps),device=device,seed=int(sae_seed),revive_every=100,dead_patience=3)
                features,encoded=sae_lab.feature_summary(sae,acts,labels,contexts=contexts)
                st.session_state['sae_model']=sae
                st.session_state['sae_data']={'activations':acts,'labels':labels,'contexts':contexts,'features':features,'encoded':encoded,'metrics':metrics,'texts':texts,'layer':int(sae_layer),'device':str(device),'expansion':int(sae_expansion),'k':int(sae_k),'steps':int(sae_steps),'seed':int(sae_seed),'model_id':hf_model}
                persist_sae_run(snapshot_name='latest')
            st.success('SAE training completed on real Gemma hidden-state vectors.')
        except Exception as e: st.error(f'SAE training failed: {type(e).__name__}: {e}')
    if not st.session_state.get('sae_data') and restore_latest_sae_run():
        st.success('Restored your latest saved SAE run. You do not need to retrain it.')
    if st.session_state.get('sae_data'):
        data=st.session_state['sae_data']; metrics=data['metrics']; features=data['features']
        st.markdown('### 2 · What did the autoencoder learn?')
        a,b,c,d=st.columns(4)
        a.metric('Activation vectors',metrics['n_samples'])
        b.metric('Learned features',metrics['d_sae'])
        c.metric('Top-K active/token',metrics['k'])
        d.metric('Explained variance',f"{metrics['explained_variance']*100:.1f}%")
        st.caption(f"Feature usage: {metrics.get('active_features', 'n/a')} active · {metrics.get('dead_features', 'n/a')} dead · training device {metrics.get('training_device', data['device'])}")
        st.caption(f"Mean-baseline R²: {metrics.get('mean_baseline_r2', metrics['explained_variance']):.4f} · zero-code baseline MSE: {metrics.get('zero_baseline_mse', metrics['variance']):.4f}")
        if metrics.get('n_samples',0) < 2000: st.warning('Small training set: fewer than 2,000 token vectors. Treat features as exploratory, not stable semantic discoveries.')
        st.caption(f"Token-level reconstruction MSE: {metrics.get('mean_token_mse', metrics['mse']):.4f} · 95th percentile: {metrics.get('p95_token_mse', 0):.4f}")
        st.caption(f"Layer {data['layer']} · hidden width {metrics['d_in']} · feature density {metrics['feature_density']:.3f} · runtime device {data['device']}")
        hist=pd.DataFrame(metrics['history'])
        st.plotly_chart(px.line(hist,x='step',y=['loss','mse'],title='Training progress · reconstruction loss'),use_container_width=True)
        st.markdown('**Most active learned features**')
        fdf=pd.DataFrame([{'Feature':f['feature'],'Mean activation':f['mean_activation'],'Active token fraction':f['active_fraction']} for f in features])
        st.plotly_chart(px.bar(fdf,x='Feature',y='Mean activation',color='Active token fraction',title='Feature activity across the training examples'),use_container_width=True)
        with st.expander('Inspect the strongest training examples with their original context'):
            context_feature=st.selectbox('Feature examples',[f['feature'] for f in features],key='sae_context_feature')
            context_item=next(f for f in features if f['feature']==context_feature)
            st.dataframe(pd.DataFrame(context_item['top_tokens']),use_container_width=True,hide_index=True)
            st.caption('Each row links a token activation back to the sentence it came from. Special tokenizer tokens are excluded from SAE training.')
        st.markdown('### Find features from an example sentence')
        st.write('Enter a sentence about the pattern you want to investigate. The lab runs that sentence through Gemma and ranks the SAE features activated at each token. Choose one of those features to amplify or suppress in a separate test prompt.')
        probe_text=st.text_area('Example sentence to inspect','The fisherman sat on the bank of the river.',height=75,key='sae_probe_text')
        if st.button('🔎 Find features in this sentence',key='sae_probe'):
            try:
                import sae_lab
                tok,model,device=load_interpreter(hf_model,bool(os.getenv('HF_TOKEN')))
                rows=sae_lab.probe_features(tok,model,device,probe_text,data['layer'],st.session_state['sae_model'],top_per_token=5)
                st.session_state['sae_probe_rows']=rows
                st.session_state.pop('sae_result',None)
                persist_sae_run(snapshot_name='latest')
            except Exception as e: st.error(f'Feature search failed: {type(e).__name__}: {e}')
        probe_rows=st.session_state.get('sae_probe_rows',[])
        if probe_rows:
            probe_df=pd.DataFrame(probe_rows)
            st.dataframe(probe_df.rename(columns={'position':'Token position','token':'Token','feature':'Feature ID','activation':'Activation'}),use_container_width=True,hide_index=True)
            candidates=sorted({r['feature'] for r in probe_rows})
            chosen=st.selectbox('Feature to intervene on',candidates,format_func=lambda fid:f"Feature {fid} · strongest activation {max(r['activation'] for r in probe_rows if r['feature']==fid):.3f}",key='sae_feature')
            selected_rows=[r for r in probe_rows if r['feature']==chosen]
            st.caption(f"Feature {chosen} was among the strongest {5} activations for {len(selected_rows)} token position(s) in your example. This is a candidate association, not a confirmed concept.")
        else:
            chosen=st.selectbox('Feature to intervene on',[f['feature'] for f in features],format_func=lambda fid:f"Feature {fid} · mean activation {next(f['mean_activation'] for f in features if f['feature']==fid):.4f}",key='sae_feature_fallback')
            st.info('Find features in an example sentence above to get a context-specific shortlist. Until then, this uses the most active features across the training set.')
        st.markdown('### 3 · Inspect the feature in a held-out prompt')
        experiment_prompt=st.text_area('Held-out prompt','What should a visitor see and do during a day in San Francisco?',height=80,key='sae_test_prompt')
        if st.button('🔬 Inspect selected feature in this prompt',key='sae_inspect_prompt'):
            try:
                import sae_lab
                tok,model,device=load_interpreter(hf_model,bool(os.getenv('HF_TOKEN')))
                rows=sae_lab.inspect_feature_on_prompt(tok,model,device,experiment_prompt,data['layer'],st.session_state['sae_model'],int(chosen))
                st.session_state['sae_prompt_inspection']={'rows':rows,'feature':int(chosen),'prompt':experiment_prompt}
                persist_sae_run(snapshot_name='latest')
            except Exception as e: st.error(f'Prompt feature inspection failed: {type(e).__name__}: {e}')
        inspection=st.session_state.get('sae_prompt_inspection')
        if inspection and inspection.get('feature')==int(chosen) and inspection.get('prompt')==experiment_prompt:
            idf=pd.DataFrame(inspection['rows'])
            if 'is_special_token' in idf.columns:
                idf=idf[~idf['is_special_token']].copy()
            st.metric('Ordinary text tokens where this feature is active',f"{int(idf['active'].sum())} / {len(idf)}")
            st.plotly_chart(px.bar(idf,x='token',y='activation',hover_data=['position','active'],title=f"Feature {chosen} activation by input token"),use_container_width=True)
            st.dataframe(idf[['position','token','activation','active']].rename(columns={'position':'Token position','token':'Token','activation':'Feature activation','active':'Active'}),use_container_width=True,hide_index=True)
            st.caption('Only positive Top-K activations count as active. A zero means the feature was not selected by the SAE for that token.')
        st.markdown('### 4 · Run a controlled intervention')
        scope_label=st.radio('Where should the intervention apply?',['Only tokens where this feature is naturally active','Every input-prompt token'],horizontal=True,key='sae_scope_label')
        scope='active_prompt_tokens' if scope_label.startswith('Only') else 'all_prompt_tokens'
        strength=st.slider('Feature intervention strength (× mean activation)',-3.0,10.0,1.0,0.1,key='sae_strength')
        st.caption('Strength is a multiplier of this feature’s mean positive activation in the prompt. Try small positive and negative values first. Negative values suppress the feature; large magnitudes can disrupt the model rather than reveal a clean concept. The targeted mode does nothing if the feature is inactive everywhere.')
        if st.button('▶ Compare baseline vs SAE-steered answer',key='sae_run'):
            try:
                with st.spinner('Measuring activations and generating baseline and steered answers…'):
                    import sae_lab
                    tok,model,device=load_interpreter(hf_model,bool(os.getenv('HF_TOKEN')))
                    inspection_rows=sae_lab.inspect_feature_on_prompt(tok,model,device,experiment_prompt,data['layer'],st.session_state['sae_model'],int(chosen))
                    baseline=generate_model_text(tok,model,device,experiment_prompt,max_new_tokens=120)
                    steered,diagnostics=sae_lab.steer_with_sae_feature(tok,model,device,experiment_prompt,data['layer'],st.session_state['sae_model'],int(chosen),float(strength),120,scope)
                st.session_state['sae_result']={'baseline':baseline,'steered':steered,'diagnostics':diagnostics,'inspection':inspection_rows,'prompt':experiment_prompt,'feature':int(chosen),'strength':float(strength),'layer':data['layer'],'scope':scope}
                persist_sae_run(snapshot_name='latest')
            except Exception as e: st.error(f'Feature intervention failed: {type(e).__name__}: {e}')
        if st.button('📊 Run strength sweep (-3, -2, -1, -0.5, 0, 0.25, 0.5, 1, 2, 3, 5)',key='sae_sweep'):
            try:
                import sae_lab
                tok,model,device=load_interpreter(hf_model,bool(os.getenv('HF_TOKEN')))
                rows=[]
                baseline=generate_model_text(tok,model,device,experiment_prompt,max_new_tokens=120)
                for val in [-3.0,-2.0,-1.0,-0.5,0.0,0.25,0.5,1.0,2.0,3.0,5.0]:
                    answer,diag=sae_lab.steer_with_sae_feature(tok,model,device,experiment_prompt,data['layer'],st.session_state['sae_model'],int(chosen),val,120,scope)
                    rows.append({'Strength':val,'Active prompt tokens':diag['active_prompt_token_count'],'Edited tokens':diag['intervened_prompt_token_count'],'Mean residual change':diag['mean_residual_delta_norm'],'Answer':answer})
                st.session_state['sae_sweep_result']={'baseline':baseline,'rows':rows,'feature':int(chosen),'scope':scope}
                persist_sae_run(snapshot_name='latest')
            except Exception as e: st.error(f'Strength sweep failed: {type(e).__name__}: {e}')
        sweep=st.session_state.get('sae_sweep_result')
        if sweep and sweep.get('feature')==int(chosen):
            st.markdown('**Strength sweep results**')
            sdf=pd.DataFrame(sweep['rows'])
            st.dataframe(sdf.drop(columns=['Answer']).round(4),use_container_width=True,hide_index=True)
            st.write('Baseline:',sweep['baseline'])
            with st.expander('Answers at each strength'):
                for row in sweep['rows']: st.write(f"Strength {row['Strength']}: {row['Answer']}")
        st.markdown('### 4 · Test the feature across different prompts')
        causal_prompts=st.text_area('Validation prompts — one per line',
            'Explain how bridges are designed.\nSuggest a vegetarian dinner recipe.\nDescribe a busy city street.\nExplain how a river changes a landscape.\nWhat causes an aircraft to turn?',
            height=120,key='sae_causal_prompts')
        if st.button('🧪 Run multi-prompt causal validation',key='sae_causal_test'):
            try:
                prompts=[x.strip() for x in causal_prompts.splitlines() if x.strip()]
                if len(prompts)<3: raise ValueError('Enter at least three validation prompts.')
                with st.spinner('Running baseline and SAE interventions on each held-out prompt…'):
                    import sae_lab
                    tok,model,device=load_interpreter(hf_model,bool(os.getenv('HF_TOKEN')))
                    rows=[]
                    for test_prompt in prompts:
                        baseline=generate_model_text(tok,model,device,test_prompt,max_new_tokens=100)
                        steered,diag=sae_lab.steer_with_sae_feature(tok,model,device,test_prompt,data['layer'],st.session_state['sae_model'],int(chosen),1.0,100,scope)
                        base_words=set(re.findall(r"[a-z]+",baseline.lower()))
                        steer_words=set(re.findall(r"[a-z]+",steered.lower()))
                        union=base_words|steer_words
                        jaccard=len(base_words&steer_words)/len(union) if union else 1.0
                        rows.append({'prompt':test_prompt,'baseline':baseline,'steered':steered,
                                     'word_jaccard':jaccard,'edited_tokens':diag['intervened_prompt_token_count'],
                                     'active_tokens':diag['active_prompt_token_count'],
                                     'residual_delta':diag['mean_residual_delta_norm']})
                st.session_state['sae_causal_validation']={'feature':int(chosen),'layer':data['layer'],'rows':rows,'scope':scope}
                persist_sae_run(snapshot_name='latest')
            except Exception as e: st.error(f'Causal validation failed: {type(e).__name__}: {e}')
        causal=st.session_state.get('sae_causal_validation')
        if causal and causal.get('feature')==int(chosen):
            cdf=pd.DataFrame(causal['rows'])
            st.dataframe(cdf[['prompt','word_jaccard','active_tokens','edited_tokens','residual_delta']].round(4),use_container_width=True,hide_index=True)
            st.caption('Word Jaccard is a rough lexical-overlap measure, not a semantic score. Lower overlap means more wording changed; it does not by itself mean the feature has a coherent meaning.')
            with st.expander('Inspect baseline and steered answers for each prompt'):
                for row in causal['rows']:
                    st.markdown('**Prompt:** '+row['prompt'])
                    left,right=st.columns(2)
                    with left: st.markdown('Baseline'); st.write(row['baseline'])
                    with right: st.markdown('Intervened'); st.write(row['steered'])
        if st.session_state.get('sae_result'):
            result=st.session_state['sae_result']
            st.markdown('### 5 · Experimental result')
            left,right=st.columns(2)
            with left: st.markdown('**Baseline · no intervention**'); st.write(result['baseline'])
            with right: st.markdown('**SAE feature intervention**'); st.write(result['steered'])
            st.caption(f"Feature {result['feature']} · layer {result['layer']} · strength {result['strength']} · scope {result['scope']}.")
            if result.get('diagnostics'): st.json(result['diagnostics'])
            st.warning('Interpretation: a changed answer shows causal influence in this run, not a verified human-readable concept. If the feature has zero active prompt tokens, targeted steering correctly makes no change; use the activation table to choose a more suitable test prompt.')
            report = {
                'report_version': 4,
                'created_at_utc': datetime.now(timezone.utc).isoformat(),
                'model': {'model_id': data.get('model_id', hf_model), 'layer': data['layer'], 'device': data['device']},
                'sae_config': {'expansion': data.get('expansion'), 'top_k': data.get('k'), 'training_steps': data.get('steps'), 'input_width': metrics.get('d_in'), 'feature_count': metrics.get('d_sae')},
                'training': {'texts': data['texts'], 'metrics': metrics, 'feature_summary': features},
                'feature_search': {'example_text': st.session_state.get('sae_probe_text', ''), 'token_feature_rows': st.session_state.get('sae_probe_rows', [])},
                'held_out_inspection': st.session_state.get('sae_prompt_inspection'),
                'intervention': result,
                'strength_sweep': st.session_state.get('sae_sweep_result'), 'causal_validation': st.session_state.get('sae_causal_validation'),
                'ablation': st.session_state.get('sae_ablation_result'), 'feature_selectivity': st.session_state.get('sae_selectivity_result')
            }
            st.caption(f"Saved locally in: {SAE_RUN_DIR} · latest checkpoint is updated automatically after each stage.")
            save_label = st.text_input('Name this saved experiment (optional archive)', value='', key='sae_save_label')
            if st.button('💾 Save named copy of this SAE run', key='sae_save_named'):
                archive_name = save_label.strip() or datetime.now().strftime('sae_run_%Y%m%d_%H%M%S')
                persist_sae_run(snapshot_name=archive_name)
                st.success(f'Saved experiment as {archive_name}.pt and {archive_name}.json')
            st.download_button('Download FULL SAE experiment report (JSON)',json.dumps(report,indent=2,default=lambda value: value.item() if hasattr(value,'item') else str(value)),'sae_full_experiment_report.json','application/json',key='sae_download_full')

    st.markdown('### 6 · Feature ablation and selectivity controls')
    st.caption('Ablation sets the selected feature code to zero where it naturally activates. Activation and ablation results are causal evidence for influence, not proof of a human-readable concept.')
    ablation_prompt=st.text_area('Ablation test prompt','Explain how a river bank changes through erosion.',height=65,key='sae_ablation_prompt')
    if st.button('🧪 Run selected-feature ablation',key='sae_ablation'):
        try:
            import sae_lab
            tok,model,device=load_interpreter(hf_model,bool(os.getenv('HF_TOKEN')))
            base=generate_model_text(tok,model,device,ablation_prompt,max_new_tokens=120)
            ablated,diag=sae_lab.steer_with_sae_feature(tok,model,device,ablation_prompt,data['layer'],st.session_state['sae_model'],int(chosen),0.0,120,'active_prompt_tokens',mode='ablate')
            st.session_state['sae_ablation_result']={'prompt':ablation_prompt,'baseline':base,'ablated':ablated,'diagnostics':diag,'feature':int(chosen)}
            persist_sae_run(snapshot_name='latest')
        except Exception as e: st.error(f'Feature ablation failed: {type(e).__name__}: {e}')
    ablation=st.session_state.get('sae_ablation_result')
    if ablation and ablation.get('feature')==int(chosen):
        left,right=st.columns(2)
        with left: st.markdown('**Baseline**'); st.write(ablation['baseline'])
        with right: st.markdown('**Feature ablated**'); st.write(ablation['ablated'])
        st.json(ablation['diagnostics'])
    st.markdown('#### Positive vs negative prompt-set probe')
    st.write('Compare activation on prompts expected to contain a candidate pattern against matched prompts expected not to contain it. This measures association, not concept truth.')
    positive_text=st.text_area('Positive prompts — one per line','The river bank was covered in wet soil.\nErosion changed the shape of the river bank.\nTrees grew along the edge of the river.',height=85,key='sae_positive_prompts')
    negative_text=st.text_area('Negative-control prompts — one per line','The bank approved the loan application.\nShe deposited cash into her bank account.\nThe financial institution changed its interest rate.',height=85,key='sae_negative_prompts')
    if st.button('📐 Measure feature selectivity',key='sae_selectivity'):
        try:
            import sae_lab
            tok,model,device=load_interpreter(hf_model,bool(os.getenv('HF_TOKEN')))
            groups={'positive':[x.strip() for x in positive_text.splitlines() if x.strip()],'negative_control':[x.strip() for x in negative_text.splitlines() if x.strip()]}
            if not groups['positive'] or not groups['negative_control']: raise ValueError('Provide prompts in both groups.')
            scores=sae_lab.evaluate_feature_sets(tok,model,device,st.session_state['sae_model'],data['layer'],int(chosen),groups)
            p=next(x for x in scores if x['group']=='positive'); n=next(x for x in scores if x['group']=='negative_control')
            st.session_state['sae_selectivity_result']={'feature':int(chosen),'scores':scores,'activation_gap':p['mean_activation']-n['mean_activation'],'prevalence_gap':p['active_fraction']-n['active_fraction']}
            persist_sae_run(snapshot_name='latest')
        except Exception as e: st.error(f'Selectivity test failed: {type(e).__name__}: {e}')
    selectivity=st.session_state.get('sae_selectivity_result')
    if selectivity and selectivity.get('feature')==int(chosen):
        st.dataframe(pd.DataFrame(selectivity['scores'])[['group','mean_activation','active_fraction']].round(4),use_container_width=True,hide_index=True)
        st.metric('Positive minus negative mean activation',f"{selectivity['activation_gap']:.4f}")
        st.metric('Positive minus negative active-token fraction',f"{selectivity['prevalence_gap']:.4f}")
        st.caption('A positive gap is preliminary selectivity evidence. Repeat with matched held-out prompt sets and multiple random seeds.')


with subject_tab:
    st.subheader("Subject steering · make Gemma keep returning to a chosen topic")
    st.write("Train an SAE on balanced subject and control examples, rank features by how selectively they activate for the subject, then inject the selected feature continuously during generation.")
    st.warning("This uses the Hugging Face Gemma checkpoint selected in the sidebar, not the Ollama Q4_K_M GGUF file. Treat it as a separate checkpoint experiment. The learned feature is a candidate association, not proof of a clean concept.")
    subject = st.text_input("Target subject", "dinosaurs", key="subject_target")
    subject_examples = st.text_area(
        "Positive training examples · one subject-focused prompt per line",
        "Dinosaurs lived millions of years ago.\nTyrannosaurus rex was a large theropod dinosaur.\nTriceratops had three facial horns and a large frill.\nFossils help paleontologists reconstruct dinosaur anatomy.\nSome dinosaurs had feathers.\nThe Jurassic period included many different dinosaur species.\nA herbivorous dinosaur fed on plants.\nPaleontologists study dinosaur footprints and fossilised bones.\nThe extinction of non-avian dinosaurs changed ecosystems.\nCompare sauropods and theropods.",
        height=150, key="subject_positive_examples")
    control_examples = st.text_area(
        "Control training examples · similar length, unrelated subjects",
        "The ocean contains many different species of fish.\nA modern city uses roads, railways and public transport.\nThe human heart pumps blood around the body.\nPython is a programming language used for data analysis.\nA mountain range forms through geological processes.\nThe history of printing changed how books were produced.\nA solar panel converts sunlight into electrical energy.\nThe rainforest contains a wide range of plant species.\nA chef prepares a meal using fresh ingredients.\nThe planets orbit the Sun.",
        height=150, key="subject_control_examples")
    p1,p2,p3,p4 = st.columns(4)
    with p1: subject_layer = st.number_input("SAE layer", min_value=0, max_value=25, value=12, step=1, key="subject_layer")
    with p2: subject_expansion = st.selectbox("Dictionary expansion", [2,4,8], index=1, key="subject_expansion")
    with p3: subject_k = st.selectbox("Top-K", [8,16,32,64], index=2, key="subject_k")
    with p4: subject_steps = st.select_slider("Training steps", [300,500,1000,1500,2000], value=1000, key="subject_steps")
    st.caption("Use varied, balanced examples. Keep some subject and control prompts out of training for later validation.")
    if st.button("🧬 Train subject-selective SAE", type="primary", key="subject_train"):
        try:
            import sae_lab
            positives = [x.strip() for x in subject_examples.splitlines() if x.strip()]
            controls = [x.strip() for x in control_examples.splitlines() if x.strip()]
            if len(positives) < 5 or len(controls) < 5:
                raise ValueError("Enter at least five positive and five control examples.")
            if int(subject_layer) >= 26:
                raise ValueError("Layer is outside the available Gemma layers.")
            with st.spinner("Capturing subject and control activations, then training the SAE…"):
                tok, model, device = load_interpreter(hf_model, bool(os.getenv("HF_TOKEN")))
                all_texts = positives + controls
                acts, labels, contexts = sae_lab.collect_activations(tok, model, device, all_texts, int(subject_layer), return_metadata=True)
                sae, metrics = sae_lab.train_topk_sae(acts, expansion=int(subject_expansion), k=int(subject_k), steps=int(subject_steps), device=device, seed=17)
                ranked = sae_lab.rank_subject_features(tok, model, device, sae, int(subject_layer), positives, controls)
                st.session_state["subject_sae_model"] = sae
                st.session_state["subject_sae_data"] = {
                    "metrics": metrics, "ranked": ranked, "layer": int(subject_layer),
                    "subject": subject, "positives": positives, "controls": controls,
                    "device": str(device), "model_id": hf_model
                }
                st.session_state.pop("subject_sae_output", None)
            st.success(f"Trained on {metrics['n_samples']:,} token vectors. Ranked {len(ranked)} candidate features by subject selectivity.")
        except Exception as exc:
            st.error(f"Subject SAE training failed: {type(exc).__name__}: {exc}")
    sd = st.session_state.get("subject_sae_data")
    if sd:
        st.markdown("### Candidate features")
        st.caption(f"Subject: {sd['subject']} · layer {sd['layer']} · device {sd['device']} · mean-baseline R² {sd['metrics']['explained_variance']:.3f}")
        rank_df = pd.DataFrame(sd["ranked"])
        st.dataframe(rank_df.head(30).round(4), use_container_width=True, hide_index=True)
        feature_options = [r["feature"] for r in sd["ranked"][:50]]
        selected_subject_feature = st.selectbox(
            "Feature to steer",
            feature_options,
            format_func=lambda fid: next(
                f"Feature {fid} · selectivity {next(r['standardised_gap'] for r in sd['ranked'] if r['feature']==fid):.2f} · activation gap {next(r['activation_gap'] for r in sd['ranked'] if r['feature']==fid):.3f}"
                for _ in [0]),
            key="subject_feature_choice")
        selected_meta = next(r for r in sd["ranked"] if r["feature"] == selected_subject_feature)
        m1,m2,m3 = st.columns(3)
        m1.metric("Subject mean activation", f"{selected_meta['subject_mean_activation']:.3f}")
        m2.metric("Control mean activation", f"{selected_meta['control_mean_activation']:.3f}")
        m3.metric("Prevalence gap", f"{selected_meta['prevalence_gap']:.3f}")
        st.caption("A large selectivity gap is a useful shortlist signal. Inspect held-out prompts before assuming the feature represents the subject rather than wording or dataset artefacts.")
        st.markdown("### Continuous subject steering")
        st.write("The intervention below adds the selected feature's decoder direction on every forward pass, including newly generated tokens. This is stronger than editing only the original prompt.")
        test_prompt = st.text_area("Neutral prompt to test", "Give me five interesting facts about the world. Avoid repeating the question.", height=80, key="subject_test_prompt")
        strength = st.slider("Steering strength", 0.0, 8.0, 1.0, 0.1, key="subject_steering_strength")
        max_new = st.slider("Maximum generated tokens", 40, 220, 120, 10, key="subject_max_new")
        if st.button("▶ Generate baseline vs subject-steered answer", type="primary", key="subject_run"):
            try:
                import sae_lab
                with st.spinner("Generating baseline, then continuously steering the selected SAE feature…"):
                    tok, model, device = load_interpreter(hf_model, bool(os.getenv("HF_TOKEN")))
                    baseline = generate_model_text(tok, model, device, test_prompt, max_new_tokens=int(max_new))
                    steered, diagnostics = sae_lab.steer_with_sae_feature(
                        tok, model, device, test_prompt, sd["layer"], st.session_state["subject_sae_model"],
                        int(selected_subject_feature), float(strength), int(max_new),
                        scope="all_tokens", mode="activate",
                        reference_activation=max(float(selected_meta["subject_mean_activation"]), 1e-5))
                st.session_state["subject_sae_output"] = {
                    "baseline": baseline, "steered": steered, "diagnostics": diagnostics,
                    "feature": int(selected_subject_feature), "strength": float(strength),
                    "prompt": test_prompt, "subject": sd["subject"]}
            except Exception as exc:
                st.error(f"Subject steering failed: {type(exc).__name__}: {exc}")
        result = st.session_state.get("subject_sae_output")
        if result and result.get("feature") == int(selected_subject_feature):
            left,right = st.columns(2)
            with left:
                st.markdown("**Original Gemma**")
                st.write(result["baseline"])
            with right:
                st.markdown("**Subject-steered Gemma**")
                st.write(result["steered"])
            st.markdown("**Intervention diagnostics**")
            st.json(result["diagnostics"])
            subject_terms = set(re.findall(r"[a-z0-9]+", sd["subject"].lower()))
            output_words = re.findall(r"[a-z0-9]+", result["steered"].lower())
            mentions = sum(1 for i in range(len(output_words)) if set(output_words[i:i+len(subject_terms)]) == subject_terms) if subject_terms else 0
            st.metric("Exact subject-name mentions in steered answer", mentions)
            st.caption("This mention count is only a crude diagnostic. The stronger test is whether subject references rise across several unrelated prompts without destroying answer quality.")
        st.markdown("### Generalisation test · does it keep bringing the subject up?")
        eval_prompts = st.text_area(
            "Unrelated prompts, one per line",
            "Explain how bridges are designed.\nSuggest a healthy vegetarian dinner.\nDescribe how a computer processor works.\nWhat makes a good hiking route?\nExplain why coastal erosion happens.",
            height=120, key="subject_eval_prompts")
        if st.button("🧪 Run multi-prompt obsession test", key="subject_eval_run"):
            try:
                import sae_lab
                prompts = [x.strip() for x in eval_prompts.splitlines() if x.strip()]
                if len(prompts) < 3:
                    raise ValueError("Enter at least three unrelated prompts.")
                tok, model, device = load_interpreter(hf_model, bool(os.getenv("HF_TOKEN")))
                rows = []
                with st.spinner("Comparing baseline and continuously steered generations across prompts…"):
                    for prompt in prompts:
                        base = generate_model_text(tok, model, device, prompt, max_new_tokens=100)
                        steered, diag = sae_lab.steer_with_sae_feature(
                            tok, model, device, prompt, sd["layer"], st.session_state["subject_sae_model"],
                            int(selected_subject_feature), float(strength), 100,
                            scope="all_tokens", mode="activate",
                            reference_activation=max(float(selected_meta["subject_mean_activation"]), 1e-5))
                        terms = re.findall(r"[a-z0-9]+", sd["subject"].lower())
                        def count_mentions(text):
                            words = re.findall(r"[a-z0-9]+", text.lower())
                            if not terms: return 0
                            return sum(1 for i in range(len(words)-len(terms)+1) if words[i:i+len(terms)] == terms)
                        rows.append({
                            "Prompt": prompt, "Baseline mentions": count_mentions(base),
                            "Steered mentions": count_mentions(steered),
                            "Baseline answer": base, "Steered answer": steered,
                            "Generated positions seen": diag.get("generated_positions_seen", 0),
                            "Intervened tokens": diag.get("intervened_token_count", 0)})
                st.session_state["subject_sae_eval"] = rows
            except Exception as exc:
                st.error(f"Multi-prompt subject test failed: {type(exc).__name__}: {exc}")
        if st.session_state.get("subject_sae_eval"):
            eval_df = pd.DataFrame(st.session_state["subject_sae_eval"])
            st.dataframe(eval_df.drop(columns=["Baseline answer","Steered answer"]).round(3), use_container_width=True, hide_index=True)
            with st.expander("Read every baseline and steered answer"):
                for row in st.session_state["subject_sae_eval"]:
                    st.markdown(f"**Prompt:** {row['Prompt']}")
                    st.markdown(f"Baseline: {row['Baseline answer']}")
                    st.markdown(f"Steered: {row['Steered answer']}")
                    st.divider()

with guide_tab:
    st.subheader('What this lab actually measures')
    st.markdown("""
- **Hidden states:** vector representations at each transformer block, captured from the actual model.
- **Attention:** how each query token distributes attention over key tokens in the final layer, averaged across heads. Attention is not automatically an explanation of reasoning.
- **PCA:** projection of high-dimensional token vectors; some information is lost.
- **Layer distance:** L2 distance between mean hidden-state vectors for two prompts; not a semantic score.
- **Feature steering:** a contrastive activation direction is injected into a selected transformer block during generation. This tests causal influence, but does not identify a single semantic neuron.\n- **Agents:** three role prompts call one local Ollama model sequentially; they are not three independent neural networks.

Suggested experiments:
1. “The bat flew” vs “The bat cracked”.
2. “River bank” vs “bank loan”.
3. “The door is open” vs “The door is not open”.
4. “A dog chased a cat” vs “A cat chased a dog”.

**Important:** Ollama chat does not expose internal activations. The app separately loads the Hugging Face Gemma checkpoint for neural inspection. Accept Google's model licence and set HF_TOKEN if required. Use the same model size in both paths.
""")

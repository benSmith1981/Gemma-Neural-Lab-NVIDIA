# Gemma Neural Lab — NVIDIA Edition

A CUDA-enabled version of Gemma Neural Lab for NVIDIA GPU workstations. It retains the research dashboard and selects CUDA automatically when a compatible NVIDIA GPU and CUDA-enabled PyTorch build are available.

## Included experiments

- Researcher, Critic and Synthesiser agent roles using local Ollama chat calls.
- Compare prompts using Hugging Face Gemma hidden states.
- Layer-by-token hidden-state RMS heatmaps and token activation magnitudes.
- Final-layer attention maps averaged across attention heads.
- 2D PCA comparisons of token hidden states.
- 3D PCA/t-SNE maps of whole-text vectors from Ollama embeddings.
- Cosine similarity matrices, vector inspection and CSV export.
- Context trajectory and semantic steering experiments, including residual-stream interventions.
- Sparse Autoencoder (SAE) feature training, inspection, ablation, selectivity and steering experiments.

## Requirements

- Windows 10/11 or Linux.
- NVIDIA GPU with a recent NVIDIA driver (NVIDIA version recommended for CUDA acceleration).
- Python 3.11 for the Windows launcher.
- Ollama installed and running.
- Hugging Face access to `google/gemma-3-1b-it` for neural-inspection features. Accept Google's Gemma licence first.

## Windows setup — first time

You do **not** need to create the virtual environment manually. The Windows launcher does that for you.

### 1. Install prerequisites

1. Install/update your NVIDIA driver.
2. Install Python 3.11 from https://www.python.org/downloads/. Make sure the Python Launcher (`py`) is installed.
3. Install Ollama from https://ollama.com/download.
4. Start the Ollama application from the Windows Start menu and leave it running.

### 2. Clone the repository

Open PowerShell:

```powershell
cd $HOME\Documents\GitHub
git clone https://github.com/benSmith1981/Gemma-Neural-Lab-NVIDIA.git
cd Gemma-Neural-Lab-NVIDIA
```

If you have already cloned the repository, just enter its folder:

```powershell
cd $HOME\Documents\GitHub\Gemma-Neural-Lab-NVIDIA
```

### 3. Run the setup and launcher

```powershell
.\start_nvidia.bat
```

The launcher automatically:

1. Checks that Python 3.11 and Ollama are installed.
2. Creates the local `.venv` virtual environment if it does not already exist.
3. Activates the virtual environment.
4. Updates pip.
5. Checks for CUDA-enabled PyTorch and installs the CUDA 12.8 PyTorch wheels if needed.
6. Installs the packages listed in `requirements.txt`.
7. Checks that the Ollama service is running.
8. Downloads `gemma3:1b` through Ollama if it is not already installed.
9. Displays the NVIDIA GPU status and starts Streamlit.

The first run can take several minutes because Python packages and model weights need to download. Keep the terminal window open while using the lab.

Open the dashboard at:

http://localhost:8501

## Normal startup after the first setup

Start Ollama from the Windows Start menu if it is not already running. Then open PowerShell:

```powershell
cd $HOME\Documents\GitHub\Gemma-Neural-Lab-NVIDIA
git pull
.\start_nvidia.bat
```

The launcher reuses the existing `.venv` and installed packages. It only installs CUDA-enabled PyTorch if a working CUDA PyTorch installation is not detected, and only pulls the Ollama model if it is missing.

To stop the dashboard, press `Ctrl+C` in the terminal. You can then close the terminal.

## Hugging Face access for neural inspection

Ollama and Hugging Face Transformers are separate model-loading paths. Ollama provides local chat and embedding calls; Transformers separately loads `google/gemma-3-1b-it` for hidden states, attention and activation interventions.

1. Sign in to Hugging Face.
2. Visit https://huggingface.co/google/gemma-3-1b-it and accept Google's Gemma licence.
3. Create a Hugging Face access token at https://huggingface.co/settings/tokens.
4. Set the token in PowerShell before launching:

```powershell
$env:HF_TOKEN="your_huggingface_token"
.\start_nvidia.bat
```

You only need to set the environment variable again in a new PowerShell window unless you choose to save it persistently. Do not commit your token to GitHub.

## Check the NVIDIA GPU and PyTorch

In PowerShell:

```powershell
nvidia-smi
```

To check CUDA from the repository's virtual environment:

```powershell
.\.venv\Scripts\python.exe -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'Not detected')"
```

The app automatically chooses CUDA when available. To explicitly request CUDA in the current PowerShell session:

```powershell
$env:TORCH_DEVICE="cuda"
.\start_nvidia.bat
```

If CUDA is unavailable, check the NVIDIA driver and confirm that the CUDA-enabled PyTorch build installed successfully.

## Troubleshooting

- **Python 3.11 not found:** install Python 3.11 and ensure the Python Launcher is installed. Check with `py -3.11 --version`.
- **Ollama service not responding:** start the Ollama application from the Windows Start menu, wait for it to load, then rerun `start_nvidia.bat`.
- **CUDA unavailable:** run `nvidia-smi`, then run the PyTorch CUDA check above. The launcher installs CUDA 12.8 PyTorch wheels if CUDA is not detected.
- **Hugging Face 401/403:** accept the Gemma licence and set a valid `HF_TOKEN` in the same PowerShell window before starting the app.
- **Port 8501 already in use:** stop the other Streamlit process or start with `python -m streamlit run app.py --server.port 8502`.


## Local Ollama GGUF activation capture and SAE experiment

A separate experimental pipeline now targets the GGUF blob already stored by Ollama. It uses a llama.cpp evaluation callback to capture the internal `l_out-N` transformer-block output, then trains the existing TopK SAE implementation in PyTorch. This route does not require downloading another copy of the model from Hugging Face.

For your Gemma 3 1B Q4_K_M checkpoint, the expected capture is layer 12, with 1,152 values per token. The output is a residual-stream block representation, not an attention map or final-normalized embedding.

See [the GGUF SAE experiment guide](experiments/gguf_sae/README.md).

From PowerShell at the repository root:

```powershell
.\experiments\gguf_sae\run_capture_windows.ps1
```

The first run clones llama.cpp into `tools/llama.cpp` and builds its eval-callback example with CUDA. It requires CMake, Visual Studio C++ build tools and a compatible CUDA Toolkit. You can change the layer and prompt with `-Layer` and `-Prompt`.

The capture script and C++ callback are experimental and have not yet been compiled or run on every Windows configuration. Check the compiler and runtime output. Captured activations and SAE checkpoints stay local in `sae_runs/` and are not committed to GitHub. A single prompt is a smoke test only; meaningful feature discovery requires a diverse prompt corpus and held-out validation. Quantized GGUF activations should not be treated as identical to full-precision checkpoint activations.


## Local Ollama GGUF activation capture and SAE experiment

A separate experimental pipeline targets the GGUF blob already stored by Ollama. It runs that checkpoint through a locally built llama.cpp evaluation callback to capture the internal l_out-N transformer-block output, then trains the existing TopK SAE implementation in PyTorch. This route does not require downloading another copy of the model from Hugging Face.

For Gemma 3 1B Q4_K_M, the expected capture is layer 12 with 1,152 values per token. This is a residual-stream block representation, not an attention map or final-normalized embedding.

See [the GGUF SAE experiment guide](experiments/gguf_sae/README.md).

From PowerShell at the repository root:

```powershell
.\experiments\gguf_sae\run_capture_windows.ps1
```

The first run clones llama.cpp into tools/llama.cpp and builds its eval-callback example with CUDA. It requires CMake, Visual Studio C++ build tools and a compatible CUDA Toolkit. Change the layer and prompt with -Layer and -Prompt.

The capture script and C++ callback are experimental and have not yet been compiled or run on the target Windows PC. Check compiler and runtime output. Captured activations and SAE checkpoints stay local in sae_runs/ and are not committed to GitHub. A single prompt is a smoke test only; meaningful feature discovery requires a diverse prompt corpus and held-out validation. Quantized GGUF activations should not be treated as identical to full-precision checkpoint activations.

## Scientific caveats

PCA and t-SNE are lossy projections; proximity in a 2D/3D projection is not proof of a concept or meaning stored at that coordinate. Attention weights alone do not explain model reasoning. Steering results should be evaluated across multiple prompts and controls, not one example.

### Interpreting SAE results

- A feature is a learned direction in the SAE dictionary, not automatically a human-readable concept or a single biological-style neuron.
- High-activation tokens are clues for interpreting a feature, not proof of its meaning.
- Explained variance measures reconstruction quality, not semantic correctness.
- A changed answer shows that an intervention influenced that generation; it does not prove a feature is a clean concept or that the model has permanently changed.
- Validate candidate features with held-out prompts, matched controls, multiple strengths (including negative strengths), and multiple training runs.
- This compact Top-K SAE is experimental; it is not a reproduction of Anthropic's production-scale SAE training recipe.


## Subject obsession experiment (SAE feature steering)

The dashboard now includes a **🎯 Subject obsession experiment** tab. It provides a controlled workflow:

1. Enter a target subject and balanced positive/control prompt examples.
2. Capture real token-level hidden states at a selected layer.
3. Train a Top-K SAE on both groups.
4. Rank SAE features by subject-vs-control activation gap and standardised selectivity.
5. Choose a candidate feature and steer it during generation.
6. Run a multi-prompt test to see whether the model repeatedly introduces the target subject into unrelated answers.

The continuous steering mode applies the selected SAE decoder direction on every forward pass, including generated tokens (the generation path uses full-sequence recomputation with KV caching disabled). This is different from modifying only the original prompt.

### Important checkpoint distinction

The web dashboard's SAE and subject-steering workflow uses the Hugging Face checkpoint selected in the sidebar (default `google/gemma-3-1b-it`). The separate llama.cpp callback experiments use the Ollama Q4_K_M GGUF blob. These are different model representations and runtimes: do not reuse feature IDs or assume the outlier coordinate 1038 is the same feature in both. Train and validate the SAE on the same checkpoint/runtime you intend to steer.

A rise in subject mentions is only a crude proxy for obsession. Inspect answer quality, compare held-out subject and control prompts, and repeat with multiple seeds and layers. Strong steering can degrade coherence or cause repetitive output; start with low strengths. No model weights are permanently changed.

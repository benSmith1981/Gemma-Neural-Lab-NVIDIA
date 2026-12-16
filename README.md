# Gemma Neural Lab — NVIDIA Edition

A CUDA-enabled version of Gemma Neural Lab for NVIDIA GPU workstations. It retains the original research dashboard and selects CUDA automatically when a compatible NVIDIA GPU and CUDA-enabled PyTorch build are available.

## Included experiments

- Researcher, Critic and Synthesiser agent roles using local Ollama chat calls.
- Compare prompts using Hugging Face Gemma hidden states.
- Layer-by-token hidden-state RMS heatmaps and token activation magnitudes.
- Final-layer attention maps averaged across attention heads.
- 2D PCA comparisons of token hidden states.
- 3D PCA/t-SNE maps of whole-text vectors from Ollama embeddings.
- Cosine similarity matrices, vector inspection and CSV export.
- Context trajectory and semantic steering experiments, including real residual-stream interventions.

## Requirements

- Windows 10/11 or Linux.
- NVIDIA GPU with a recent NVIDIA driver.
- Python 3.10–3.12 recommended.
- Ollama installed and running.
- Hugging Face access to `google/gemma-3-1b-it` (accept the Gemma licence first).

## Quick start — Windows

1. Install the latest NVIDIA driver.
2. Install Ollama: https://ollama.com/download
3. Install Python 3.10–3.12.
4. Clone this repository.
5. Run `start_nvidia.bat`.
6. Open http://localhost:8501.

The launcher creates a virtual environment, installs CUDA-enabled PyTorch (CUDA 12.8 wheels), installs the app requirements and pulls `gemma3:1b` into Ollama.

If your driver/toolchain needs a different PyTorch wheel, install the appropriate build from https://pytorch.org/get-started/locally/ before launching.

## Quick start — Linux

```bash
chmod +x start_nvidia.sh
./start_nvidia.sh
```

## Hugging Face access

The neural-inspection tabs load the Hugging Face checkpoint separately from Ollama. Accept Google's Gemma licence on Hugging Face, then set your token:

PowerShell:
```powershell
$env:HF_TOKEN="your_huggingface_token"
.\start_nvidia.bat
```

Linux:
```bash
export HF_TOKEN=your_huggingface_token
./start_nvidia.sh
```

## Device selection

The app automatically chooses CUDA, then Apple MPS, then CPU. To force a device:

- PowerShell: `$env:TORCH_DEVICE="cuda"`
- Linux: `export TORCH_DEVICE=cuda`

The app uses BF16 when the GPU supports it, otherwise FP16. CPU uses FP32.

## Ollama and Transformers are separate

Ollama provides local chat and embedding endpoints. Hugging Face Transformers loads the model separately for token-level hidden states, attention and activation steering. Installing a model in Ollama does not automatically make its weights available to Transformers.

## Scientific caveats

PCA and t-SNE are lossy projections; proximity in a 2D/3D projection is not proof of a concept or meaning stored at that coordinate. Attention weights alone do not explain model reasoning. Steering results should be evaluated across multiple prompts and controls, not one example.


## Sparse Autoencoder (SAE) Feature Lab

The **🧬 Sparse Autoencoder Lab** tab adds an experimental Top-K sparse autoencoder workflow for the Hugging Face checkpoint `google/gemma-3-1b-it`.

### What it does
1. Captures real token-level residual-stream vectors from a selected transformer layer.
2. Trains an overcomplete Top-K dictionary (default: 2× hidden width) using reconstruction loss and a sparse Top-K code.
3. Displays training loss, reconstruction MSE / explained variance, feature activity, and the tokens that most strongly activate each learned feature.
4. Runs a baseline generation and a temporary SAE decoder-direction intervention, then displays both answers and exports experiment metadata as JSON.

### Interpreting the results
- A feature is a learned direction in the SAE dictionary, not automatically a human-readable concept or a single biological-style neuron.
- High-activation tokens are clues for interpreting a feature, not proof of its meaning.
- Explained variance measures reconstruction quality, not semantic correctness.
- A changed answer shows that an intervention influenced that generation; it does not prove a feature is a clean concept or that the model has permanently changed.
- Validate candidate features with held-out prompts, matched controls, multiple strengths (including negative strengths), and multiple training runs.
- The first implementation uses a compact Top-K SAE for experimentation; it is not a reproduction of Anthropic's production-scale SAE training recipe.

The Mac version selects MPS when available and otherwise CPU. The NVIDIA version uses CUDA when available through the existing model loader.

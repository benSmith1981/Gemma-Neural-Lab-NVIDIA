# Run from PowerShell: .\start_nvidia.ps1
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if (-not (Get-Command ollama -ErrorAction SilentlyContinue)) {
  throw "Ollama is not installed or not on PATH. Install it from https://ollama.com/download"
}
if (-not (Test-Path ".venv\Scripts\python.exe")) {
  py -3.11 -m venv .venv
}
. .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
ollama pull gemma3:1b
Write-Host "Starting Gemma Neural Lab NVIDIA Edition at http://localhost:8501"
streamlit run app.py

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
command -v ollama >/dev/null 2>&1 || { echo "Install Ollama from https://ollama.com/download"; exit 1; }
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
ollama pull gemma3:1b
echo "Starting Gemma Neural Lab NVIDIA Edition at http://localhost:8501"
streamlit run app.py

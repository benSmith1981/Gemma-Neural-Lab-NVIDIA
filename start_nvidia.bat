@echo off
setlocal
cd /d "%~dp0"
where ollama >nul 2>nul
if errorlevel 1 (
  echo Ollama is not installed or not on PATH. Install it from https://ollama.com/download
  exit /b 1
)
if not exist .venv\Scripts\python.exe py -3.11 -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
ollama pull gemma3:1b
echo Starting Gemma Neural Lab NVIDIA Edition at http://localhost:8501
streamlit run app.py

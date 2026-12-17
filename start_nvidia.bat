@echo off
setlocal
cd /d "%~dp0"

echo.
echo ==========================================
echo   Gemma Neural Lab - NVIDIA Edition
echo   First-time setup and launcher
echo ==========================================
echo.

where py >nul 2>nul
if errorlevel 1 (
  echo ERROR: Python Launcher was not found.
  echo Install Python 3.11 from https://www.python.org/downloads/
  echo During installation, enable the Python Launcher option.
  pause
  exit /b 1
)

py -3.11 --version >nul 2>nul
if errorlevel 1 (
  echo ERROR: Python 3.11 was not found.
  echo Install Python 3.11 from https://www.python.org/downloads/
  pause
  exit /b 1
)

where ollama >nul 2>nul
if errorlevel 1 (
  echo ERROR: Ollama was not found.
  echo Install Ollama from https://ollama.com/download
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo [1/5] Creating Python virtual environment...
  py -3.11 -m venv .venv
  if errorlevel 1 goto :error
) else (
  echo [1/5] Existing virtual environment found.
)

echo [2/5] Activating virtual environment...
call ".venv\Scripts\activate.bat"
if errorlevel 1 goto :error

echo [3/5] Updating pip...
python -m pip install --upgrade pip
if errorlevel 1 goto :error

echo [4/5] Checking for CUDA-enabled PyTorch...
python -c "import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)" >nul 2>nul
if errorlevel 1 (
  echo Installing CUDA 12.8-enabled PyTorch. This may take several minutes...
  python -m pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu128
  if errorlevel 1 goto :error
) else (
  echo CUDA-enabled PyTorch is already available.
)

echo Installing application requirements...
python -m pip install -r requirements.txt
if errorlevel 1 goto :error

echo Checking Ollama service...
ollama list >nul 2>nul
if errorlevel 1 (
  echo ERROR: Ollama is installed but its local service is not responding.
  echo Start the Ollama application from the Windows Start menu, then run this file again.
  pause
  exit /b 1
)

ollama list | findstr /I "gemma3:1b" >nul
if errorlevel 1 (
  echo Downloading Gemma 3 1B for Ollama. This may take a while...
  ollama pull gemma3:1b
  if errorlevel 1 goto :error
) else (
  echo Ollama model gemma3:1b is already installed.
)

echo.
echo Checking NVIDIA GPU...
nvidia-smi
if errorlevel 1 (
  echo WARNING: nvidia-smi did not run. Check your NVIDIA driver.
)

echo.
echo Starting Gemma Neural Lab at http://localhost:8501
echo Keep this window open while using the lab.
python -m streamlit run app.py
goto :end

:error
echo.
echo SETUP OR STARTUP FAILED.
echo Read the error above, correct it, then run start_nvidia.bat again.
pause
exit /b 1

:end
endlocal

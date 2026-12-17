@echo off
setlocal
cd /d "%~dp0"

echo.
echo ==========================================
echo   Gemma Neural Lab - NVIDIA Edition
echo   Launcher
echo ==========================================
echo.

where ollama >nul 2>nul
if errorlevel 1 (
  echo ERROR: Ollama was not found. Install it from https://ollama.com/download
  pause
  exit /b 1
)

if exist ".venv\Scripts\python.exe" (
  echo Existing project virtual environment found. Using it.
) else (
  echo No project virtual environment found. Creating one...
  where py >nul 2>nul
  if not errorlevel 1 (
    py -3.11 -m venv .venv >nul 2>nul
    if errorlevel 1 py -m venv .venv
  ) else (
    where python >nul 2>nul
    if errorlevel 1 (
      echo ERROR: Python was not found. Install Python 3.10 or newer.
      pause
      exit /b 1
    )
    python -m venv .venv
  )
  if errorlevel 1 goto :error
)

set "PYTHON=%CD%\.venv\Scripts\python.exe"
if not exist "%PYTHON%" (
  echo ERROR: Could not find the virtual environment Python executable.
  goto :error
)

echo.
echo Python version:
"%PYTHON%" --version
if errorlevel 1 goto :error

echo.
echo Checking pip...
"%PYTHON%" -m pip --version
if errorlevel 1 goto :error

echo.
echo Checking CUDA-enabled PyTorch...
"%PYTHON%" -c "import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)" >nul 2>nul
if errorlevel 1 (
  echo Installing CUDA 12.8-enabled PyTorch. This may take several minutes...
  "%PYTHON%" -m pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu128
  if errorlevel 1 goto :error
) else (
  echo CUDA-enabled PyTorch is available.
)

echo.
echo Installing/checking application requirements...
"%PYTHON%" -m pip install -r requirements.txt
if errorlevel 1 goto :error

echo.
echo Checking Ollama service...
ollama list >nul 2>nul
if errorlevel 1 (
  echo ERROR: Ollama is installed but its local service is not responding.
  echo Start Ollama from the Windows Start menu, then run this file again.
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
if errorlevel 1 echo WARNING: nvidia-smi did not run. Check your NVIDIA driver.

echo.
echo Starting Gemma Neural Lab at http://localhost:8501
echo Keep this window open while using the lab.
"%PYTHON%" -m streamlit run app.py
goto :end

:error
echo.
echo SETUP OR STARTUP FAILED.
echo Read the error above, correct it, then run start_nvidia.bat again.
pause
exit /b 1

:end
endlocal

param(
    [string]$ModelPath = "$env:USERPROFILE\.ollama\models\blobs\sha256-7cd4618c1faf8b7233c6c906dac1694b6a47684b37b8895d470ac688520b9c01",
    [string]$Prompt = "The fisherman sat on the bank of the river. Explain the meaning of bank in this sentence.",
    [int]$Layer = 12,
    [string]$OutputPrefix = "sae_runs/gguf_layer12/activations"
)
$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $repoRoot
if (-not (Test-Path ".venv\Scripts\python.exe")) { throw "Project .venv not found." }
if (-not (Test-Path $ModelPath)) { throw "GGUF model file not found: $ModelPath" }
if (-not (Get-Command cmake -ErrorAction SilentlyContinue)) { throw "Install CMake and Visual Studio C++ build tools." }
if (-not (Get-Command git -ErrorAction SilentlyContinue)) { throw "Git is required." }

$llamaDir = Join-Path $repoRoot "tools\llama.cpp"
$gitDir = Join-Path $llamaDir ".git"
if (Test-Path $gitDir) {
    # The first clone may have downloaded objects but failed its Windows checkout
    # because of MAX_PATH. Enable long paths in this clone and retry the checkout.
    Write-Host "Existing llama.cpp clone found. Enabling Git long-path support and repairing checkout..."
    git -C $llamaDir config core.longpaths true
    if ($LASTEXITCODE -ne 0) { throw "Could not enable Git long-path support in tools\llama.cpp." }
    git -C $llamaDir -c core.longpaths=true reset --hard HEAD
    if ($LASTEXITCODE -ne 0) { throw "Could not repair the incomplete llama.cpp checkout. Remove tools\llama.cpp and rerun this script." }
} else {
    if (Test-Path $llamaDir) {
        Write-Host "Removing incomplete llama.cpp download..."
        Remove-Item -LiteralPath $llamaDir -Recurse -Force
    }
    New-Item -ItemType Directory -Force -Path (Split-Path $llamaDir) | Out-Null
    Write-Host "Cloning llama.cpp with Windows long-path support..."
    git -c core.longpaths=true clone https://github.com/ggml-org/llama.cpp.git $llamaDir
    if ($LASTEXITCODE -ne 0) { throw "Could not clone llama.cpp. Check Git long-path support and network access." }
}
$exampleDir = Join-Path $llamaDir "examples\eval-callback"
$sourcePath = Join-Path $exampleDir "eval-callback.cpp"
if (-not (Test-Path $sourcePath)) { throw "Upstream llama.cpp eval-callback source was not found; upstream layout may have changed." }
$backupPath = Join-Path $exampleDir "eval-callback.cpp.gemma-sae-original"
if (-not (Test-Path $backupPath)) { Copy-Item $sourcePath $backupPath }
Copy-Item (Join-Path $PSScriptRoot "capture_layer.cpp") $sourcePath -Force

$buildDir = Join-Path $llamaDir "build"
Write-Host "Configuring llama.cpp with CUDA..."
cmake -S $llamaDir -B $buildDir -DGGML_CUDA=ON -DLLAMA_BUILD_EXAMPLES=ON -DLLAMA_BUILD_TESTS=OFF
if ($LASTEXITCODE -ne 0) { throw "llama.cpp CMake configuration failed." }
Write-Host "Building llama-eval-callback..."
cmake --build $buildDir --config Release --target llama-eval-callback --parallel
if ($LASTEXITCODE -ne 0) { throw "llama.cpp activation-capture build failed; inspect compiler output." }

$exeCandidates = @(
    (Join-Path $buildDir "bin\Release\llama-eval-callback.exe"),
    (Join-Path $buildDir "bin\llama-eval-callback.exe")
)
$exe = $exeCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $exe) { throw "Build succeeded but llama-eval-callback.exe was not found." }

$env:GEMMA_SAE_LAYER = "$Layer"
$env:GEMMA_SAE_OUTPUT_PREFIX = $OutputPrefix
Write-Host "Capturing layer $Layer..."
& $exe -m $ModelPath -p $Prompt -ngl 99
if ($LASTEXITCODE -ne 0) { throw "Activation capture failed with exit code $LASTEXITCODE." }

Write-Host "Training TopK SAE..."
& ".venv\Scripts\python.exe" "experiments\gguf_sae\train_sae.py" --prefix $OutputPrefix
if ($LASTEXITCODE -ne 0) { throw "SAE training failed with exit code $LASTEXITCODE." }
Write-Host "Experiment complete. Results: sae_runs\gguf_layer12"

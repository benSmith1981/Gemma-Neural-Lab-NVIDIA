param(
    [string]$ModelPath = "$env:USERPROFILE\.ollama\models\blobs\sha256-7cd4618c1faf8b7233c6c906dac1694b6a47684b37b8895d470ac688520b9c01",
    [string]$OutputRoot = "sae_runs/outlier_channel_study",
    [int[]]$Layers = @(0, 4, 8, 12, 16, 20),
    [switch]$SkipExisting
)
$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $repoRoot
$exeCandidates = @("tools\llama.cpp\build\bin\Release\llama-eval-callback.exe", "tools\llama.cpp\build\bin\llama-eval-callback.exe")
$exe = $exeCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $exe) { throw "llama-eval-callback.exe not found. First run experiments\gguf_sae\run_capture_windows.ps1." }
if (-not (Test-Path $ModelPath)) { throw "GGUF model file not found: $ModelPath" }
$prompts = @(
    @{ Id = "factual"; Text = "Water freezes at zero degrees Celsius under standard atmospheric pressure." },
    @{ Id = "question"; Text = "Why do leaves change color in autumn?" },
    @{ Id = "math"; Text = "A train travels 150 kilometres in two hours. What is its average speed?" },
    @{ Id = "coding"; Text = "Write a Python function that returns the factorial of a positive integer." },
    @{ Id = "story"; Text = "The old lighthouse stood alone above the stormy sea." },
    @{ Id = "ambiguity_river"; Text = "The fisherman sat on the bank of the river and watched the boats." },
    @{ Id = "ambiguity_money"; Text = "She deposited her salary into the bank before going home." },
    @{ Id = "science"; Text = "Photosynthesis converts light energy into chemical energy stored in sugars." },
    @{ Id = "history"; Text = "The Roman Empire developed an extensive network of roads across Europe." },
    @{ Id = "instruction"; Text = "Explain how to make a cup of tea, using four clear steps." },
    @{ Id = "creative"; Text = "A small robot discovered a garden growing beneath the surface of Mars." },
    @{ Id = "reasoning"; Text = "All mammals are warm-blooded. Whales are mammals. What follows from these statements?" }
)
$outputDirectory = Join-Path $repoRoot $OutputRoot
New-Item -ItemType Directory -Force -Path $outputDirectory | Out-Null
$manifest = Join-Path $outputDirectory "study_manifest.csv"
$rows = @()
Write-Host "Outlier-channel study: $($prompts.Count) prompts x $($Layers.Count) layers = $($prompts.Count * $Layers.Count) captures"
Write-Host "Activation capture only; no SAE training."
foreach ($prompt in $prompts) {
    foreach ($layer in $Layers) {
        $promptDirectory = Join-Path $outputDirectory $prompt.Id
        New-Item -ItemType Directory -Force -Path $promptDirectory | Out-Null
        $prefix = Join-Path $promptDirectory "layer_$layer"
        $rawPath = "$prefix.f32"
        $jsonPath = "$prefix.json"
        if ($SkipExisting -and (Test-Path $rawPath) -and (Test-Path $jsonPath)) {
            Write-Host "Skipping existing $($prompt.Id), layer $layer"
            $rows += [pscustomobject]@{ PromptId = $prompt.Id; Layer = $layer; Prompt = $prompt.Text; Status = "skipped-existing" }
            continue
        }
        $env:GEMMA_SAE_LAYER = "$layer"
        $env:GEMMA_SAE_OUTPUT_PREFIX = $prefix
        Write-Host "`n[$($prompt.Id)] Capturing layer $layer..."
        & $exe -m $ModelPath -p $prompt.Text -ngl 99
        if ($LASTEXITCODE -ne 0) { throw "Capture failed for $($prompt.Id), layer $layer (exit $LASTEXITCODE)." }
        if (-not (Test-Path $rawPath) -or -not (Test-Path $jsonPath)) { throw "Capture output missing: $prefix" }
        $rows += [pscustomobject]@{ PromptId = $prompt.Id; Layer = $layer; Prompt = $prompt.Text; Status = "captured" }
    }
}
$rows | Export-Csv -Path $manifest -NoTypeInformation -Encoding UTF8
Write-Host "`nCapture set complete. Analysing..."
& ".venv\Scripts\python.exe" "experiments\gguf_sae\analyse_outlier_study.py" --root $OutputRoot
if ($LASTEXITCODE -ne 0) { throw "Analysis failed with exit code $LASTEXITCODE." }
Write-Host "`nStudy complete. Results are in $outputDirectory"
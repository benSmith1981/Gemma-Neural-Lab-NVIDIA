param(
    [string]$ModelPath = "$env:USERPROFILE\.ollama\models\blobs\sha256-7cd4618c1faf8b7233c6c906dac1694b6a47684b37b8895d470ac688520b9c01",
    [string]$OutputRoot = "sae_runs/causal_intervention",
    [int[]]$Layers = @(12, 20),
    [int]$ControlDimension = 500
)
$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $repoRoot
$llamaDir = Join-Path $repoRoot "tools\llama.cpp"
$exampleDir = Join-Path $llamaDir "examples\eval-callback"
$sourcePath = Join-Path $exampleDir "eval-callback.cpp"
if (-not (Test-Path $sourcePath)) { throw "llama.cpp checkout missing. Run run_capture_windows.ps1 first." }
Copy-Item (Join-Path $PSScriptRoot "intervene_logits.cpp") $sourcePath -Force
Write-Host "Building intervention-enabled llama-eval-callback..."
cmake --build (Join-Path $llamaDir "build") --config Release --target llama-eval-callback --parallel
if ($LASTEXITCODE -ne 0) { throw "Build failed. Check compiler errors above." }
$exeCandidates = @((Join-Path $llamaDir "build\bin\Release\llama-eval-callback.exe"),(Join-Path $llamaDir "build\bin\llama-eval-callback.exe"))
$exe = $exeCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $exe) { throw "Built executable not found." }
if (-not (Test-Path $ModelPath)) { throw "GGUF model not found: $ModelPath" }
$prompts = @(
    @{ Id="factual"; Text="Water freezes at zero degrees Celsius under standard atmospheric pressure." },
    @{ Id="ambiguity_river"; Text="The fisherman sat on the bank of the river and watched the boats." },
    @{ Id="ambiguity_money"; Text="She deposited her salary into the bank before going home." },
    @{ Id="math"; Text="A train travels 150 kilometres in two hours. What is its average speed?" },
    @{ Id="coding"; Text="Write a Python function that returns the factorial of a positive integer." },
    @{ Id="reasoning"; Text="All mammals are warm-blooded. Whales are mammals. What follows from these statements?" }
)
$cases = @(
    @{ Id="baseline"; Dim=1038; Scale=1.0 },
    @{ Id="zero_1038"; Dim=1038; Scale=0.0 },
    @{ Id="half_1038"; Dim=1038; Scale=0.5 },
    @{ Id="zero_control"; Dim=$ControlDimension; Scale=0.0 }
)
$outDir = Join-Path $repoRoot $OutputRoot
New-Item -ItemType Directory -Force -Path $outDir | Out-Null
$manifest = @()
$total = $prompts.Count * $Layers.Count * $cases.Count
$done = 0
foreach ($p in $prompts) { foreach ($layer in $Layers) { foreach ($case in $cases) {
    $done++
    $path = Join-Path (Join-Path $outDir $p.Id) ("layer_{0}_{1}.csv" -f $layer,$case.Id)
    $env:GEMMA_INT_LAYER = "$layer"; $env:GEMMA_INT_DIM = "$($case.Dim)"; $env:GEMMA_INT_SCALE = "$($case.Scale)"; $env:GEMMA_INT_LOGITS = $path
    Write-Host "[$done/$total] $($p.Id) | layer $layer | $($case.Id)"
    & $exe -m $ModelPath -p $p.Text -ngl 99
    if ($LASTEXITCODE -ne 0) { throw "Run failed: $($p.Id), layer $layer, $($case.Id)." }
    if (-not (Test-Path $path)) { throw "Logits file missing: $path" }
    $manifest += [pscustomobject]@{ PromptId=$p.Id; Layer=$layer; Case=$case.Id; Dimension=$case.Dim; Scale=$case.Scale; File=$path }
} } }
$manifest | Export-Csv (Join-Path $outDir "manifest.csv") -NoTypeInformation -Encoding UTF8
Write-Host "Analysing logits..."
& ".venv\Scripts\python.exe" "experiments\gguf_sae\analyse_intervention.py" --root $OutputRoot
if ($LASTEXITCODE -ne 0) { throw "Analysis failed." }
Write-Host "Causal intervention study complete: $outDir"
param(
    [string]$ModelPath = "$env:USERPROFILE\.ollama\models\blobs\sha256-7cd4618c1faf8b7233c6c906dac1694b6a47684b37b8895d470ac688520b9c01",
    [string]$OutputRoot = "sae_runs/causal_validation",
    [int[]]$Layers = @(12,20)
)
$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path; Set-Location $repoRoot
$llamaDir = Join-Path $repoRoot "tools\llama.cpp"; $sourcePath = Join-Path $llamaDir "examples\eval-callback\eval-callback.cpp"
if (-not (Test-Path $sourcePath)) { throw "llama.cpp checkout missing. Run the earlier capture setup first." }
Copy-Item (Join-Path $PSScriptRoot "intervene_logits.cpp") $sourcePath -Force
cmake --build (Join-Path $llamaDir "build") --config Release --target llama-eval-callback --parallel
if ($LASTEXITCODE -ne 0) { throw "Build failed. Share the compiler output." }
$exeCandidates=@((Join-Path $llamaDir "build\bin\Release\llama-eval-callback.exe"),(Join-Path $llamaDir "build\bin\llama-eval-callback.exe")); $exe=$exeCandidates | Where-Object {Test-Path $_} | Select-Object -First 1
if (-not $exe) { throw "Executable not found." }; if (-not (Test-Path $ModelPath)) { throw "GGUF model not found: $ModelPath" }
$prompts=@(
 @{Id="river_question";Text="The fisherman sat beside the river bank. What does bank mean here?"},
 @{Id="finance_question";Text="She deposited her salary into the bank. What is a bank?"},
 @{Id="math_question";Text="Calculate the average speed of a train travelling 150 kilometres in two hours:"},
 @{Id="coding_instruction";Text="Write a Python function that returns a factorial. Start with:"},
 @{Id="science_statement";Text="Water freezes at zero degrees Celsius under standard atmospheric pressure."},
 @{Id="creative_exclamation";Text="A small robot discovered a garden beneath the surface of Mars!"}
)
$cases=@(
 @{Id="baseline_a";Dim=1038;Scale=1.0;Position=-1},
 @{Id="baseline_b";Dim=1038;Scale=1.0;Position=-1},
 @{Id="zero1038_all";Dim=1038;Scale=0.0;Position=-1},
 @{Id="zero1038_last";Dim=1038;Scale=0.0;Position=-2},
 @{Id="half1038_last";Dim=1038;Scale=0.5;Position=-2},
 @{Id="zero500_all";Dim=500;Scale=0.0;Position=-1},
 @{Id="zero700_all";Dim=700;Scale=0.0;Position=-1},
 @{Id="zero900_all";Dim=900;Scale=0.0;Position=-1}
)
$outDir=Join-Path $repoRoot $OutputRoot; New-Item -ItemType Directory -Force -Path $outDir | Out-Null; $manifest=@(); $total=$prompts.Count*$Layers.Count*$cases.Count; $done=0
foreach($p in $prompts){foreach($layer in $Layers){foreach($case in $cases){
 $done++; $path=Join-Path (Join-Path $outDir $p.Id) ("layer_{0}_{1}.csv" -f $layer,$case.Id)
 $env:GEMMA_INT_LAYER="$layer"; $env:GEMMA_INT_DIM="$($case.Dim)"; $env:GEMMA_INT_SCALE="$($case.Scale)"; $env:GEMMA_INT_TOKEN="$($case.Position)"; $env:GEMMA_INT_LOGITS=$path
 Write-Host "[$done/$total] $($p.Id) | layer $layer | $($case.Id)"
 & $exe -m $ModelPath -p $p.Text -ngl 99; if($LASTEXITCODE -ne 0){throw "Failed: $($p.Id), layer $layer, $($case.Id)"}; if(-not(Test-Path $path)){throw "Missing logits: $path"}
 $manifest += [pscustomobject]@{PromptId=$p.Id;Layer=$layer;Case=$case.Id;Dimension=$case.Dim;Scale=$case.Scale;Position=$case.Position;File=$path}
}}}
$manifest | Export-Csv (Join-Path $outDir "manifest.csv") -NoTypeInformation -Encoding UTF8
& ".venv\Scripts\python.exe" "experiments\gguf_sae\analyse_intervention.py" --root $OutputRoot
if($LASTEXITCODE -ne 0){throw "Analysis failed."}; Write-Host "Validation complete: $outDir"
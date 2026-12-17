param(
 [string]$ModelPath = "$env:USERPROFILE\.ollama\models\blobs\sha256-7cd4618c1faf8b7233c6c906dac1694b6a47684b37b8895d470ac688520b9c01",
 [int]$Layer = 12,
 [int]$Steps = 1000
)
$ErrorActionPreference="Stop"
$root=(Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $root
$python=".venv\Scripts\python.exe"
if(!(Test-Path $python)){throw "Run start_nvidia.bat first to create the .venv."}
if(!(Test-Path $ModelPath)){throw "Local Ollama GGUF blob not found: $ModelPath"}
$llama=Join-Path $root "tools\llama.cpp"
$src=Join-Path $llama "examples\eval-callback\eval-callback.cpp"
if(!(Test-Path $src)){throw "llama.cpp build not found. Run run_capture_windows.ps1 once first."}
$captureSource=Join-Path $PSScriptRoot "capture_layer.cpp"
Copy-Item $captureSource $src -Force
# The same CMake target was previously built with the intervention callback.
# Force a clean rebuild so an older executable cannot be reused.
$sourceText=Get-Content $src -Raw
if($sourceText -notmatch "GEMMA_SAE_OUTPUT_PREFIX" -or $sourceText -match "Set GEMMA_INT_LOGITS"){
 throw "The eval-callback source is not the local activation-capture source. Refusing to run a stale executable."
}
Remove-Item (Join-Path $llama "build\bin\Release\llama-eval-callback.exe") -Force -ErrorAction SilentlyContinue
Remove-Item (Join-Path $llama "build\bin\llama-eval-callback.exe") -Force -ErrorAction SilentlyContinue
Remove-Item Env:\GEMMA_INT_LOGITS -ErrorAction SilentlyContinue
cmake --build (Join-Path $llama "build") --config Release --target llama-eval-callback --clean-first --parallel
if($LASTEXITCODE -ne 0){throw "Could not clean-build local activation capture callback."}
$exeCandidates=@((Join-Path $llama "build\bin\Release\llama-eval-callback.exe"),(Join-Path $llama "build\bin\llama-eval-callback.exe"))
$exe=$exeCandidates|Where-Object{Test-Path $_}|Select-Object -First 1
if(!$exe){throw "llama-eval-callback.exe not found after build."}
$out=Join-Path $root "sae_runs\subject_dinosaurs"
New-Item -ItemType Directory -Force $out|Out-Null
$subject=@(
"Dinosaurs lived millions of years ago.",
"Tyrannosaurus rex was a large theropod dinosaur.",
"Triceratops had three facial horns and a large frill.",
"Fossils help paleontologists reconstruct dinosaur anatomy.",
"Some dinosaurs had feathers.",
"The Jurassic period included many dinosaur species.",
"A herbivorous dinosaur fed on plants.",
"Paleontologists study dinosaur footprints and fossilised bones.",
"The extinction of non-avian dinosaurs changed ecosystems.",
"Compare sauropods and theropods.",
"How did dinosaurs reproduce and care for their young?",
"Which dinosaurs were adapted for flight or gliding?"
)
$control=@(
"The ocean contains many different species of fish.",
"A modern city uses roads, railways and public transport.",
"The human heart pumps blood around the body.",
"Python is a programming language used for data analysis.",
"A mountain range forms through geological processes.",
"The history of printing changed how books were produced.",
"A solar panel converts sunlight into electrical energy.",
"The rainforest contains a wide range of plant species.",
"A chef prepares a meal using fresh ingredients.",
"The planets orbit the Sun.",
"Explain how bridges distribute structural loads.",
"What causes coastal erosion along a rocky shoreline?"
)
$manifest=@()
foreach($group in @(@{name="subject";prompts=$subject},@{name="control";prompts=$control})){
 $i=0
 foreach($prompt in $group.prompts){
  $i++;$id="{0}_{1:D2}" -f $group.name,$i
  $dir=Join-Path $out $id;New-Item -ItemType Directory -Force $dir|Out-Null
  $prefix=Join-Path $dir "layer"
  $env:GEMMA_SAE_LAYER="$Layer";$env:GEMMA_SAE_OUTPUT_PREFIX=$prefix
  Write-Host "Capturing $id..."
  & $exe -m $ModelPath -p $prompt -ngl 99
  if($LASTEXITCODE -ne 0){throw "Capture failed for $id"}
  $manifest+=@{id=$id;group=$group.name;prompt=$prompt;layer=$Layer}
 }
}
$manifest|ConvertTo-Json -Depth 5|Set-Content (Join-Path $out "manifest.json") -Encoding UTF8
Write-Host "Training local GGUF SAE on CUDA when available..."
& $python "experiments\gguf_sae\train_subject_sae.py" --root "sae_runs/subject_dinosaurs" --steps $Steps
if($LASTEXITCODE -ne 0){throw "Local subject SAE training failed."}
Write-Host "Finished. Results: $out\subject_sae.json"

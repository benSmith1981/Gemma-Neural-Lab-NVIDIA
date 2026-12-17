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
# Copying the capture callback updates the source timestamp. CMake can then
# rebuild only the changed target/dependencies; avoid --clean-first because
# that recompiles the entire llama.cpp CUDA dependency tree on every run.
$sourceText=Get-Content $src -Raw
if($sourceText -notmatch "GEMMA_SAE_OUTPUT_PREFIX" -or $sourceText -match "Set GEMMA_INT_LOGITS"){
 throw "The eval-callback source is not the local activation-capture source. Refusing to run a stale executable."
}
Remove-Item Env:\GEMMA_INT_LOGITS -ErrorAction SilentlyContinue
Write-Host "BUILDING: llama.cpp activation-capture callback (incremental build)..."
cmake --build (Join-Path $llama "build") --config Release --target llama-eval-callback --parallel
if($LASTEXITCODE -ne 0){throw "Could not build local activation capture callback."}
$exeCandidates=@((Join-Path $llama "build\bin\Release\llama-eval-callback.exe"),(Join-Path $llama "build\bin\llama-eval-callback.exe"))
$exe=$exeCandidates|Where-Object{Test-Path $_}|Select-Object -First 1
if(!$exe){throw "llama-eval-callback.exe not found after build."}
$out=Join-Path $root "sae_runs\general_concepts"
New-Item -ItemType Directory -Force $out|Out-Null
$subject=@(
"A historic city developed beside a major river.",
"People travelled to a coastal town for a holiday.",
"The local museum displayed paintings and archaeological objects.",
"A university opened a new science and engineering building.",
"A mountain village depends on tourism during the summer.",
"A region is known for its music, food and architecture.",
"The railway connected the town with nearby communities.",
"A national park protects rare plants and wildlife.",
"Scientists studied the effects of climate change.",
"A software developer built a search engine using Python.",
"The computer network connects devices across several buildings.",
"An engineer designed a bridge across the estuary.",
"The hospital introduced a new patient booking system.",
"A football team prepared for an important cup match.",
"A musician composed a piece for a string quartet.",
"The local economy changed after a new factory opened.",
"Historians examined documents from the nineteenth century.",
"A family planned a walking holiday in the mountains.",
"The library organised an exhibition about local history.",
"Researchers investigated how people learn new languages.",
"A chef prepared a traditional meal using seasonal ingredients.",
"The council discussed improvements to public transport.",
"An astronomer observed a distant galaxy through a telescope.",
"Students created a database for a college project."
)
$control=@(
"A dog slept quietly beside the fireplace.",
"The recipe required flour, yeast, water and salt.",
"A violinist practised scales before the evening concert.",
"The washing machine completed its cycle.",
"A red kite circled above the open field.",
"The mechanic replaced a worn bicycle chain.",
"Several stars were visible after sunset.",
"The goalkeeper caught the ball near the goal line.",
"A cup of tea cooled on the kitchen table.",
"The parcel arrived earlier than expected.",
"The garden needed watering during the dry weather.",
"A small boat moved slowly across the lake.",
"The clock stopped working during the night.",
"A child arranged colourful blocks on the floor.",
"The printer ran out of paper halfway through the job.",
"The cat watched a bird through the window.",
"The train doors closed before departure.",
"A baker decorated a chocolate cake.",
"The phone battery needed to be recharged.",
"The rain made the pavement slippery.",
"A painter mixed blue and yellow paint.",
"The shop closed its doors at the end of the day.",
"A runner tied their shoelaces before the race.",
"The kettle boiled while breakfast was prepared."
)
Write-Host "CAPTURE: starting 24 subject/control prompts..."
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
Write-Host "TRAINING: local GGUF SAE on CUDA when available..."
& $python "experiments\gguf_sae\train_subject_sae.py" --root "sae_runs/subject_dinosaurs" --steps $Steps
if($LASTEXITCODE -ne 0){throw "Local subject SAE training failed."}
Write-Host "Finished. Results: $out\subject_sae.json"

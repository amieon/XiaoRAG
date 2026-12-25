[CmdletBinding()]
param(
    [switch]$Resume,
    [switch]$WithJudge
)

# v3 full-116 combined pipeline run (paid model API calls in main run unless already completed).
# Safe behaviors:
# - Verifies frozen task SHA256, index/model paths and XIAORAG_LLM_API_KEY before any API call.
# - If main run already completed 116/116, skips main model calls entirely (never re-bills finished tasks).
# - If main run dir has partial runs.jsonl, auto-resumes from prefix with identical frozen config.
# - Deterministic score runs only if scores.jsonl is missing.
# - LLM judge runs ONLY when -WithJudge is passed, and always uses idempotent --resume cache.
# - Offline comparison runs for free and never overwrites an existing comparison directory.

$ErrorActionPreference = "Stop"
$rootDir = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $rootDir

$tasksPath = "outputs\eval\mmlong-exp-116\tasks.jsonl"
$manifestPath = "outputs\eval\mmlong-exp-116\manifest.json"
$baselineRunDir = "outputs\eval\mmlong-exp-116-v2-run"
$baselineScoreDir = "outputs\eval\mmlong-exp-116-v2-score"
$baselineJudgeDir = "outputs\eval\mmlong-exp-116-v2-judge"

$runDir = "outputs\eval\mmlong-v3-full116-run-v1"
$scoreDir = "outputs\eval\mmlong-v3-full116-score-v1"
$judgeDir = "outputs\eval\mmlong-v3-full116-judge-v1"

# ---- Preflight (zero API calls) ----
if ([string]::IsNullOrWhiteSpace($env:XIAORAG_LLM_API_KEY)) {
    throw "Missing environment variable XIAORAG_LLM_API_KEY. Set it in this PowerShell session first."
}
foreach ($p in @(
    $tasksPath, $manifestPath, "var\mmlong-exp-116-bgem3\unit-index", "models\bge-m3",
    "var\mmlong-exp-116-v2\parsed\documents", $baselineRunDir, $baselineScoreDir
)) {
    if (-not (Test-Path $p)) { throw "Preflight missing path: $p" }
}
if ($WithJudge -and -not (Test-Path (Join-Path $baselineJudgeDir "judge.jsonl"))) {
    throw "Preflight missing baseline judge.jsonl in $baselineJudgeDir"
}
if (Test-Path $scoreDir) {
    $scoreItems = Get-ChildItem -Force $scoreDir
    if ($scoreItems.Count -gt 0 -and -not (Test-Path (Join-Path $scoreDir "scores.jsonl"))) {
        throw "Score dir exists and is non-empty but scores.jsonl missing: $scoreDir (choose a clean dir or remove partial artifacts manually)"
    }
}

& .\.venv\Scripts\python.exe -c "import hashlib,json,pathlib; d=pathlib.Path('outputs/eval/mmlong-exp-116'); m=json.loads((d/'manifest.json').read_text(encoding='utf-8')); assert m.get('schema_version')=='eval-task-set-manifest.v1'; assert hashlib.sha256((d/'tasks.jsonl').read_bytes()).hexdigest()==m['task_set_sha256'], 'task_set_sha256 mismatch'; print('Preflight frozen task hash OK, task_count =', m['task_count'])"
if ($LASTEXITCODE -ne 0) { throw "Preflight frozen task hash check failed" }

# ---- 1. Main run ----
$runManifestPath = Join-Path $runDir "run-manifest.json"
$runCompleted = $false
if (Test-Path $runManifestPath) {
    $rm = Get-Content -Raw $runManifestPath | ConvertFrom-Json
    if ($rm.status -eq "completed" -and [int]$rm.completed_tasks -eq 116) {
        $runCompleted = $true
    }
}

$runArgs = @(
    "--tasks", $tasksPath,
    "--task-manifest", $manifestPath,
    "--index", "var\mmlong-exp-116-bgem3\unit-index",
    "--output-dir", $runDir,
    "--retrieval-backend", "local_hybrid",
    "--principal", "group:engineering",
    "--accept-quality", "unknown",
    "--base-url", "https://api.deepseek.com/v1",
    "--model", "deepseek-flash",
    "--timeout", "180",
    "--max-replan-rounds", "1",
    "--max-refill-rounds", "2",
    "--max-top-k", "10",
    "--max-candidate-k", "50",
    "--max-context-budget-chars", "20000",
    "--max-model-calls", "24",
    "--max-model-tokens", "300000",
    "--max-search-calls", "24",
    "--evidence-view-chars", "20000",
    "--planner-max-tokens", "2400",
    "--reviewer-max-tokens", "16384",
    "--answer-max-tokens", "8192",
    "--direct-plan",
    "--concise-answers",
    "--vision-final-open",
    "--vision-page-root", "var\mmlong-exp-116-v2\parsed\documents",
    "--vision-max-crops", "4",
    "--vision-max-pages", "2",
    "--vision-cascade-mode", "b",
    "--vision-cascade-max-images", "10",
    "--vision-cascade-max-calls", "24",
    "--vision-cascade-max-verifier-calls", "2",
    "--vision-cascade-max-tokens", "1600",
    "--vision-cascade-unresolved", "keep_original",
    "--neighbor-expansion", "auto",
    "--evidence-synthesis", "off",
    "--evidence-synthesis-max-tokens", "1600",
    "--answer-context-page-delivery", "conservative_append"
)

if ($runCompleted) {
    Write-Host "Main run already completed 116/116: $runDir. Skipping main model calls."
} else {
    $useResume = $Resume -or (Test-Path (Join-Path $runDir "runs.jsonl"))
    if ($useResume) {
        $runArgs += "--resume"
        Write-Host "Main run will auto-resume from completed task prefix in $runDir"
    } else {
        Write-Host "Main run starting fresh into $runDir (116 tasks, paid model API calls)"
    }
    & .\.venv\Scripts\python.exe scripts\eval\run_xiaorag.py @runArgs
    if ($LASTEXITCODE -ne 0) {
        throw "v3 main run failed with exit code $LASTEXITCODE. Completed tasks are checkpointed on disk; rerun this exact command to auto-resume without re-running completed tasks."
    }
}

# ---- 2. Deterministic scoring (free, offline) ----
if (Test-Path (Join-Path $scoreDir "scores.jsonl")) {
    Write-Host "Deterministic score already exists, skipping: $scoreDir"
} else {
    & .\.venv\Scripts\python.exe scripts\eval\score_run.py --tasks $tasksPath --task-manifest $manifestPath --runs (Join-Path $runDir "runs.jsonl") --output-dir $scoreDir --top-k 10
    if ($LASTEXITCODE -ne 0) { throw "Deterministic scoring failed, exit code $LASTEXITCODE" }
}

# ---- 3. Optional LLM judge (only with -WithJudge; idempotent cache resume) ----
if ($WithJudge) {
    & .\.venv\Scripts\python.exe scripts\eval\judge_answers.py --tasks $tasksPath --task-manifest $manifestPath --runs (Join-Path $runDir "runs.jsonl") --output-dir $judgeDir --base-url https://api.deepseek.com/v1 --model deepseek-flash --resume
    if ($LASTEXITCODE -ne 0) { throw "LLM judge failed with exit code $LASTEXITCODE (rerun with -WithJudge to resume judge cache)" }
}

# ---- 4. Free offline comparison vs v2 116 baseline ----
$cmpBase = if ($WithJudge) { "outputs\eval\mmlong-v3-full116-comparison-judged-v1" } else { "outputs\eval\mmlong-v3-full116-comparison-v1" }
$finalCmpDir = $cmpBase
if (Test-Path $finalCmpDir) {
    $finalCmpDir = $cmpBase + "-" + (Get-Date -Format "yyyyMMdd-HHmmss")
}
$cmpArgs = @(
    "scripts\eval\compare_full_runs.py",
    "--tasks", $tasksPath,
    "--baseline-score", $baselineScoreDir,
    "--baseline-judge", $baselineJudgeDir,
    "--baseline-run", $baselineRunDir,
    "--new-score", $scoreDir,
    "--new-run", $runDir,
    "--output-dir", $finalCmpDir
)
if ($WithJudge) { $cmpArgs += @("--new-judge", $judgeDir) }
& .\.venv\Scripts\python.exe @cmpArgs
if ($LASTEXITCODE -ne 0) {
    Write-Warning "Offline comparison failed; main runs and scores are already saved on disk and can be compared manually for free."
} else {
    Write-Host "Offline comparison saved to: $finalCmpDir"
}

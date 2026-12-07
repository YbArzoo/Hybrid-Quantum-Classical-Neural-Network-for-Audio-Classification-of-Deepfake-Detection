# Phase 7: rerun every final result from committed code into a fresh folder, then compare with docs\RESULTS.md.
#   powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1 [-LaRoot <ASVspoof 2019 LA folder>] [-Out rerun]
# About 4.5 h on an RTX 3060. results\ and figures\ are never touched (HQCNN_OUT sends everything to -Out).
# Embedding extraction (Phase 2 dev, Phase 6 conditions) is not rerun: its outputs are frozen inputs, verified by
# sha256 against results\inputs_manifest.json. The audio is read only by the two Phase 2 checks.
param([string]$LaRoot = "D:\BRACU\ALL BRAC STUFF\THESIS\AVS Spoof LA\LA", [string]$Out = "rerun")
$ErrorActionPreference = "Continue"  # failures are caught by exit code; PS 5.1 would treat python's stderr as an error
Set-Location (Split-Path $PSScriptRoot)
$py = (Resolve-Path ".venv\Scripts\python.exe").Path
if (git status --porcelain -- . ":!results") { throw "uncommitted code changes: commit first so every JSON records a clean commit" }
if (Test-Path $Out) { throw "$Out exists: delete it or pass -Out <new folder>" }
$env:HQCNN_OUT = (New-Item -ItemType Directory $Out).FullName

function Invoke-Step {
    Write-Host "`n=== $args  ($(Get-Date -Format HH:mm:ss))"
    & $py @args
    if ($LASTEXITCODE) { throw "step failed (exit $LASTEXITCODE): $args" }
}

Invoke-Step scripts\freeze.py verify
Invoke-Step -m pytest -q
Invoke-Step scripts\phase1_audit.py
Invoke-Step scripts\phase2_check_la.py $LaRoot
Invoke-Step scripts\phase2_extract.py check $LaRoot
Invoke-Step scripts\phase3_sweep.py
Invoke-Step scripts\phase3_eval.py
Invoke-Step scripts\phase3b_variants.py sweep
Invoke-Step scripts\phase3b_variants.py eval
Invoke-Step scripts\phase4_torch_baselines.py sweep
Invoke-Step scripts\phase4_torch_baselines.py eval
Invoke-Step scripts\phase4_l1_curves.py
Invoke-Step scripts\phase4_per_attack.py $LaRoot
Invoke-Step scripts\phase4_plot.py
Invoke-Step scripts\phase5_shots.py train
Invoke-Step scripts\phase5_shots.py eval
Invoke-Step scripts\phase6_robustness.py eval
Invoke-Step scripts\freeze.py report

Write-Host "`n=== compare with the frozen results"
$same = $true
foreach ($f in @("docs\RESULTS.md", "figures\params_vs_eer.csv", "figures\eer_vs_shots.csv")) {
    git --no-pager diff --no-index --word-diff $f (Join-Path $Out $f)
    if ($LASTEXITCODE) { $same = $false }
}
if ($same) { Write-Host "REPRODUCED: RESULTS.md and figure data are identical" } else { Write-Host "DIFFERENCES above" }

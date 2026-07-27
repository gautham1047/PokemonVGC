# Launches Phase 1 training against the max-base-power (maxbp) scripted opponent.
# Requires the local Showdown server to be running first:
#   node pokemon-showdown start --no-security
#
# Usage (from anywhere):
#   powershell -File vgc\train_maxbp.ps1
#   powershell -File vgc\train_maxbp.ps1 --updates 200      # extra args override defaults
#
# To run detached in the background from PowerShell:
#   Start-Process powershell -ArgumentList '-File','vgc\train_maxbp.ps1' -WindowStyle Hidden

param([Parameter(ValueFromRemainingArguments = $true)] $ExtraArgs)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot           # repo root (parent of vgc/)
$py = Join-Path $root ".venv\Scripts\python.exe"
$env:PYTHONPATH = $root

# Defaults to gen9ou with the fixed archetype team pool (see vgc/teams.py).
# Thorough settings: bigger batches (lower-variance gradients) + 100-battle evals.
# ~6k episodes; gen9ou battles run longer than randombattle, so watch the ep/s it prints.
& $py -m vgc.train --opponent maxbp `
    --updates 250 --episodes-per-update 20 `
    --eval-every 25 --eval-episodes 100 --seed 0 @ExtraArgs

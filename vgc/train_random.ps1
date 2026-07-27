# Launches Phase 1 training against the random scripted opponent (control run).
# Same "thorough" config as train_maxbp.ps1, so results are directly comparable.
# Requires the local Showdown server running:  node pokemon-showdown start --no-security
#
# Usage (from anywhere):
#   powershell -File vgc\train_random.ps1
#   powershell -File vgc\train_random.ps1 --updates 100      # extra args override defaults

param([Parameter(ValueFromRemainingArguments = $true)] $ExtraArgs)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot           # repo root (parent of vgc/)
$py = Join-Path $root ".venv\Scripts\python.exe"
$env:PYTHONPATH = $root

# Defaults to gen9ou with the fixed archetype team pool (see vgc/teams.py).
# Thorough settings matching train_maxbp.ps1: ~6k episodes.
& $py -m vgc.train --opponent random `
    --updates 250 --episodes-per-update 20 `
    --eval-every 25 --eval-episodes 100 --seed 0 @ExtraArgs

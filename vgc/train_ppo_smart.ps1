# Launches PPO training against the type-aware `smart` opponent (gen9ou + team pool).
# The pivot from maxbp (Option A): a stronger teacher that can't be beaten by merely
# exploiting type-blindness. Requires the local Showdown server running:
#   node pokemon-showdown start --no-security
#
# Usage:
#   powershell -File vgc\train_ppo_smart.ps1
#   powershell -File vgc\train_ppo_smart.ps1 --entropy-coef 0.005   # extra args override

param([Parameter(ValueFromRemainingArguments = $true)] $ExtraArgs)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $root ".venv\Scripts\python.exe"
$env:PYTHONPATH = $root

# Same stable config as the maxbp run (40-ep rollout + KL early-stopping) for a clean
# apples-to-apples comparison of the two teachers.
& $py -m vgc.train_ppo --opponent smart --format gen9ou `
    --updates 250 --episodes-per-update 40 `
    --eval-every 25 --eval-episodes 100 --seed 0 @ExtraArgs

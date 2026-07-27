# Launches PPO training against the max-base-power opponent (gen9ou + team pool).
# The PPO upgrade from REINFORCE; compare its held-out win rate against the ~0.50
# REINFORCE baseline. Requires the local Showdown server running:
#   node pokemon-showdown start --no-security
#
# Usage:
#   powershell -File vgc\train_ppo_maxbp.ps1
#   powershell -File vgc\train_ppo_maxbp.ps1 --entropy-coef 0.005   # extra args override

param([Parameter(ValueFromRemainingArguments = $true)] $ExtraArgs)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $root ".venv\Scripts\python.exe"
$env:PYTHONPATH = $root

# Bigger rollout (40 eps) + KL early-stopping (default --target-kl 0.03) for stability.
& $py -m vgc.train_ppo --opponent maxbp --format gen9ou `
    --updates 250 --episodes-per-update 40 `
    --eval-every 25 --eval-episodes 100 --seed 0 @ExtraArgs

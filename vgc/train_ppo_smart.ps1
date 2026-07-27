# Launches PPO training against the type-aware `smart` opponent (gen9ou + team pool).
# The pivot from maxbp (Option A): a stronger teacher that can't be beaten by merely
# exploiting type-blindness. Requires the local Showdown server running:
#   node pokemon-showdown start --no-security
#
# Warm-starts from benchmark_v1.pt (the 0.74 maxbp model) rather than from scratch --
# its action ranking is already close to what `smart` rewards, so this fine-tunes.
# Also benchmarks net-vs-net against that same frozen model each eval (Option B, held-out),
# so the honest progress signal is reported in the SAME run as training (A + B together).
#
# Usage:
#   powershell -File vgc\train_ppo_smart.ps1
#   powershell -File vgc\train_ppo_smart.ps1 --entropy-coef 0.005   # extra args override

param([Parameter(ValueFromRemainingArguments = $true)] $ExtraArgs)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $root ".venv\Scripts\python.exe"
$env:PYTHONPATH = $root
$bench = Join-Path $root "checkpoints\benchmark_v1.pt"

# Same stable config as the maxbp run (40-ep rollout + KL early-stopping).
& $py -m vgc.train_ppo --opponent smart --format gen9ou `
    --init $bench --benchmark-ckpt $bench `
    --updates 250 --episodes-per-update 40 `
    --eval-every 25 --eval-episodes 100 --seed 0 @ExtraArgs

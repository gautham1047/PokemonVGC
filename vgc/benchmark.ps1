# Runs the held-out benchmark battery (Option B) on a checkpoint. Never trained against.
# Requires the local Showdown server running:
#   node pokemon-showdown start --no-security
#
# Usage:
#   powershell -File vgc\benchmark.ps1 checkpoints\<run>.pt
#   powershell -File vgc\benchmark.ps1 checkpoints\<new>.pt --frozen checkpoints\<old>.pt

param(
    [Parameter(Mandatory = $true, Position = 0)] $Ckpt,
    [Parameter(ValueFromRemainingArguments = $true)] $ExtraArgs
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $root ".venv\Scripts\python.exe"
$env:PYTHONPATH = $root

& $py -m vgc.benchmark --ckpt $Ckpt --episodes 200 @ExtraArgs

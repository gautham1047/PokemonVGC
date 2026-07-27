# PokemonVGC

A reinforcement-learning agent for competitive Pokémon (Gen 9), trained by self-play
and against scripted opponents on a local Pokémon Showdown server. It starts with
**singles** battles, using a state/network design intended to transfer to **VGC
doubles** later.

## Idea

- **Simulator:** Pokémon Showdown, run locally, driven through [`poke-env`](https://github.com/hsahovic/poke-env).
- **State:** each battle is encoded as a *set of per-Pokémon tokens* + a global field
  vector, so the learned representation transfers from singles to doubles (only the
  number of active Pokémon changes).
- **Agent:** a small policy/value network (shared per-Pokémon encoder → permutation-
  invariant pooling → masked action head) trained with a REINFORCE + value baseline
  loop and sparse win/loss reward.

## Setup

Requires **Python 3.11+** and **Node.js**.

```bash
# 1. Python environment + dependencies
python -m venv .venv
# Windows:  .venv\Scripts\activate     |  macOS/Linux:  source .venv/bin/activate
pip install poke-env torch

# 2. Local Showdown server (clone once, then run each session)
git clone https://github.com/smogon/pokemon-showdown.git
cd pokemon-showdown && npm install
node pokemon-showdown start --no-security
```

## Train

From the repo root, with the Showdown server running:

```bash
# PowerShell needs the repo root on PYTHONPATH:
#   $env:PYTHONPATH = (Get-Location)
python -m vgc.train --opponent random     # or: --opponent maxbp
```

Checkpoints are written to `checkpoints/`.

## Layout

- `vgc/` — state encoding, model, scripted opponents, and the training loop.
- `scripts/` — standalone sanity checks (example battle, per-turn state logging, env stub).

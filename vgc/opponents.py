"""Scripted opponents for the learner to train/eval against.

The learner is agent1 in the parallel env; we supply agent2's action each step. These
are deliberately simple heuristics (the "opponent floor" from project_plan.md).
"""

import numpy as np
from poke_env.environment.singles_env import SinglesEnv
from poke_env.player.player import Player


def random_action(mask, rng):
    legal = np.flatnonzero(mask)
    return np.int64(rng.choice(legal)) if legal.size else np.int64(-2)


def maxbp_action(battle, mask, rng):
    """Max-base-power move if possible, else a random legal action."""
    if battle is not None and battle.active_pokemon is not None and battle.available_moves:
        best = max(battle.available_moves, key=lambda m: m.base_power or 0)
        try:
            a = int(SinglesEnv.order_to_action(
                Player.create_order(best), battle, fake=False, strict=False))
            if 0 <= a < len(mask) and mask[a]:
                return np.int64(a)
        except Exception:
            pass
    return random_action(mask, rng)


def opponent_action(kind, battle, mask, rng):
    if kind == "maxbp":
        return maxbp_action(battle, mask, rng)
    return random_action(mask, rng)

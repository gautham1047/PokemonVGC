"""Scripted opponents for the learner to train/eval against.

The learner is agent1 in the parallel env; we supply agent2's action each step. These
are deliberately simple heuristics (the "opponent floor" from project_plan.md), ordered
by strength:
  - random : uniform legal action.
  - maxbp  : highest base-power move, TYPE-BLIND (ignores effectiveness).
  - smart  : type-aware -- highest base_power x effectiveness x STAB, and switches out of
             a clearly bad matchup. This is the honest teacher/benchmark: beating maxbp
             only requires exploiting its type-blindness, so a real policy must also beat
             smart. (Option A in progress.md.)
"""

import numpy as np
from poke_env.environment.singles_env import SinglesEnv
from poke_env.player.player import Player


def random_action(mask, rng):
    legal = np.flatnonzero(mask)
    return np.int64(rng.choice(legal)) if legal.size else np.int64(-2)


def _order_to_action(order, battle, mask, rng):
    """Translate a poke-env order to a legal action index, else fall back to random."""
    try:
        a = int(SinglesEnv.order_to_action(order, battle, fake=False, strict=False))
        if 0 <= a < len(mask) and mask[a]:
            return np.int64(a)
    except Exception:
        pass
    return random_action(mask, rng)


def maxbp_action(battle, mask, rng):
    """Max-base-power move if possible, else a random legal action."""
    if battle is not None and battle.active_pokemon is not None and battle.available_moves:
        best = max(battle.available_moves, key=lambda m: m.base_power or 0)
        return _order_to_action(Player.create_order(best), battle, mask, rng)
    return random_action(mask, rng)


def _safe_mult(defender, type_or_move) -> float:
    """defender.damage_multiplier(...) in {0,.25,.5,1,2,4}, guarded (1.0 on typeless)."""
    if defender is None or type_or_move is None:
        return 1.0
    try:
        return float(defender.damage_multiplier(type_or_move))
    except Exception:
        return 1.0


def _move_score(move, attacker, defender) -> float:
    """A damage proxy the type-blind maxbp lacks: base_power x effectiveness x STAB."""
    bp = move.base_power or 0
    if bp <= 0:
        return 0.0
    stab = 1.5 if (attacker is not None and move.type is not None
                   and move.type in attacker.types) else 1.0
    return bp * _safe_mult(defender, move) * stab


def _incoming_multiplier(mon, attacker) -> float:
    """Worst-case type multiplier the attacker's STAB types deal to `mon` (how hard we're
    hit if we stay in). Drives the switch decision."""
    if mon is None or attacker is None:
        return 1.0
    mults = [_safe_mult(mon, t) for t in attacker.types if t is not None]
    return max(mults) if mults else 1.0


def smart_action(battle, mask, rng):
    """Type-aware move choice + switch out of a clearly losing matchup."""
    if battle is None or battle.active_pokemon is None:
        return random_action(mask, rng)
    me = battle.active_pokemon
    enemy = battle.opponent_active_pokemon

    best_move, best_score = None, -1.0
    for mv in battle.available_moves:
        s = _move_score(mv, me, enemy)
        if s > best_score:
            best_score, best_move = s, mv

    # Switch only when we're clearly on the wrong side: the enemy hits us super-effectively
    # AND our best move can't hit back super-effectively, AND a bench mon takes less. Kept
    # conservative so the bot doesn't loop switches or play passively.
    incoming = _incoming_multiplier(me, enemy)
    if battle.available_switches and incoming >= 2.0:
        best_eff = _safe_mult(enemy, best_move) if best_move is not None else 0.0
        if best_eff <= 1.0:
            cand = min(battle.available_switches,
                       key=lambda s: _incoming_multiplier(s, enemy))
            if _incoming_multiplier(cand, enemy) < incoming:
                return _order_to_action(Player.create_order(cand), battle, mask, rng)

    if best_move is not None:
        return _order_to_action(Player.create_order(best_move), battle, mask, rng)
    return random_action(mask, rng)


def opponent_action(kind, battle, mask, rng):
    if kind == "maxbp":
        return maxbp_action(battle, mask, rng)
    if kind == "smart":
        return smart_action(battle, mask, rng)
    return random_action(mask, rng)

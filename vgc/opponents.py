"""Scripted opponents for the learner to train/eval against.

The learner is agent1 in the parallel env; we supply agent2's action each step. These
are deliberately simple heuristics (the "opponent floor" from project_plan.md), ordered
by strength:
  - random     : uniform legal action.
  - maxbp      : highest base-power move, TYPE-BLIND (ignores effectiveness).
  - type-aware : highest base_power x effectiveness x STAB, and switches out of a clearly
                 bad matchup (DEFENSIVE switching only). Beating maxbp only needs exploiting
                 type-blindness, so a real policy must also beat this.
  - speed-aware: type-aware PLUS (a) OFFENSIVE switching -- swap to a benched mon whose best
                 move beats the active's best by a margin TAU (threshold avoids churn), and
                 (b) SPEED awareness -- base-stat speed decides who moves first, used to avoid
                 sending a slower, weak mon into a strong attacker. The strongest OWN heuristic.
  - heuristic  : poke-env's own `SimpleHeuristicsPlayer` -- a community-standard open-source
                 bot, stronger than the above (damage-ratio estimation from stats, setup /
                 hazard / anti-hazard moves, matchup-based switching, tera). Ported for free:
                 its `choose_singles_move` is a static method, so we call it directly on our
                 battle2 (no websocket client) and convert its order to an action index.

These are used both singly (--opponent) and as members of a weighted training mixture
(see train_ppo). opponent_action(kind, ...) is the scripted dispatch.
"""

import numpy as np
from poke_env.environment.singles_env import SinglesEnv
from poke_env.player.baselines import SimpleHeuristicsPlayer
from poke_env.player.player import Player

TAU = 0.4  # offensive-switch margin: a bench mon must beat the active's best move by this
           # fraction to be worth the free turn a switch costs.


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


def _best_move_score(mon, defender) -> float:
    """Best _move_score over `mon`'s known moves vs `defender` (0 if none)."""
    if mon is None or not mon.moves:
        return 0.0
    return max((_move_score(mv, mon, defender) for mv in mon.moves.values()), default=0.0)


def _incoming_multiplier(mon, attacker) -> float:
    """Worst-case type multiplier the attacker's STAB types deal to `mon` (how hard we're
    hit if we stay in). Drives switch decisions."""
    if mon is None or attacker is None:
        return 1.0
    mults = [_safe_mult(mon, t) for t in attacker.types if t is not None]
    return max(mults) if mults else 1.0


def _spe(mon) -> float:
    """Estimated speed: base spe x boost-stage multiplier. Base stats are all we reliably
    know for the opponent (no EV/IV info), which is enough to compare who's faster."""
    if mon is None:
        return 0.0
    base = (mon.base_stats or {}).get("spe", 0) or 0
    st = (mon.boosts or {}).get("spe", 0)
    mult = (2 + st) / 2 if st >= 0 else 2 / (2 - st)
    return base * mult


def type_aware_action(battle, mask, rng):
    """Type-aware move choice + DEFENSIVE switch out of a clearly losing matchup."""
    if battle is None or battle.active_pokemon is None:
        return random_action(mask, rng)
    me = battle.active_pokemon
    enemy = battle.opponent_active_pokemon

    best_move, best_score = None, -1.0
    for mv in battle.available_moves:
        s = _move_score(mv, me, enemy)
        if s > best_score:
            best_score, best_move = s, mv

    # Switch only when clearly on the wrong side: enemy hits us >=2x super-effectively AND
    # our best move can't hit back super-effectively AND a bench mon takes less. Conservative
    # so it doesn't loop switches or play passively.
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


def speed_aware_action(battle, mask, rng):
    """type-aware + OFFENSIVE damage-threshold switching + SPEED awareness."""
    if battle is None or battle.active_pokemon is None:
        return random_action(mask, rng)
    me = battle.active_pokemon
    enemy = battle.opponent_active_pokemon

    best_move, best_score = None, -1.0
    for mv in battle.available_moves:
        s = _move_score(mv, me, enemy)
        if s > best_score:
            best_score, best_move = s, mv

    # 1) Defensive switch (same rule as type-aware): we're being hit super-effectively and
    #    can't answer in kind -> retreat to whoever takes the least.
    incoming = _incoming_multiplier(me, enemy)
    if battle.available_switches and incoming >= 2.0:
        best_eff = _safe_mult(enemy, best_move) if best_move is not None else 0.0
        if best_eff <= 1.0:
            cand = min(battle.available_switches,
                       key=lambda s: _incoming_multiplier(s, enemy))
            if _incoming_multiplier(cand, enemy) < incoming:
                return _order_to_action(Player.create_order(cand), battle, mask, rng)

    # 2) Offensive switch: a benched mon can hit the current enemy much harder (by margin
    #    TAU). SPEED gate: skip a candidate that is both SLOWER than the enemy and weak to it
    #    (>=2x) -- it would take a hit on entry and likely again before acting.
    if battle.available_switches:
        best_bench, best_bench_mon = -1.0, None
        for sw in battle.available_switches:
            if _incoming_multiplier(sw, enemy) >= 2.0 and _spe(sw) <= _spe(enemy):
                continue
            sc = _best_move_score(sw, enemy)
            if sc > best_bench:
                best_bench, best_bench_mon = sc, sw
        if best_bench_mon is not None and best_bench > best_score * (1.0 + TAU):
            return _order_to_action(Player.create_order(best_bench_mon), battle, mask, rng)

    if best_move is not None:
        return _order_to_action(Player.create_order(best_move), battle, mask, rng)
    return random_action(mask, rng)


def heuristic_action(battle, mask, rng):
    """poke-env's SimpleHeuristicsPlayer, called via its static decision method."""
    if battle is None or battle.active_pokemon is None:
        return random_action(mask, rng)
    try:
        order, _ = SimpleHeuristicsPlayer.choose_singles_move(battle)
        return _order_to_action(order, battle, mask, rng)
    except Exception:
        return random_action(mask, rng)


def opponent_action(kind, battle, mask, rng):
    if kind == "maxbp":
        return maxbp_action(battle, mask, rng)
    if kind == "type-aware":
        return type_aware_action(battle, mask, rng)
    if kind == "speed-aware":
        return speed_aware_action(battle, mask, rng)
    if kind == "heuristic":
        return heuristic_action(battle, mask, rng)
    return random_action(mask, rng)

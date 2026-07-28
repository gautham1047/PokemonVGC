"""poke-engine-backed singles env for fast training (additive to the poke-env stack).

Low-level, no PettingZoo/server: we own the `State` and step it. The learner is side_one;
side_two is the opponent. See poke_engine_plan.md for the turn protocol.

Action space Discrete(10): idx 0-3 = active move slots, idx 4-9 = switch to party slot 0-5.
Illegal actions are masked (pp0/disabled moves, active/fainted switch targets; force-switch
=> only switches). Move strings use LOWERCASE ids; a switch is the bare target species id.
"""

import numpy as np
import poke_engine as pe
from poke_engine import generate_instructions

from vgc.engine.teams_engine import RandomMatchup

N_MOVES = 4
N_PARTY = 6
ACTION_DIM = N_MOVES + N_PARTY  # 10


def side_lost(side) -> bool:
    return all(p.hp <= 0 for p in side.pokemon)


def _active_idx(side) -> int:
    return int(side.active_index)


def legal_actions(side, other_force_switch: bool):
    """(mask[ACTION_DIM] float32, {action_idx: move_string}). Empty mask => this side passes
    ("none") because the other side is force-switching."""
    mask = np.zeros(ACTION_DIM, dtype=np.float32)
    amap = {}
    if other_force_switch and not side.force_switch:
        return mask, amap  # pass
    ai = _active_idx(side)

    # switches to non-active, non-fainted bench
    def add_switches():
        for slot in range(min(N_PARTY, len(side.pokemon))):
            if slot != ai and side.pokemon[slot].hp > 0:
                mask[N_MOVES + slot] = 1.0
                amap[N_MOVES + slot] = side.pokemon[slot].id.lower()

    if side.force_switch:
        add_switches()
        return mask, amap

    active = side.pokemon[ai]
    dur = getattr(side, "volatile_status_durations", None)
    locked = ("lockedmove" in (side.volatile_statuses or set())) or \
             (getattr(dur, "lockedmove", 0) or 0) > 0
    moves = list(active.moves)
    for i in range(min(N_MOVES, len(moves))):
        m = moves[i]
        if m.id.lower() != "none" and m.pp > 0 and not m.disabled:
            mask[i] = 1.0
            amap[i] = m.id.lower()
    if not locked:
        add_switches()
    return mask, amap


class PokeEngineSinglesEnv:
    """Fast singles env. reset() -> State; masks() -> per-side legal; step_actions(a1, a2)."""

    def __init__(self, seed: int = 0):
        self.matchup = RandomMatchup(seed=seed)
        self.rng = np.random.default_rng(seed)
        self.state = None

    def reset(self):
        self.state = self.matchup.sample()
        return self.state

    def masks(self):
        s1, s2 = self.state.side_one, self.state.side_two
        m1, a1 = legal_actions(s1, s2.force_switch)
        m2, a2 = legal_actions(s2, s1.force_switch)
        return m1, a1, m2, a2

    def _apply(self, s1_move: str, s2_move: str):
        outs = generate_instructions(self.state, s1_move, s2_move)
        w = np.array([o.percentage for o in outs], dtype=np.float64)
        pick = outs[int(self.rng.choice(len(outs), p=w / w.sum()))]
        self.state = self.state.apply_instructions(pick)

    def step_actions(self, a1, a2, amap1, amap2):
        """a1/a2 are action indices (or None to pass). Returns (done, reward_side_one)."""
        m1 = amap1.get(a1, "none") if a1 is not None else "none"
        m2 = amap2.get(a2, "none") if a2 is not None else "none"
        self._apply(m1, m2)
        return self.terminal()

    def terminal(self):
        l1, l2 = side_lost(self.state.side_one), side_lost(self.state.side_two)
        done = l1 or l2
        reward = 0.0
        if done:
            reward = 1.0 if (l2 and not l1) else (-1.0 if (l1 and not l2) else 0.0)
        return done, reward

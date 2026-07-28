"""Observation encoding for a poke_engine.State (full-info first cut).

Mirrors the spirit of vgc/state_encoding.py (per-Pokemon tokens + global vector, with the
precomputed type-effectiveness features that were the key signal), but reads a poke_engine
State instead of a poke-env Battle. Full info for both sides (no partial observability yet).

Flat layout: [6 our tokens | 6 opp tokens | global]. Token slot 0 (each side) is the active.
"""

import numpy as np
from poke_env.data import GenData

from vgc.state_encoding import STATUS_VOCAB, TYPE_VOCAB

_TC = GenData.from_gen(9).type_chart  # _TC[DEFENDER][ATTACKER] = multiplier
_TYPE_IDX = {n: i for i, n in enumerate(TYPE_VOCAB)}
_STATUS_IDX = {n: i for i, n in enumerate(STATUS_VOCAB)}

WEATHER_VOCAB = ["rain", "sun", "sand", "hail", "snow"]
TERRAIN_VOCAB = ["electricterrain", "grassyterrain", "mistyterrain", "psychicterrain"]
_BOOST_ATTRS = ["attack_boost", "defense_boost", "special_attack_boost",
                "special_defense_boost", "speed_boost"]
_HAZARDS = ["spikes", "stealth_rock", "toxic_spikes", "sticky_web"]

TOKEN_DIM = 1 + len(STATUS_VOCAB) + len(TYPE_VOCAB) + 5 + 3 + 1  # hp,status,types,stats,flags,def-mult
N_TOKENS = 12
GLOBAL_DIM = len(WEATHER_VOCAB) + len(TERRAIN_VOCAB) + 1 + 2 * len(_BOOST_ATTRS) + 2 * len(_HAZARDS)
OBS_DIM = N_TOKENS * TOKEN_DIM + GLOBAL_DIM


def _types_up(mon):
    return [t.upper() for t in mon.types if t and t.upper() != "TYPELESS"]


def _type_mult(att_type, def_types) -> float:
    m = 1.0
    for d in def_types:
        row = _TC.get(d)
        if row is not None and att_type in row:
            m *= row[att_type]
    return m


def _worst_incoming(mon, enemy_active) -> float:
    """Max multiplier the enemy active's STAB types deal to `mon` (defensive threat)."""
    if enemy_active is None:
        return 1.0
    dts = _types_up(mon)
    ats = _types_up(enemy_active)
    if not ats:
        return 1.0
    return max((_type_mult(a, dts) for a in ats), default=1.0)


def _encode_mon(mon, is_active, is_opponent, enemy_active) -> np.ndarray:
    v = np.zeros(TOKEN_DIM, dtype=np.float32)
    off = 0
    v[off] = mon.hp / mon.maxhp if mon.maxhp else 0.0
    off += 1
    st = (mon.status or "none").upper()
    if st in _STATUS_IDX:
        v[off + _STATUS_IDX[st]] = 1.0
    off += len(STATUS_VOCAB)
    for t in _types_up(mon):
        if t in _TYPE_IDX:
            v[off + _TYPE_IDX[t]] = 1.0
    off += len(TYPE_VOCAB)
    v[off:off + 5] = np.array([mon.attack, mon.defense, mon.special_attack,
                               mon.special_defense, mon.speed], dtype=np.float32) / 500.0
    off += 5
    v[off + 0] = 1.0 if is_active else 0.0
    v[off + 1] = 1.0 if mon.hp <= 0 else 0.0
    v[off + 2] = 1.0 if is_opponent else 0.0
    off += 3
    v[off] = _worst_incoming(mon, enemy_active) / 4.0
    return v


def _ordered(side):
    """[active, ...rest] padded to 6."""
    ai = int(side.active_index)
    mons = list(side.pokemon)
    active = mons[ai]
    rest = [m for i, m in enumerate(mons) if i != ai]
    out = [active] + rest
    return out[:6] + [None] * (6 - len(out))


def _encode_global(state) -> np.ndarray:
    v = np.zeros(GLOBAL_DIM, dtype=np.float32)
    off = 0
    w = (state.weather or "none").lower()
    if w in WEATHER_VOCAB:
        v[off + WEATHER_VOCAB.index(w)] = 1.0
    off += len(WEATHER_VOCAB)
    ter = (state.terrain or "none").lower()
    if ter in TERRAIN_VOCAB:
        v[off + TERRAIN_VOCAB.index(ter)] = 1.0
    off += len(TERRAIN_VOCAB)
    v[off] = 1.0 if state.trick_room else 0.0
    off += 1
    for side in (state.side_one, state.side_two):
        for i, a in enumerate(_BOOST_ATTRS):
            v[off + i] = getattr(side, a, 0) / 6.0
        off += len(_BOOST_ATTRS)
    for side in (state.side_one, state.side_two):
        sc = side.side_conditions
        for i, h in enumerate(_HAZARDS):
            v[off + i] = min(getattr(sc, h, 0), 3) / 3.0
        off += len(_HAZARDS)
    return v


def embed_state(state) -> np.ndarray:
    """poke_engine.State -> flat float32 observation of length OBS_DIM (side_one's view)."""
    obs = np.zeros(OBS_DIM, dtype=np.float32)
    s1, s2 = state.side_one, state.side_two
    a1 = s1.pokemon[int(s1.active_index)]
    a2 = s2.pokemon[int(s2.active_index)]
    our, opp = _ordered(s1), _ordered(s2)
    for slot in range(6):
        m = our[slot]
        if m is not None:
            obs[slot * TOKEN_DIM:(slot + 1) * TOKEN_DIM] = \
                _encode_mon(m, slot == 0, False, a2)
    for j in range(6):
        slot = 6 + j
        m = opp[j]
        if m is not None:
            obs[slot * TOKEN_DIM:(slot + 1) * TOKEN_DIM] = \
                _encode_mon(m, j == 0, True, a1)
    obs[N_TOKENS * TOKEN_DIM:] = _encode_global(state)
    return obs

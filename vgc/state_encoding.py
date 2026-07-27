"""Phase 1 state encoding: battle -> a SET of per-Pokemon tokens + a global vector.

This is the *real* encoding (not the Phase-0 throwaway), and it is deliberately
designed for the singles -> doubles transition per model_upgrade_plan.md:

- The observation is a set of per-Pokemon tokens (6 ours + 6 opponent), each token a
  fixed-length feature vector describing one Pokemon's identity + state + moves. A
  shared per-Pokemon encoder (see model.py) consumes these tokens, so the learned
  "Pokemon understanding" transfers verbatim to doubles -- only the *number* of active
  tokens changes.
- Hidden opponent info is represented with explicit zeros / "not revealed" (unknown
  item/moves are simply absent), matching the partial-observability data model.
- Token slot 0 is always OUR active Pokemon (slots 0..5 ours, 6..11 opponent, opp
  active at slot 6). In doubles this generalizes to slots 0,1 = our two active. The
  model reads slot 0 directly for move selection while also pooling over all tokens.

The env packs everything into one flat float32 vector (layout documented below) so it
plays nicely with poke-env's SinglesEnv Box observation space; model.py unflattens it.

TECH-DEBT NOTE (intentional, scoped): moves are encoded per-token, but the policy head
in model.py is a flat 26-way masked head rather than a factorized per-move scorer. The
factorized head is the cleaner long-term design (see model_upgrade_plan.md) but is not
needed to validate the loop; flagged as a future upgrade, not carried into a rewrite.
"""

from typing import Optional

import numpy as np
from gymnasium.spaces import Box

from poke_env.environment.singles_env import SinglesEnv

# ---- Fixed vocabularies (order matters; do not reorder without rebuilding models) ----

TYPE_VOCAB = [
    "BUG", "DARK", "DRAGON", "ELECTRIC", "FAIRY", "FIGHTING", "FIRE", "FLYING",
    "GHOST", "GRASS", "GROUND", "ICE", "NORMAL", "POISON", "PSYCHIC", "ROCK",
    "STEEL", "WATER", "THREE_QUESTION_MARKS", "STELLAR",
]
STATUS_VOCAB = ["BRN", "FRZ", "PAR", "PSN", "SLP", "TOX"]  # FNT handled by fainted flag
BOOST_KEYS = ["atk", "def", "spa", "spd", "spe", "accuracy", "evasion"]
STAT_KEYS = ["hp", "atk", "def", "spa", "spd", "spe"]
CATEGORY_VOCAB = ["PHYSICAL", "SPECIAL", "STATUS"]
WEATHER_VOCAB = ["RAINDANCE", "SUNNYDAY", "SANDSTORM", "SNOWSCAPE", "HAIL"]
FIELD_VOCAB = [
    "ELECTRIC_TERRAIN", "GRASSY_TERRAIN", "MISTY_TERRAIN", "PSYCHIC_TERRAIN",
    "TRICK_ROOM",
]
SIDE_VOCAB = [
    "STEALTH_ROCK", "SPIKES", "TOXIC_SPIKES", "STICKY_WEB", "REFLECT",
    "LIGHT_SCREEN", "AURORA_VEIL", "TAILWIND",
]

_TYPE_IDX = {n: i for i, n in enumerate(TYPE_VOCAB)}

# ---- Dimensions ----

# bp, acc, category, type, + PRECOMPUTED type-effectiveness vs the opposing active.
# The last feature is the crux: instead of forcing the net to learn the 18x18 type
# chart from raw type one-hots + sparse reward (a hard cross-token multiplicative
# function), we hand it the answer -- damage_multiplier(move) vs the current opponent
# active -- as a scalar. It is opponent-relative and recomputed every turn.
MOVE_DIM = 1 + 1 + len(CATEGORY_VOCAB) + len(TYPE_VOCAB) + 1
MOVES_PER_MON = 4
TOKEN_DIM = (
    1                      # hp fraction
    + len(STATUS_VOCAB)    # status one-hot
    + len(BOOST_KEYS)      # boosts / 6
    + len(STAT_KEYS)       # base stats / 200
    + len(TYPE_VOCAB)      # types multi-hot
    + 4                    # flags: is_active, is_fainted, is_opponent, is_revealed
    + 1                    # defensive: worst-case incoming multiplier vs opposing active
    + MOVES_PER_MON * MOVE_DIM
)
N_OUR = 6
N_OPP = 6
N_TOKENS = N_OUR + N_OPP
GLOBAL_DIM = len(WEATHER_VOCAB) + len(FIELD_VOCAB) + 2 * len(SIDE_VOCAB) + 1  # +turn

TOKENS_LEN = N_TOKENS * TOKEN_DIM
PRESENCE_LEN = N_TOKENS
OBS_DIM = TOKENS_LEN + PRESENCE_LEN + GLOBAL_DIM

# Layout offsets into the flat observation vector.
OFF_TOKENS = 0
OFF_PRESENCE = TOKENS_LEN
OFF_GLOBAL = TOKENS_LEN + PRESENCE_LEN

# gen9 singles action space (see SinglesEnv): 6 switches + 4 moves x 5 gimmick variants.
ACTION_DIM = SinglesEnv.get_action_space_size(9)


def _onehot(name: Optional[str], vocab_index: dict, out: np.ndarray):
    if name is not None:
        i = vocab_index.get(name)
        if i is not None:
            out[i] = 1.0


def _safe_multiplier(defender, type_or_move) -> float:
    """defender.damage_multiplier(...) in {0,.25,.5,1,2,4}, guarded. 0 if unknown."""
    if defender is None or type_or_move is None:
        return 0.0
    try:
        return float(defender.damage_multiplier(type_or_move))
    except Exception:  # noqa - typeless/edge moves
        return 1.0


def _encode_move(move, enemy_active) -> np.ndarray:
    v = np.zeros(MOVE_DIM, dtype=np.float32)
    if move is None:
        return v
    bp = move.base_power or 0
    v[0] = float(bp) / 100.0
    acc = move.accuracy
    v[1] = 1.0 if acc is True else float(acc or 0.0)
    off = 2
    if move.category is not None:
        _onehot(move.category.name, {n: i for i, n in enumerate(CATEGORY_VOCAB)},
                v[off:off + len(CATEGORY_VOCAB)])
    off += len(CATEGORY_VOCAB)
    if move.type is not None:
        _onehot(move.type.name, _TYPE_IDX, v[off:off + len(TYPE_VOCAB)])
    off += len(TYPE_VOCAB)
    # Precomputed type effectiveness of this move vs the current opposing active (/4).
    v[off] = _safe_multiplier(enemy_active, move) / 4.0
    return v


def _defensive_multiplier(mon, enemy_active) -> float:
    """Worst-case (max) type multiplier the enemy active's STAB types deal to `mon`."""
    if enemy_active is None:
        return 0.0
    mults = [_safe_multiplier(mon, t) for t in enemy_active.types if t is not None]
    return max(mults) if mults else 1.0


def _encode_pokemon(mon, is_active: bool, is_opponent: bool, enemy_active) -> np.ndarray:
    """Encode one Pokemon token. `mon` is None for an unrevealed/absent slot.
    `enemy_active` is the currently-active Pokemon on the OTHER side, used to compute
    the opponent-relative matchup features (offensive per-move, defensive per-token)."""
    v = np.zeros(TOKEN_DIM, dtype=np.float32)
    if mon is None:
        return v
    off = 0
    v[off] = float(mon.current_hp_fraction or 0.0)
    off += 1
    if mon.status is not None:
        _onehot(mon.status.name, {n: i for i, n in enumerate(STATUS_VOCAB)},
                v[off:off + len(STATUS_VOCAB)])
    off += len(STATUS_VOCAB)
    for i, k in enumerate(BOOST_KEYS):
        v[off + i] = mon.boosts.get(k, 0) / 6.0
    off += len(BOOST_KEYS)
    for i, k in enumerate(STAT_KEYS):
        v[off + i] = (mon.base_stats.get(k, 0) or 0) / 200.0
    off += len(STAT_KEYS)
    for t in mon.types:
        if t is not None:
            _onehot(t.name, _TYPE_IDX, v[off:off + len(TYPE_VOCAB)])
    off += len(TYPE_VOCAB)
    v[off + 0] = 1.0 if is_active else 0.0
    v[off + 1] = 1.0 if mon.fainted else 0.0
    v[off + 2] = 1.0 if is_opponent else 0.0
    v[off + 3] = 1.0  # is_revealed (this slot holds a known mon)
    off += 4
    # Defensive matchup: how hard the opposing active's STAB types hit this mon (/4).
    # Drives switching -- "bring in the mon that resists what's out".
    v[off] = _defensive_multiplier(mon, enemy_active) / 4.0
    off += 1
    # Moves in stable order; for the active mon this order aligns with action indices
    # 6..9 (SinglesEnv uses list(active.moves.values())[:4]).
    moves = list(mon.moves.values())[:MOVES_PER_MON]
    for i in range(MOVES_PER_MON):
        mv = moves[i] if i < len(moves) else None
        v[off + i * MOVE_DIM:off + (i + 1) * MOVE_DIM] = _encode_move(mv, enemy_active)
    return v


def _ordered_side(mons, active):
    """Return [active, ...rest] padded to 6 with None."""
    rest = [m for m in mons if m is not active]
    ordered = ([active] if active is not None else []) + rest
    ordered = ordered[:6] + [None] * (6 - len(ordered))
    return ordered


def _encode_global(battle) -> np.ndarray:
    v = np.zeros(GLOBAL_DIM, dtype=np.float32)
    off = 0
    w_idx = {n: i for i, n in enumerate(WEATHER_VOCAB)}
    for w in battle.weather:
        _onehot(w.name, w_idx, v[off:off + len(WEATHER_VOCAB)])
    off += len(WEATHER_VOCAB)
    f_idx = {n: i for i, n in enumerate(FIELD_VOCAB)}
    for f in battle.fields:
        _onehot(f.name, f_idx, v[off:off + len(FIELD_VOCAB)])
    off += len(FIELD_VOCAB)
    s_idx = {n: i for i, n in enumerate(SIDE_VOCAB)}
    for s in battle.side_conditions:
        _onehot(s.name, s_idx, v[off:off + len(SIDE_VOCAB)])
    off += len(SIDE_VOCAB)
    for s in battle.opponent_side_conditions:
        _onehot(s.name, s_idx, v[off:off + len(SIDE_VOCAB)])
    off += len(SIDE_VOCAB)
    v[off] = min(battle.turn, 100) / 100.0
    return v


def embed_battle(battle) -> np.ndarray:
    """Battle -> flat float32 observation of length OBS_DIM."""
    obs = np.zeros(OBS_DIM, dtype=np.float32)

    our_active = battle.active_pokemon
    opp_active = battle.opponent_active_pokemon
    our = _ordered_side(list(battle.team.values()), our_active)
    opp = _ordered_side(list(battle.opponent_team.values()), opp_active)

    presence = obs[OFF_PRESENCE:OFF_PRESENCE + PRESENCE_LEN]
    # Our mons' matchup features are computed vs the opponent's active, and vice versa.
    for slot in range(N_OUR):
        mon = our[slot]
        is_active = mon is not None and mon is our_active
        obs[OFF_TOKENS + slot * TOKEN_DIM:OFF_TOKENS + (slot + 1) * TOKEN_DIM] = \
            _encode_pokemon(mon, is_active, is_opponent=False, enemy_active=opp_active)
        presence[slot] = 1.0 if mon is not None else 0.0
    for j in range(N_OPP):
        slot = N_OUR + j
        mon = opp[j]
        is_active = mon is not None and mon is opp_active
        obs[OFF_TOKENS + slot * TOKEN_DIM:OFF_TOKENS + (slot + 1) * TOKEN_DIM] = \
            _encode_pokemon(mon, is_active, is_opponent=True, enemy_active=our_active)
        presence[slot] = 1.0 if mon is not None else 0.0

    obs[OFF_GLOBAL:OFF_GLOBAL + GLOBAL_DIM] = _encode_global(battle)
    return obs


class VGCSinglesEnv(SinglesEnv):
    """SinglesEnv with our real per-Pokemon-token observation and a sparse reward."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        low = np.full(OBS_DIM, -10.0, dtype=np.float32)
        high = np.full(OBS_DIM, 10.0, dtype=np.float32)
        self.observation_spaces = {
            agent: Box(low, high, dtype=np.float32) for agent in self.possible_agents
        }

    def embed_battle(self, battle):
        return embed_battle(battle)

    def calc_reward(self, battle) -> float:
        # Sparse terminal reward: +1 win / -1 loss / 0 otherwise. Kept sparse on
        # purpose (project principle: be suspicious of reward shaping).
        if not battle.finished:
            return 0.0
        return 1.0 if battle.won else -1.0

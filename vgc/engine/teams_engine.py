"""Convert our fixed Showdown-text team pool (vgc/teams/*.txt) -> poke_engine objects.

poke-engine has no set-parser/dex, so we build each `Pokemon` from EXPLICIT final stats:
poke-env parses the Showdown text into structured sets, poke-env's GenData gives base stats
+ types, and we compute final stats with the standard gen-3+ formula.

Public API:
    load_engine_teams() -> dict[label, list[poke_engine.Pokemon]]   # one entry per .txt team
    build_state(team_a, team_b) -> poke_engine.State                # a fresh battle state
    RandomMatchup(seed).sample() -> poke_engine.State               # random team-vs-team
"""

import random
import re

import poke_engine as pe
from poke_env.data import GenData
from poke_env.teambuilder import Teambuilder

from vgc.teams import load_team_texts

_GEN = GenData.from_gen(9)
_DEX = _GEN.pokedex

# nature -> (raised_stat, lowered_stat) among atk/def/spa/spd/spe; neutral natures absent.
_NATURES = {
    "lonely": ("atk", "def"), "brave": ("atk", "spe"), "adamant": ("atk", "spa"),
    "naughty": ("atk", "spd"), "bold": ("def", "atk"), "relaxed": ("def", "spe"),
    "impish": ("def", "spa"), "lax": ("def", "spd"), "timid": ("spe", "atk"),
    "hasty": ("spe", "def"), "jolly": ("spe", "spa"), "naive": ("spe", "spd"),
    "modest": ("spa", "atk"), "mild": ("spa", "def"), "quiet": ("spa", "spe"),
    "rash": ("spa", "spd"), "calm": ("spd", "atk"), "gentle": ("spd", "def"),
    "sassy": ("spd", "spe"), "careful": ("spd", "spa"),
}
_STAT_KEYS = ("hp", "atk", "def", "spa", "spd", "spe")  # poke-env EV/IV order + dex baseStats


def _id(s: str) -> str:
    """Showdown-style id: lowercase alphanumerics only ('Great Tusk' -> 'greattusk')."""
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def _final_stats(base: dict, ivs, evs, level: int, nature: str) -> dict:
    raised, lowered = _NATURES.get((nature or "serious").lower(), (None, None))
    out = {}
    for i, k in enumerate(_STAT_KEYS):
        b, iv, ev = base[k], ivs[i], evs[i]
        core = (2 * b + iv + ev // 4) * level // 100
        if k == "hp":
            out[k] = core + level + 10 if b != 1 else 1  # shedinja (base hp 1) -> 1
        else:
            val = core + 5
            if k == raised:
                val = val * 11 // 10
            elif k == lowered:
                val = val * 9 // 10
            out[k] = val
    return out


def build_pokemon(m) -> pe.Pokemon:
    """One parsed poke-env set (from Teambuilder.parse_showdown_team) -> poke_engine.Pokemon."""
    species = m.species or m.nickname
    sid = _id(species)
    entry = _DEX[sid]
    base = entry["baseStats"]
    types = [t.lower() for t in entry["types"]]
    t1 = types[0]
    t2 = types[1] if len(types) > 1 else "typeless"

    level = int(m.level) if m.level else 100
    evs = m.evs if m.evs is not None else [0] * 6
    ivs = m.ivs if m.ivs is not None else [31] * 6
    nature = (m.nature or "Serious").lower()
    st = _final_stats(base, ivs, evs, level, nature)
    tera = _id(m.tera_type) if getattr(m, "tera_type", None) else t1

    return pe.Pokemon(
        id=sid, level=level, types=(t1, t2), base_types=(t1, t2),
        hp=st["hp"], maxhp=st["hp"],
        attack=st["atk"], defense=st["def"],
        special_attack=st["spa"], special_defense=st["spd"], speed=st["spe"],
        ability=_id(m.ability) or "none", base_ability=_id(m.ability) or "none",
        item=_id(m.item) or "none", nature=nature,
        evs=tuple(evs), tera_type=tera,
        moves=[pe.Move(id=_id(mv)) for mv in m.moves if mv],
    )


def load_engine_teams(teams_dir: str = None) -> dict:
    """dict[label] -> list[poke_engine.Pokemon] (6 mons), one per .txt in the pool."""
    texts = load_team_texts(teams_dir) if teams_dir else load_team_texts()
    out = {}
    for label, text in texts.items():
        out[label] = [build_pokemon(m) for m in Teambuilder.parse_showdown_team(text)]
    return out


def build_state(team_a, team_b) -> pe.State:
    """Fresh singles State from two 6-mon lists; active = slot 0 (no team preview yet)."""
    return pe.State(side_one=pe.Side(pokemon=list(team_a)),
                    side_two=pe.Side(pokemon=list(team_b)))


class RandomMatchup:
    """Draws a random team for each side (mirrors PoolTeambuilder's per-battle draw).

    Rebuilds Pokemon fresh every battle from the cached parsed sets -- the sim mutates
    Pokemon in place (hp, status, ...), so templates must never be reused across battles.
    """

    def __init__(self, seed: int = None, teams_dir: str = None):
        texts = load_team_texts(teams_dir) if teams_dir else load_team_texts()
        self._sets = {label: Teambuilder.parse_showdown_team(t) for label, t in texts.items()}
        self.labels = list(self._sets)
        self._rng = random.Random(seed)

    def _fresh(self, label: str):
        return [build_pokemon(m) for m in self._sets[label]]

    def sample(self) -> pe.State:
        a, b = self._rng.choice(self.labels), self._rng.choice(self.labels)
        return build_state(self._fresh(a), self._fresh(b))


if __name__ == "__main__":
    teams = load_engine_teams()
    print(f"loaded {len(teams)} teams: {list(teams)}")
    # sanity: Darkrai Timid 252 SpA / 252 Spe should be spa=369, spe=383, atk(0 IV, -)=166
    for label, mons in teams.items():
        for p in mons:
            if p.id == "darkrai":
                print(f"darkrai: spa={p.special_attack} spe={p.speed} atk={p.attack} "
                      f"hp={p.hp} types={p.types} tera={p.tera_type} item={p.item} "
                      f"moves={[m.id for m in p.moves]}")
        print(f"  {label}: {[p.id for p in mons]}")
    st = RandomMatchup(seed=0).sample()
    print("sample state built; s1 active:", st.side_one.pokemon[int(st.side_one.active_index)].id)

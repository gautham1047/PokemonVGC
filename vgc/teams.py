"""Fixed pool of archetype-diverse gen9ou teams (variance reduction, step 2).

Instead of gen9randombattle's fully-random teams (too much variance for a sparse
reward + small net to learn from), we train on a SMALL, FIXED pool of real, legal,
archetype-diverse Smogon sample teams stored as Showdown-export text in `teams/`.
Each battle, each side independently draws a uniformly-random team from the pool, so
the agent both pilots and faces every archetype (weatherless balance / hyper offense /
bulky offense / trick room / sun / rain) — enough diversity to generalize across
playstyles without the crippling variance of never seeing the same team twice.

Team preview in singles OU brings all 6 (no 4-of-6 selection), and the env auto-handles
preview ordering (choose_on_teampreview), so no team-building decisions are exposed to
the agent yet — team building stays deferred per the roadmap.

To refresh the pool, drop new Showdown-export `.txt` files in `teams/` (validate them
first with: `node pokemon-showdown/pokemon-showdown validate-team gen9ou`).
"""

import glob
import os
import random

from poke_env.teambuilder import ConstantTeambuilder, Teambuilder

TEAMS_DIR = os.path.join(os.path.dirname(__file__), "teams")


def load_team_texts(teams_dir: str = TEAMS_DIR) -> dict:
    texts = {}
    for path in sorted(glob.glob(os.path.join(teams_dir, "*.txt"))):
        label = os.path.splitext(os.path.basename(path))[0]
        with open(path, encoding="utf-8") as f:
            texts[label] = f.read()
    return texts


class PoolTeambuilder(Teambuilder):
    """Yields a uniformly-random packed team from the pool on each battle."""

    def __init__(self, teams_dir: str = TEAMS_DIR, seed: int = None):
        texts = load_team_texts(teams_dir)
        if not texts:
            raise ValueError(f"No .txt teams found in {teams_dir}")
        self.labels = list(texts.keys())
        # Pre-pack once; ConstantTeambuilder parses Showdown text -> packed format.
        self.packed = [ConstantTeambuilder(t).yield_team() for t in texts.values()]
        self._rng = random.Random(seed)

    def yield_team(self) -> str:
        return self._rng.choice(self.packed)

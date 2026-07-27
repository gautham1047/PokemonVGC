"""Phase 0 stub: a Gymnasium/PettingZoo env wrapping a single singles battle.

poke-env already provides the hard part -- the async-battle <-> sync-env bridge and
the legal-action mask -- via `SinglesEnv`. We subclass it and fill in only the two
abstract methods: `embed_battle` (observation) and `calc_reward`. The goal here is
ONLY to confirm reset()/step() run a full episode without crashing; there is no
learning.

IMPORTANT (see model_upgrade_plan.md): the observation below is a deliberately
throwaway flat feature vector, NOT the real state encoding. The real encoding must be
a set of per-Pokemon tokens so it transfers to doubles. That is Phase 1 design work
and intentionally NOT done here -- this stub's obs is disposable technical debt that
does not leak into the real model.

`SinglesEnv` is a two-agent PettingZoo ParallelEnv: reset() returns a dict of
per-agent observations, step() takes a dict of per-agent actions. Each observation is
{"observation": <our embed>, "action_mask": <legal-action 0/1 vector>}. The episode is
over when `env.agents` becomes empty.

Requires the local Showdown server running (node pokemon-showdown start --no-security).
"""

import time

import numpy as np
from gymnasium.spaces import Box

from poke_env.environment.singles_env import SinglesEnv

OBS_DIM = 9


class StubSinglesEnv(SinglesEnv):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # __setattr__ on the base class auto-wraps each raw space into
        # {"observation": <this>, "action_mask": Box(...)}.
        low = np.zeros(OBS_DIM, dtype=np.float32)
        high = np.ones(OBS_DIM, dtype=np.float32)
        self.observation_spaces = {
            agent: Box(low, high, dtype=np.float32) for agent in self.possible_agents
        }

    def embed_battle(self, battle):
        def hp(mon):
            return float(mon.current_hp_fraction or 0.0) if mon else 0.0

        my_active = battle.active_pokemon
        opp_active = battle.opponent_active_pokemon
        my_fainted = sum(m.fainted for m in battle.team.values())
        opp_fainted = sum(m.fainted for m in battle.opponent_team.values())
        return np.array(
            [
                hp(my_active),
                hp(opp_active),
                1.0 if (my_active and my_active.status) else 0.0,
                1.0 if (opp_active and opp_active.status) else 0.0,
                my_fainted / 6.0,
                opp_fainted / 6.0,
                min(battle.turn, 100) / 100.0,
                len(battle.available_moves) / 4.0,
                len(battle.available_switches) / 6.0,
            ],
            dtype=np.float32,
        )

    def calc_reward(self, battle) -> float:
        # Placeholder sparse reward: 0 until terminal, +1 win / -1 loss.
        if not battle.finished:
            return 0.0
        if battle.won:
            return 1.0
        return -1.0


def random_legal_action(mask, rng):
    legal = np.flatnonzero(mask)
    if legal.size == 0:
        return np.int64(-2)  # default order; shouldn't normally happen
    return np.int64(rng.choice(legal))


def main():
    rng = np.random.default_rng(0)
    env = StubSinglesEnv(battle_format="gen9randombattle", strict=False)

    start = time.perf_counter()
    obs, info = env.reset()
    steps = 0
    while env.agents:
        actions = {
            agent: random_legal_action(obs[agent]["action_mask"], rng)
            for agent in env.agents
        }
        obs, reward, terminated, truncated, info = env.step(actions)
        steps += 1
    elapsed = time.perf_counter() - start
    env.close()

    print(f"Episode finished: {steps} env steps in {elapsed:.2f}s "
          f"({steps / elapsed:.1f} steps/sec, ~{1 / elapsed:.2f} battles/sec sequential)")
    print(f"Final rewards: {reward}")


if __name__ == "__main__":
    main()

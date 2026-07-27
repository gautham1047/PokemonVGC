"""Phase 0 sanity check: two scripted bots battle each other on the local server.

Runs a handful of gen9randombattle (singles) games between a RandomPlayer and a
MaxBasePowerPlayer and reports the win split + rough games/sec. Requires the local
Showdown server to be running (node pokemon-showdown start --no-security).
"""

import asyncio
import time

from poke_env.player import MaxBasePowerPlayer, RandomPlayer

N_BATTLES = 20


async def main():
    random_player = RandomPlayer(battle_format="gen9randombattle")
    max_player = MaxBasePowerPlayer(battle_format="gen9randombattle")

    start = time.perf_counter()
    await random_player.battle_against(max_player, n_battles=N_BATTLES)
    elapsed = time.perf_counter() - start

    print(f"Ran {N_BATTLES} battles in {elapsed:.1f}s "
          f"({N_BATTLES / elapsed:.2f} battles/sec)")
    print(f"RandomPlayer won {random_player.n_won_battles} / {N_BATTLES}")
    print(f"MaxBasePowerPlayer won {max_player.n_won_battles} / {N_BATTLES}")


if __name__ == "__main__":
    asyncio.run(main())

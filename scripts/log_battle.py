"""Phase 0 sanity check: log one battle's state at each turn.

Plays a single gen9randombattle (singles) with a RandomPlayer whose choose_move is
wrapped to dump the state visible to the agent each turn -- our own team, the
opponent's *revealed* team, HP/status/boosts, field conditions, and the legal action
set (available moves + switches). The point is to eyeball what information poke-env
actually exposes and how partial observability shows up (unrevealed opponent info).

Requires the local Showdown server running (node pokemon-showdown start --no-security).
"""

import asyncio

from poke_env.player import RandomPlayer


def describe_pokemon(pokemon, hide_unrevealed=False):
    if pokemon is None:
        return "  (none)"
    hp = f"{pokemon.current_hp_fraction * 100:.0f}%" if pokemon.current_hp_fraction is not None else "?"
    status = pokemon.status.name if pokemon.status else "-"
    boosts = {k: v for k, v in pokemon.boosts.items() if v != 0}
    line = f"  {pokemon.species:<15} HP={hp:<5} status={status:<6} boosts={boosts or '-'}"
    if hide_unrevealed:
        moves = list(pokemon.moves.keys())
        line += f"  revealed_moves={moves or '(none yet)'}  item={pokemon.item or '?'}"
    return line


class LoggingRandomPlayer(RandomPlayer):
    def choose_move(self, battle):
        print(f"\n===== Turn {battle.turn} =====")

        print("MY ACTIVE:")
        print(describe_pokemon(battle.active_pokemon))
        print("MY TEAM (full info):")
        for mon in battle.team.values():
            print(describe_pokemon(mon))

        print("OPPONENT ACTIVE (partial info):")
        print(describe_pokemon(battle.opponent_active_pokemon, hide_unrevealed=True))
        print("OPPONENT REVEALED TEAM (only what we've seen):")
        for mon in battle.opponent_team.values():
            print(describe_pokemon(mon, hide_unrevealed=True))

        print("FIELD:")
        print(f"  weather={ {w.name for w in battle.weather} or '-'}"
              f"  terrain/fields={ {f.name for f in battle.fields} or '-'}")
        print(f"  my side={ {s.name for s in battle.side_conditions} or '-'}"
              f"  opp side={ {s.name for s in battle.opponent_side_conditions} or '-'}")

        print("LEGAL ACTIONS:")
        print(f"  moves={[m.id for m in battle.available_moves]}")
        print(f"  switches={[m.species for m in battle.available_switches]}")
        print(f"  force_switch={battle.force_switch}  trapped={battle.trapped}")

        return super().choose_move(battle)


async def main():
    logger = LoggingRandomPlayer(battle_format="gen9randombattle")
    opponent = RandomPlayer(battle_format="gen9randombattle")
    await logger.battle_against(opponent, n_battles=1)
    print(f"\nBattle finished. Won: {logger.n_won_battles == 1}")


if __name__ == "__main__":
    asyncio.run(main())

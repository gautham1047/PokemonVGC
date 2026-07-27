"""poke-engine feasibility + throughput probe.

Run this ONCE, right after installing poke-engine (see poke_engine_plan.md for install).
It resolves the two open API questions and measures the throughput win that motivates the
whole pivot -- WITHOUT touching the working poke-env training stack.

    python scripts/poke_engine_probe.py

What it checks / prints:
  1. import + that the gen9 build loaded.
  2. builds a small gen9 State (two mons/side, with tera types).
  3. runs mcts() and PRINTS the `move_choice` strings for both sides
     -> reveals the MOVE-STRING FORMAT (move ids, and how switches are spelled),
        and doubles as legal-move enumeration. Also prints mcts iterations/sec.
  4. demonstrates one explicit turn: generate_instructions -> inspect weighted
     outcomes -> apply_instructions -> read resulting HP. Validates the step loop.
  5. micro-benchmarks generate_instructions + apply_instructions throughput on a fixed
     move pair (no enumeration needed -> robust), and estimates episodes/sec vs our
     current ~5 ep/s poke-env baseline.

Everything is wrapped so a wrong API assumption fails LOUD and LOCAL, not silently.
"""

import time
import traceback


def _section(title):
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)


def main():
    _section("1. import")
    try:
        import poke_engine as pe
        from poke_engine import State, Side, Pokemon, Move, monte_carlo_tree_search
    except Exception:
        print("FAILED to import poke_engine. Install it first (needs Rust):")
        print('  pip install poke-engine --config-settings='
              '"build-args=--features poke-engine/gen9 --no-default-features"')
        traceback.print_exc()
        return
    print("poke_engine imported OK:", getattr(pe, "__file__", "?"))

    _section("2. build a small gen9 State")
    # Real-ish gen9 mons; exact stats don't matter for a format/throughput probe, only that
    # ids/types/moves are valid so the engine's data lookups succeed. If an id is unknown the
    # engine will raise -> we'll see exactly which one.
    def mon(id, types, tera, moves, **kw):
        return Pokemon(id=id, level=100, types=types, tera_type=tera,
                       hp=100, maxhp=100, attack=120, defense=100,
                       special_attack=120, special_defense=100, speed=110,
                       moves=[Move(id=m, pp=16) for m in moves], **kw)

    try:
        state = State(
            side_one=Side(pokemon=[
                mon("greattusk", ("ground", "fighting"), "steel",
                    ["earthquake", "closecombat", "knockoff", "rapidspin"]),
                mon("kingambit", ("dark", "steel"), "flying",
                    ["knockoff", "suckerpunch", "ironhead", "swordsdance"]),
            ]),
            side_two=Side(pokemon=[
                mon("gholdengo", ("steel", "ghost"), "fighting",
                    ["makeitrain", "shadowball", "nastyplot", "recover"]),
                mon("dragapult", ("dragon", "ghost"), "fairy",
                    ["dracometeor", "shadowball", "uturn", "flamethrower"]),
            ]),
        )
        print("State built OK. to_string()[:120]:")
        print(" ", state.to_string()[:120])
    except Exception:
        print("FAILED to build State -- inspect which field/id the engine rejected:")
        traceback.print_exc()
        return

    _section("3. mcts() -> reveals move-string format + enumerates legal moves")
    try:
        t0 = time.perf_counter()
        res = monte_carlo_tree_search(state, duration_ms=1000)
        dt = time.perf_counter() - t0
        print(f"mcts 1000ms: total_visits={res.total_visits}  "
              f"({res.total_visits / dt:,.0f} iterations/sec)")
        print("side_one legal move_choices (THIS IS THE MOVE-STRING FORMAT):")
        for r in res.side_one:
            print(f"    move_choice={r.move_choice!r}  visits={r.visits}  score={r.total_score:.3f}")
        print("side_two legal move_choices:")
        for r in res.side_two:
            print(f"    move_choice={r.move_choice!r}  visits={r.visits}")
        s1_move = res.side_one[0].move_choice
        s2_move = res.side_two[0].move_choice
    except Exception:
        print("mcts FAILED:")
        traceback.print_exc()
        return

    _section("4. one explicit turn: generate_instructions -> apply_instructions")
    try:
        from poke_engine import generate_instructions
        outcomes = generate_instructions(state, s1_move, s2_move)
        print(f"generate_instructions({s1_move!r}, {s2_move!r}) -> "
              f"{len(outcomes)} weighted outcomes:")
        for o in outcomes[:6]:
            print(f"    percentage={o.percentage:.4f}  n_instructions={len(o.instruction_list)}")
        nxt = state.apply_instructions(outcomes[0])
        a1 = nxt.side_one.pokemon[int(nxt.side_one.active_index)]
        a2 = nxt.side_two.pokemon[int(nxt.side_two.active_index)]
        print(f"after applying outcome[0]: s1 active hp={a1.hp}/{a1.maxhp}, "
              f"s2 active hp={a2.hp}/{a2.maxhp}")

        def side_lost(side):
            return all(p.hp <= 0 for p in side.pokemon)
        print(f"terminal check works: s1_lost={side_lost(nxt.side_one)} "
              f"s2_lost={side_lost(nxt.side_two)}")
    except Exception:
        print("step demo FAILED:")
        traceback.print_exc()
        return

    _section("5. throughput micro-benchmark")
    # Pure sim cost: repeatedly generate_instructions on the SAME mid-battle state with a
    # fixed move pair (no enumeration -> robust). This is the dominant per-turn cost.
    try:
        N = 20000
        t0 = time.perf_counter()
        for _ in range(N):
            generate_instructions(state, s1_move, s2_move)
        gi_dt = time.perf_counter() - t0
        gi_per_s = N / gi_dt
        outcomes = generate_instructions(state, s1_move, s2_move)
        t0 = time.perf_counter()
        for _ in range(N):
            state.apply_instructions(outcomes[0])
        ap_dt = time.perf_counter() - t0
        ap_per_s = N / ap_dt
        # A turn costs ~1 generate + 1 apply; a battle ~ 30 turns.
        turn_per_s = 1.0 / (1.0 / gi_per_s + 1.0 / ap_per_s)
        est_ep_s = turn_per_s / 30.0
        print(f"generate_instructions: {gi_per_s:,.0f}/s")
        print(f"apply_instructions:    {ap_per_s:,.0f}/s")
        print(f"=> ~{turn_per_s:,.0f} turns/s  ~= {est_ep_s:,.0f} battles/s (at 30 turns/battle)")
        print(f"   (poke-env/Showdown baseline was ~5 battles/s -> ~{est_ep_s/5:,.0f}x raw sim)")
        print("\nNOTE: real TRAINING throughput will be lower (torch forward per decision),")
        print("but the sim is no longer the bottleneck. That's the whole point.")
    except Exception:
        print("benchmark FAILED:")
        traceback.print_exc()
        return

    _section("DONE -- copy the section-3 move_choice strings into poke_engine_plan.md")


if __name__ == "__main__":
    main()

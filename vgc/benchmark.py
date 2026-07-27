"""Held-out benchmark battery (Option B in progress.md).

Evaluate a trained checkpoint against a FIXED set of opponents we never train against,
so reported skill is honest instead of a number inflated by evaluating on the very bot
we optimized against (the current methodology gap: we train AND eval vs maxbp).

The battery, weakest -> strongest:
  - random, maxbp, smart   (scripted floors)
  - optionally a frozen checkpoint net (net-vs-net), e.g. commit 5e81f3d as benchmark #1

Everything uses a fixed seed + the same team pool so numbers are comparable across runs
and across future checkpoints. Nothing here is ever trained against.

Run (from project root, Showdown server up):
    python -m vgc.benchmark --ckpt checkpoints/<run>.pt --episodes 200
    python -m vgc.benchmark --ckpt <new>.pt --frozen checkpoints/<old>.pt
"""

import argparse

import numpy as np
import torch

from vgc.model import VGCPolicyValueNet
from vgc.opponents import opponent_action
from vgc.state_encoding import VGCSinglesEnv, embed_battle
from vgc.teams import PoolTeambuilder


def load_net(path):
    net = VGCPolicyValueNet()
    ckpt = torch.load(path, map_location="cpu")
    net.load_state_dict(ckpt["model"])
    net.eval()
    return net, ckpt


def _greedy_action(net, obs_vec, mask_vec):
    o = torch.from_numpy(obs_vec).float().unsqueeze(0)
    m = torch.from_numpy(mask_vec).float().unsqueeze(0)
    with torch.no_grad():
        logits, _ = net(o, m)
    return np.int64(torch.argmax(logits, dim=-1).item())


def play_match(env, net, learner, opp, opp_fn, rng, n):
    """Play n greedy battles; opp_fn(battle, mask, rng) -> action drives agent2.

    A callable opponent (not just an opponent-kind string) is what lets the same loop
    face a scripted bot OR a frozen net -- net-vs-net just embeds battle2 and forwards it.
    """
    wins = 0
    for _ in range(n):
        obs, _ = env.reset()
        won = False
        while env.agents:
            acts = {}
            if env.agent1_to_move:
                acts[learner] = _greedy_action(net, obs[learner]["observation"],
                                               obs[learner]["action_mask"])
            if env.agent2_to_move:
                acts[opp] = opp_fn(env.battle2, obs[opp]["action_mask"], rng)
            obs, reward, term, trunc, _ = env.step(acts)
            r = reward.get(learner, 0.0)
            if r != 0.0:
                won = r > 0
        wins += int(won)
    return wins / n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True, help="checkpoint of the model under test")
    p.add_argument("--frozen", default=None,
                   help="optional checkpoint to face net-vs-net (a frozen benchmark)")
    p.add_argument("--format", default="gen9ou")
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--seed", type=int, default=123,
                   help="fixed & distinct from training seeds -- this set is never trained on")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    net, ckpt = load_net(args.ckpt)
    print(f"model under test: {args.ckpt} "
          f"(run_id={ckpt.get('run_id')}, trained-vs={ckpt.get('opponent')})")

    team = None if "randombattle" in args.format else PoolTeambuilder(seed=args.seed)
    env = VGCSinglesEnv(battle_format=args.format, strict=False, team=team)
    env.reset()
    learner, opp = env.possible_agents[0], env.possible_agents[1]

    # The meaningful comparisons: `type-aware` (our scripted floor), `heuristic` (poke-env's
    # SimpleHeuristicsPlayer -- the stronger external bot), and optionally a frozen previous
    # net (net-vs-net progress marker). random/maxbp dropped -- too weak to differentiate.
    battery = [
        ("type-aware", lambda b, m, r: opponent_action("type-aware", b, m, r)),
        ("heuristic", lambda b, m, r: opponent_action("heuristic", b, m, r)),
    ]
    if args.frozen:
        frozen, fckpt = load_net(args.frozen)
        label = f"frozen:{fckpt.get('run_id', args.frozen)}"
        battery.append(
            (label, lambda b, m, r: _greedy_action(frozen, embed_battle(b), m)))

    print(f"benchmark: {args.episodes} episodes/opponent, seed {args.seed}\n")
    results = {}
    for label, opp_fn in battery:
        wr = play_match(env, net, learner, opp, opp_fn, rng, args.episodes)
        results[label] = wr
        print(f"  vs {label:28s}  win rate {wr:.3f}")

    env.close()
    print("\nsummary:", " | ".join(f"{k} {v:.3f}" for k, v in results.items()))


if __name__ == "__main__":
    main()

"""PPO on the poke-engine env (fast, in-process). First cut: opponent = random.

Reuses the generic PPO machinery (compute_gae, ppo_update) from vgc/train_ppo.py; only the
rollout is engine-specific. Learner is side_one. Purpose of this first cut: validate that the
engine training path learns AND clock real training throughput vs the ~5 ep/s poke-env loop.

    python -m vgc.engine.train_ppo_engine --updates 40 --episodes-per-update 64

Opponents beyond random (poke-engine mcts as a strong free teacher; self-play with a mirrored
obs) are the next step -- see poke_engine_plan.md.
"""

import argparse
import os
import time

import numpy as np
import torch
from torch.distributions import Categorical

from vgc.engine.encode_engine import embed_state
from vgc.engine.env_engine import PokeEngineSinglesEnv
from vgc.engine.model_engine import EnginePolicyValueNet
from vgc.train import CKPT_DIR
from vgc.train_ppo import compute_gae, ppo_update

DECISION_CAP = 200  # random play can loop; cap decisions per battle


def _rand_pick(mask, rng):
    legal = np.flatnonzero(mask)
    return int(rng.choice(legal)) if legal.size else None


def run_episode(env, net, rng, greedy=False, record=True):
    env.reset()
    obs_l, mask_l, act_l, logp_l, val_l = [], [], [], [], []
    reward = 0.0
    done = False
    turns = 0
    while not done and turns < DECISION_CAP:
        m1, a1map, m2, a2map = env.masks()
        a1 = None
        if m1.sum() > 0:
            o = embed_state(env.state)
            ot = torch.from_numpy(o).float().unsqueeze(0)
            mt = torch.from_numpy(m1).float().unsqueeze(0)
            with torch.no_grad():
                logits, value = net(ot, mt)
            dist = Categorical(logits=logits)
            action = torch.argmax(logits, dim=-1) if greedy else dist.sample()
            a1 = int(action.item())
            if record:
                obs_l.append(o); mask_l.append(m1); act_l.append(a1)
                logp_l.append(dist.log_prob(action).item()); val_l.append(value.item())
        a2 = _rand_pick(m2, rng) if m2.sum() > 0 else None
        done, reward = env.step_actions(a1, a2, a1map, a2map)
        turns += 1
    won = reward > 0
    if not record:
        return None, won
    if not act_l:
        return None, won
    ep_rew = [0.0] * len(act_l)
    ep_rew[-1] = 1.0 if won else -1.0
    adv = compute_gae(ep_rew, val_l, 0.99, 0.95)
    ret = adv + np.array(val_l, dtype=np.float32)
    return {"obs": obs_l, "mask": mask_l, "act": act_l, "logp": logp_l,
            "adv": adv, "ret": ret}, won


def collect(env, net, rng, n_episodes):
    O, M, A, L, Ad, R = [], [], [], [], [], []
    wins = 0
    for _ in range(n_episodes):
        tr, won = run_episode(env, net, rng)
        wins += int(won)
        if tr is None:
            continue
        O += tr["obs"]; M += tr["mask"]; A += tr["act"]; L += tr["logp"]
        Ad += list(tr["adv"]); R += list(tr["ret"])
    batch = {
        "obs": torch.tensor(np.array(O), dtype=torch.float32),
        "mask": torch.tensor(np.array(M), dtype=torch.float32),
        "action": torch.tensor(np.array(A), dtype=torch.long),
        "logp_old": torch.tensor(np.array(L), dtype=torch.float32),
        "adv": torch.tensor(np.array(Ad), dtype=torch.float32),
        "ret": torch.tensor(np.array(R), dtype=torch.float32),
    }
    return batch, wins / n_episodes


def evaluate(env, net, rng, n):
    net.eval()
    wins = 0
    with torch.no_grad():
        for _ in range(n):
            _, won = run_episode(env, net, rng, greedy=True, record=False)
            wins += int(won)
    net.train()
    return wins / n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--updates", type=int, default=40)
    p.add_argument("--episodes-per-update", type=int, default=64)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatch", type=int, default=256)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--target-kl", type=float, default=0.03)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--entropy-coef", type=float, default=0.01)
    p.add_argument("--value-coef", type=float, default=0.5)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--eval-episodes", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    os.makedirs(CKPT_DIR, exist_ok=True)
    run_id = f"engine_ppo_random_{time.strftime('%Y%m%d-%H%M%S')}_seed{args.seed}"
    ckpt = os.path.join(CKPT_DIR, run_id + ".pt")
    print(f"run_id={run_id}")

    env = PokeEngineSinglesEnv(seed=args.seed)
    net = EnginePolicyValueNet()
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    print(f"initial win rate vs random: {evaluate(env, net, rng, args.eval_episodes):.2f}")

    start = time.perf_counter()
    ep_count = 0
    for update in range(1, args.updates + 1):
        batch, train_wr = collect(env, net, rng, args.episodes_per_update)
        ep_count += args.episodes_per_update
        stats = ppo_update(net, opt, batch, args.epochs, args.minibatch, args.clip,
                           args.value_coef, args.entropy_coef, rng,
                           args.target_kl if args.target_kl > 0 else None)
        print(f"update {update:3d} | train_wr {train_wr:.2f} | "
              f"pi {stats['pi']:+.3f} v {stats['v']:.3f} H {stats['H']:.3f} "
              f"kl {stats['kl']:+.4f} ep {stats['ep']} | eps {ep_count} | "
              f"{ep_count / (time.perf_counter() - start):.1f} ep/s")
        if update % args.eval_every == 0 or update == args.updates:
            wr = evaluate(env, net, rng, args.eval_episodes)
            print(f"  >> win rate vs random: {wr:.2f}")
            torch.save({"model": net.state_dict(), "update": update, "eval_wr": wr,
                        "run_id": run_id}, ckpt)
    env.close() if hasattr(env, "close") else None
    print(f"done. episodes={ep_count}, wall={time.perf_counter() - start:.1f}s")


if __name__ == "__main__":
    main()

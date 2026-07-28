"""PPO on the poke-engine env, VECTORIZED (B battles in parallel, batched inference).

The in-process engine makes many concurrent battles cheap, so we step B envs together and
do ONE batched policy forward per macro-step -- this is where the throughput win over the
poke-env/websocket loop (~5 ep/s) actually materializes. Learner is side_one; first-cut
opponent is random.

    python -m vgc.engine.train_ppo_engine --envs 64 --updates 100 --episodes-per-update 128

Reuses the generic PPO update (compute_gae, ppo_update) from vgc/train_ppo.py. Stronger
opponents (poke-engine mcts; self-play with a mirrored obs) are the next step -- see
poke_engine_plan.md.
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

DECISION_CAP = 200  # random/weak play can loop; cap decisions per battle (draw on hit)


def _rand_pick(mask, rng):
    legal = np.flatnonzero(mask)
    return int(rng.choice(legal)) if legal.size else None


def vec_rollout(envs, net, rng, n_episodes, greedy=False, record=True,
                gamma=0.99, lam=0.95, cap=DECISION_CAP):
    """Step B envs in parallel until n_episodes finish. One batched forward per macro-step.

    Returns (batch_or_None, win_rate). batch is None when record=False (eval).
    """
    B = len(envs)
    for e in envs:
        e.reset()
    buf = [{"obs": [], "mask": [], "act": [], "logp": [], "val": []} for _ in range(B)]
    turns = [0] * B
    completed = []  # each: (obs, mask, act, logp, adv, ret, won)

    while len(completed) < n_episodes:
        acting, opp_a, amaps, learner_a = [], [None] * B, [None] * B, [None] * B
        for e in range(B):
            m1, a1map, m2, a2map = envs[e].masks()
            amaps[e] = (a1map, a2map)
            opp_a[e] = _rand_pick(m2, rng) if m2.sum() > 0 else None
            if m1.sum() > 0:
                acting.append((e, embed_state(envs[e].state), m1))

        if acting:
            ob = torch.from_numpy(np.array([o for _, o, _ in acting])).float()
            mb = torch.from_numpy(np.array([m for _, _, m in acting])).float()
            with torch.no_grad():
                logits, values = net(ob, mb)
            dist = Categorical(logits=logits)
            acts = torch.argmax(logits, dim=-1) if greedy else dist.sample()
            logps = dist.log_prob(acts)
            for i, (e, o, m1) in enumerate(acting):
                learner_a[e] = int(acts[i])
                if record:
                    b = buf[e]
                    b["obs"].append(o); b["mask"].append(m1); b["act"].append(int(acts[i]))
                    b["logp"].append(float(logps[i])); b["val"].append(float(values[i]))

        for e in range(B):
            a1map, a2map = amaps[e]
            done, reward = envs[e].step_actions(learner_a[e], opp_a[e], a1map, a2map)
            turns[e] += 1
            if not done and turns[e] >= cap:
                done, reward = True, 0.0  # draw
            if done:
                b = buf[e]
                won = reward > 0
                if record and b["act"]:
                    ep_rew = [0.0] * len(b["act"])
                    ep_rew[-1] = 1.0 if won else -1.0
                    adv = compute_gae(ep_rew, b["val"], gamma, lam)
                    ret = adv + np.array(b["val"], dtype=np.float32)
                    completed.append((b["obs"], b["mask"], b["act"], b["logp"], adv, ret, won))
                elif not record:
                    completed.append((None, None, None, None, None, None, won))
                buf[e] = {"obs": [], "mask": [], "act": [], "logp": [], "val": []}
                turns[e] = 0
                envs[e].reset()

    used = completed[:n_episodes]
    win_rate = sum(int(c[6]) for c in used) / len(used)
    if not record:
        return None, win_rate
    O, M, A, L, Ad, R = [], [], [], [], [], []
    for (o, m, a, l, adv, ret, _) in used:
        O += o; M += m; A += a; L += l; Ad += list(adv); R += list(ret)
    batch = {
        "obs": torch.tensor(np.array(O), dtype=torch.float32),
        "mask": torch.tensor(np.array(M), dtype=torch.float32),
        "action": torch.tensor(np.array(A), dtype=torch.long),
        "logp_old": torch.tensor(np.array(L), dtype=torch.float32),
        "adv": torch.tensor(np.array(Ad), dtype=torch.float32),
        "ret": torch.tensor(np.array(R), dtype=torch.float32),
    }
    return batch, win_rate


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--envs", type=int, default=64, help="parallel battles (batched inference)")
    p.add_argument("--updates", type=int, default=100)
    p.add_argument("--episodes-per-update", type=int, default=128)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatch", type=int, default=512)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--target-kl", type=float, default=0.03)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--entropy-coef", type=float, default=0.01)
    p.add_argument("--value-coef", type=float, default=0.5)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--eval-episodes", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    os.makedirs(CKPT_DIR, exist_ok=True)
    run_id = f"engine_ppo_random_{time.strftime('%Y%m%d-%H%M%S')}_seed{args.seed}"
    ckpt = os.path.join(CKPT_DIR, run_id + ".pt")
    print(f"run_id={run_id} envs={args.envs}", flush=True)

    envs = [PokeEngineSinglesEnv(seed=args.seed * 1000 + i) for i in range(args.envs)]
    net = EnginePolicyValueNet()
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    net.eval()
    print(f"initial win rate vs random: "
          f"{vec_rollout(envs, net, rng, args.eval_episodes, greedy=True, record=False)[1]:.2f}",
          flush=True)
    net.train()

    start = time.perf_counter()
    ep_count = 0
    for update in range(1, args.updates + 1):
        batch, train_wr = vec_rollout(envs, net, rng, args.episodes_per_update)
        ep_count += args.episodes_per_update
        stats = ppo_update(net, opt, batch, args.epochs, args.minibatch, args.clip,
                           args.value_coef, args.entropy_coef, rng,
                           args.target_kl if args.target_kl > 0 else None)
        print(f"update {update:3d} | train_wr {train_wr:.2f} | "
              f"pi {stats['pi']:+.3f} v {stats['v']:.3f} H {stats['H']:.3f} "
              f"kl {stats['kl']:+.4f} ep {stats['ep']} | eps {ep_count} | "
              f"{ep_count / (time.perf_counter() - start):.1f} ep/s", flush=True)
        if update % args.eval_every == 0 or update == args.updates:
            net.eval()
            wr = vec_rollout(envs, net, rng, args.eval_episodes, greedy=True, record=False)[1]
            net.train()
            print(f"  >> win rate vs random: {wr:.2f}", flush=True)
            torch.save({"model": net.state_dict(), "update": update, "eval_wr": wr,
                        "run_id": run_id}, ckpt)
    print(f"done. episodes={ep_count}, wall={time.perf_counter() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()

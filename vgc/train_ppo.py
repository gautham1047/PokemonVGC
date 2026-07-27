"""Phase 1 PPO trainer — the upgrade from REINFORCE (vgc/train.py).

Why PPO: REINFORCE plateaued at ~parity vs max-base-power with a large gap between
sampled-play win rate (~0.15) and greedy win rate (~0.50) and entropy stuck high — i.e.
it learned a weakly-correct action ranking but was too high-variance to *sharpen* it.
PPO fixes exactly that via (a) a clipped surrogate objective that safely reuses each
batch for several epochs, and (b) GAE for lower-variance advantages.

Everything else is shared with the REINFORCE trainer: same env, network, team pool,
scripted opponents, action masking, sparse ±1 reward, and greedy held-out eval. Run:

    python -m vgc.train_ppo --opponent maxbp --format gen9ou

The learner is agent1; agent2 is a scripted opponent. Transitions are collected only on
steps where the learner was to move (same fix as train.py).
"""

import argparse
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Categorical

from vgc.benchmark import _greedy_action, load_net, play_match
from vgc.model import VGCPolicyValueNet
from vgc.opponents import opponent_action
from vgc.state_encoding import VGCSinglesEnv, embed_battle
from vgc.teams import PoolTeambuilder
from vgc.train import CKPT_DIR, evaluate  # reuse greedy eval + checkpoint dir


def compute_gae(rewards, values, gamma, lam):
    """Per-episode GAE. Episodes end in a true terminal, so bootstrap value is 0."""
    adv = np.zeros(len(rewards), dtype=np.float32)
    last = 0.0
    for t in reversed(range(len(rewards))):
        v_next = values[t + 1] if t + 1 < len(values) else 0.0
        delta = rewards[t] + gamma * v_next - values[t]
        last = delta + gamma * lam * last
        adv[t] = last
    return adv


def _net_opp_fn(opp_net):
    """An opponent callable that SAMPLES from a frozen net's policy (self-play member)."""
    def f(battle, mask, rng):
        o = torch.from_numpy(embed_battle(battle)).float().unsqueeze(0)
        m = torch.from_numpy(mask).float().unsqueeze(0)
        with torch.no_grad():
            logits, _ = opp_net(o, m)
        return np.int64(Categorical(logits=logits).sample().item())
    return f


def collect_rollout(env, net, pool, weights, rng, learner, opp, n_episodes, gamma, lam):
    """Play n_episodes vs opponents drawn per-episode from a weighted `pool` of callables.

    pool: list of opp_fn(battle, mask, rng) -> action. weights: matching probabilities.
    A single-opponent run is just a pool of one. Sampling per episode (not per step) keeps
    each battle coherent while mixing opponents across the rollout.
    """
    obs_b, mask_b, act_b, logp_b, adv_b, ret_b = [], [], [], [], [], []
    wins = 0
    for _ in range(n_episodes):
        obs, _ = env.reset()
        opp_fn = pool[rng.choice(len(pool), p=weights)]
        ep_obs, ep_mask, ep_act, ep_logp, ep_val = [], [], [], [], []
        won = None
        while env.agents:
            acts = {}
            if env.agent1_to_move:
                o = torch.from_numpy(obs[learner]["observation"]).float().unsqueeze(0)
                m = torch.from_numpy(obs[learner]["action_mask"]).float().unsqueeze(0)
                with torch.no_grad():
                    logits, value = net(o, m)
                dist = Categorical(logits=logits)
                action = dist.sample()
                acts[learner] = np.int64(action.item())
                ep_obs.append(obs[learner]["observation"])
                ep_mask.append(obs[learner]["action_mask"])
                ep_act.append(action.item())
                ep_logp.append(dist.log_prob(action).item())
                ep_val.append(value.item())
            if env.agent2_to_move:
                acts[opp] = opp_fn(env.battle2, obs[opp]["action_mask"], rng)
            obs, reward, term, trunc, _ = env.step(acts)
            r = reward.get(learner, 0.0)
            if r != 0.0:
                won = r > 0

        if len(ep_act) == 0:
            continue
        won = bool(won)
        wins += int(won)
        ep_rew = [0.0] * len(ep_act)
        ep_rew[-1] = 1.0 if won else -1.0  # sparse terminal reward on last decision
        adv = compute_gae(ep_rew, ep_val, gamma, lam)
        ret = adv + np.array(ep_val, dtype=np.float32)
        obs_b.extend(ep_obs); mask_b.extend(ep_mask); act_b.extend(ep_act)
        logp_b.extend(ep_logp); adv_b.extend(adv); ret_b.extend(ret)

    batch = {
        "obs": torch.tensor(np.array(obs_b), dtype=torch.float32),
        "mask": torch.tensor(np.array(mask_b), dtype=torch.float32),
        "action": torch.tensor(np.array(act_b), dtype=torch.long),
        "logp_old": torch.tensor(np.array(logp_b), dtype=torch.float32),
        "adv": torch.tensor(np.array(adv_b), dtype=torch.float32),
        "ret": torch.tensor(np.array(ret_b), dtype=torch.float32),
    }
    return batch, wins / n_episodes


def ppo_update(net, opt, batch, epochs, minibatch, clip, vcoef, entcoef, rng, target_kl):
    obs, mask = batch["obs"], batch["mask"]
    act, logp_old = batch["action"], batch["logp_old"]
    adv, ret = batch["adv"], batch["ret"]
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)  # normalize advantages

    n = act.shape[0]
    idx = np.arange(n)
    last = {}
    epochs_run = 0
    for _ in range(epochs):
        epoch_kls = []
        rng.shuffle(idx)
        for start in range(0, n, minibatch):
            mb = idx[start:start + minibatch]
            logits, value = net(obs[mb], mask[mb])
            dist = Categorical(logits=logits)
            logp = dist.log_prob(act[mb])
            ratio = torch.exp(logp - logp_old[mb])
            surr1 = ratio * adv[mb]
            surr2 = torch.clamp(ratio, 1 - clip, 1 + clip) * adv[mb]
            policy_loss = -torch.min(surr1, surr2).mean()
            value_loss = F.mse_loss(value, ret[mb])
            entropy = dist.entropy().mean()
            loss = policy_loss + vcoef * value_loss - entcoef * entropy

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                # k3 KL estimator (always >= 0), Schulman's approx.
                logratio = logp - logp_old[mb]
                approx_kl = ((torch.exp(logratio) - 1) - logratio).mean().item()
            epoch_kls.append(approx_kl)
            last = {"pi": policy_loss.item(), "v": value_loss.item(),
                    "H": entropy.item(), "kl": approx_kl}
        epochs_run += 1
        # Early-stop the update once it has moved too far, to prevent the over-aggressive
        # steps (KL spikes) that were destabilizing training.
        if target_kl is not None and np.mean(epoch_kls) > target_kl:
            break
    last["ep"] = epochs_run
    return last


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--updates", type=int, default=250)
    p.add_argument("--episodes-per-update", type=int, default=40)  # bigger batch = lower-variance advantages
    p.add_argument("--opponent",
                   choices=["random", "maxbp", "type-aware", "speed-aware", "heuristic"],
                   default="type-aware",
                   help="single training opponent, AND the scripted yardstick reported in "
                        "the eval line (kept fixed so runs stay comparable). Ignored for "
                        "training if --opponent-mix is given; still used as the yardstick.")
    p.add_argument("--format", default="gen9ou")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatch", type=int, default=128)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--target-kl", type=float, default=0.03,
                   help="Early-stop a PPO update once its mean KL exceeds this "
                        "(prevents over-aggressive steps). Set 0 to disable.")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--entropy-coef", type=float, default=0.01)
    p.add_argument("--value-coef", type=float, default=0.5)
    p.add_argument("--eval-every", type=int, default=25)
    p.add_argument("--eval-episodes", type=int, default=100)
    p.add_argument("--init", default=None,
                   help="warm-start the policy/value net from this checkpoint (fine-tune "
                        "instead of training from scratch -- the actions are already close)")
    p.add_argument("--benchmark-ckpt", default=None,
                   help="frozen checkpoint to face net-vs-net at each eval (a HELD-OUT "
                        "signal reported alongside in-distribution eval -- A and B in one run)")
    p.add_argument("--benchmark-episodes", type=int, default=50)
    p.add_argument("--opponent-mix", default=None,
                   help="train against a WEIGHTED MIXTURE sampled per episode instead of a "
                        "single opponent. Spec: 'kind:weight,...' e.g. "
                        "'maxbp:0.1,type-aware:0.2,speed-aware:0.4,selfplay:0.3'. The "
                        "'selfplay' member is the frozen net from --opponent-ckpt (samples "
                        "from its policy). Heuristic members anchor the learner so self-play "
                        "can't drift it in a wrong direction.")
    p.add_argument("--opponent-ckpt", default=None,
                   help="frozen net used by the 'selfplay' member of --opponent-mix.")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    os.makedirs(CKPT_DIR, exist_ok=True)
    run_id = f"ppo_{args.opponent}_{args.format}_{time.strftime('%Y%m%d-%H%M%S')}_seed{args.seed}"
    ckpt_path = os.path.join(CKPT_DIR, run_id + ".pt")
    print(f"run_id={run_id} -> {ckpt_path}")

    team = None if "randombattle" in args.format else PoolTeambuilder(seed=args.seed)
    if team is not None:
        print(f"team pool ({len(team.labels)}): {team.labels}")
    env = VGCSinglesEnv(battle_format=args.format, strict=False, team=team)
    net = VGCPolicyValueNet()
    if args.init:
        ck = torch.load(args.init, map_location="cpu")
        net.load_state_dict(ck["model"])
        print(f"warm-started from {args.init} (was eval_wr={ck.get('eval_wr')})")
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)

    # Held-out benchmark opponent: a frozen net we NEVER train against. Its win rate is the
    # honest progress signal when we're training against a scripted bot (Option B).
    bench_net = load_net(args.benchmark_ckpt)[0] if args.benchmark_ckpt else None
    def bench_opp(b, m, r):
        return _greedy_action(bench_net, embed_battle(b), m)

    # Build the weighted training pool (opp_fn callables). Single opponent unless --opponent-mix.
    opp_net = load_net(args.opponent_ckpt)[0] if args.opponent_ckpt else None
    if args.opponent_mix:
        pool, weights, labels = [], [], []
        for tok in args.opponent_mix.split(","):
            kind, _, w = tok.partition(":")
            kind = kind.strip()
            if kind == "selfplay":
                if opp_net is None:
                    raise SystemExit("--opponent-mix has 'selfplay' but --opponent-ckpt not given")
                pool.append(_net_opp_fn(opp_net))
            else:
                pool.append(lambda b, m, r, k=kind: opponent_action(k, b, m, r))
            weights.append(float(w) if w else 1.0)
            labels.append(kind)
        weights = np.array(weights, dtype=np.float64)
        weights /= weights.sum()
        train_desc = "mix(" + ", ".join(f"{l}:{p:.2f}" for l, p in zip(labels, weights)) + ")"
    else:
        pool = [lambda b, m, r: opponent_action(args.opponent, b, m, r)]
        weights = np.array([1.0])
        train_desc = args.opponent

    env.reset()
    learner, opp = env.possible_agents[0], env.possible_agents[1]
    print(f"learner={learner} opp={opp} train_opponent={train_desc} yardstick={args.opponent}")
    print(f"initial held-out win rate: "
          f"{evaluate(env, net, args.opponent, rng, learner, opp, args.eval_episodes):.2f}")

    start = time.perf_counter()
    ep_count = 0
    for update in range(1, args.updates + 1):
        batch, train_wr = collect_rollout(env, net, pool, weights, rng, learner, opp,
                                           args.episodes_per_update, args.gamma, args.lam)
        ep_count += args.episodes_per_update
        stats = ppo_update(net, opt, batch, args.epochs, args.minibatch, args.clip,
                           args.value_coef, args.entropy_coef, rng,
                           args.target_kl if args.target_kl > 0 else None)
        print(f"update {update:3d} | train_wr {train_wr:.2f} | "
              f"pi {stats['pi']:+.3f} v {stats['v']:.3f} H {stats['H']:.3f} "
              f"kl {stats['kl']:+.4f} ep {stats['ep']} | eps {ep_count} | "
              f"{ep_count / (time.perf_counter() - start):.2f} ep/s")

        if update % args.eval_every == 0 or update == args.updates:
            wr = evaluate(env, net, args.opponent, rng, learner, opp, args.eval_episodes)
            line = f"  >> eval vs {args.opponent}: {wr:.2f}"
            bench_wr = None
            if bench_net is not None:
                net.eval()
                bench_wr = play_match(env, net, learner, opp, bench_opp, rng,
                                      args.benchmark_episodes)
                net.train()
                line += f" | vs benchmark(frozen): {bench_wr:.2f}"
            print(line)
            torch.save({"model": net.state_dict(), "update": update, "eval_wr": wr,
                        "benchmark_wr": bench_wr, "opponent": args.opponent,
                        "seed": args.seed, "run_id": run_id}, ckpt_path)

    env.close()
    print(f"done. total episodes={ep_count}, wall={time.perf_counter() - start:.1f}s")


if __name__ == "__main__":
    main()

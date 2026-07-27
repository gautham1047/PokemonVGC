"""Phase 1 minimal RL loop: validate env -> policy -> optimizer -> checkpoint -> eval.

Algorithm: REINFORCE with a value baseline (advantage actor-critic on Monte Carlo
returns). Deliberately the simplest thing that exercises the whole loop with action
masking; PPO is a documented later upgrade. Reward is sparse (+1 win / -1 loss).

The learner is agent1 in poke-env's parallel SinglesEnv; agent2 is a scripted opponent
(random or max-base-power). We drive both sides each step and record transitions only
for the learner.

Run (from project root, with the Showdown server running):
    python -m vgc.train --updates 40 --episodes-per-update 10 --opponent random
"""

import argparse
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Categorical

from vgc.model import VGCPolicyValueNet
from vgc.opponents import opponent_action
from vgc.state_encoding import VGCSinglesEnv
from vgc.teams import PoolTeambuilder

CKPT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "checkpoints")


def run_episode(env, net, opp_kind, rng, learner, opp, greedy=False, record=True):
    """Play one battle. Returns (transitions, won). transitions is None if not recording.

    transitions: dict of lists -> obs, mask, action, logp, value, reward.
    """
    obs, _ = env.reset()
    obss, masks, actions = [], [], []
    won = None
    while env.agents:
        acts = {}
        # Only act/record for an agent on steps where it is actually to move; the env
        # ignores actions for non-moving agents, and recording them would feed the
        # policy gradient junk transitions (the outcome attributed to a no-op action).
        if env.agent1_to_move:
            l_obs = torch.from_numpy(obs[learner]["observation"]).float().unsqueeze(0)
            l_mask = torch.from_numpy(obs[learner]["action_mask"]).float().unsqueeze(0)
            logits, _ = net(l_obs, l_mask)
            action = torch.argmax(logits, dim=-1) if greedy else Categorical(logits=logits).sample()
            acts[learner] = np.int64(action.item())
            if record:
                obss.append(obs[learner]["observation"])
                masks.append(obs[learner]["action_mask"])
                actions.append(action.item())
        if env.agent2_to_move:
            acts[opp] = opponent_action(opp_kind, env.battle2,
                                        obs[opp]["action_mask"], rng)

        obs, reward, term, trunc, _ = env.step(acts)
        r = reward.get(learner, 0.0)
        if r != 0.0:
            won = r > 0

    if won is None:  # safety: derive from last reward if loop exited oddly
        won = False
    if not record:
        return None, won
    # Sparse reward: only the terminal outcome is nonzero. Attribute it to the sequence
    # of decisions the learner actually made (last decision gets the ±1); main() then
    # discounts it back over those decisions.
    rewards = np.zeros(len(actions), dtype=np.float32)
    if len(actions) > 0:
        rewards[-1] = 1.0 if won else -1.0
    return {
        "obs": np.array(obss, dtype=np.float32),
        "mask": np.array(masks, dtype=np.float32),
        "action": np.array(actions, dtype=np.int64),
        "reward": rewards,
    }, won


def discounted_returns(rewards, gamma):
    out = np.zeros_like(rewards)
    r = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        r = rewards[t] + gamma * r
        out[t] = r
    return out


def evaluate(env, net, opp_kind, rng, learner, opp, n):
    net.eval()
    wins = 0
    with torch.no_grad():
        for _ in range(n):
            _, won = run_episode(env, net, opp_kind, rng, learner, opp,
                                 greedy=True, record=False)
            wins += int(won)
    net.train()
    return wins / n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--updates", type=int, default=40)
    p.add_argument("--episodes-per-update", type=int, default=10)
    p.add_argument("--opponent",
                   choices=["random", "maxbp", "type-aware", "speed-aware", "heuristic"],
                   default="random")
    p.add_argument("--format", default="gen9ou",
                   help="Battle format. gen9ou (default) draws from the fixed team pool; "
                        "gen9randombattle uses server-generated random teams (no pool).")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--entropy-coef", type=float, default=0.01)
    p.add_argument("--value-coef", type=float, default=0.5)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--eval-episodes", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    os.makedirs(CKPT_DIR, exist_ok=True)
    # One checkpoint file per run (opponent + start time + seed) so runs never clobber
    # each other. Updated in place at each eval, so it always holds this run's latest.
    run_id = f"{args.opponent}_{args.format}_{time.strftime('%Y%m%d-%H%M%S')}_seed{args.seed}"
    ckpt_path = os.path.join(CKPT_DIR, run_id + ".pt")
    print(f"run_id={run_id} -> {ckpt_path}")

    # Non-random formats need teams; draw from the fixed archetype pool (seeded so both
    # sides sample reproducibly). Random battles generate teams server-side.
    team = None if "randombattle" in args.format else PoolTeambuilder(seed=args.seed)
    if team is not None:
        print(f"team pool ({len(team.labels)}): {team.labels}")
    env = VGCSinglesEnv(battle_format=args.format, strict=False, team=team)
    net = VGCPolicyValueNet()
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)

    env.reset()  # establishes stable agent usernames
    learner, opp = env.possible_agents[0], env.possible_agents[1]
    print(f"learner={learner} opp={opp} opponent_kind={args.opponent}")
    print(f"initial held-out win rate: "
          f"{evaluate(env, net, args.opponent, rng, learner, opp, args.eval_episodes):.2f}")

    start = time.perf_counter()
    ep_count = 0
    for update in range(1, args.updates + 1):
        batch_obs, batch_mask, batch_act, batch_ret = [], [], [], []
        wins = 0
        for _ in range(args.episodes_per_update):
            tr, won = run_episode(env, net, args.opponent, rng, learner, opp)
            wins += int(won)
            ep_count += 1
            ret = discounted_returns(tr["reward"], args.gamma)
            batch_obs.append(tr["obs"])
            batch_mask.append(tr["mask"])
            batch_act.append(tr["action"])
            batch_ret.append(ret)

        obs_t = torch.from_numpy(np.concatenate(batch_obs)).float()
        mask_t = torch.from_numpy(np.concatenate(batch_mask)).float()
        act_t = torch.from_numpy(np.concatenate(batch_act)).long()
        ret_t = torch.from_numpy(np.concatenate(batch_ret)).float()

        logits, values = net(obs_t, mask_t)
        dist = Categorical(logits=logits)
        adv = ret_t - values.detach()
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        policy_loss = -(dist.log_prob(act_t) * adv).mean()
        value_loss = F.mse_loss(values, ret_t)
        entropy = dist.entropy().mean()
        loss = policy_loss + args.value_coef * value_loss - args.entropy_coef * entropy

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()

        train_wr = wins / args.episodes_per_update
        print(f"update {update:3d} | train_wr {train_wr:.2f} | "
              f"loss {loss.item():+.3f} (pi {policy_loss.item():+.3f} "
              f"v {value_loss.item():.3f} H {entropy.item():.3f}) | "
              f"eps {ep_count} | {ep_count / (time.perf_counter() - start):.2f} ep/s")

        if update % args.eval_every == 0 or update == args.updates:
            wr = evaluate(env, net, args.opponent, rng, learner, opp, args.eval_episodes)
            print(f"  >> held-out win rate: {wr:.2f}")
            torch.save({
                "model": net.state_dict(),
                "update": update,
                "eval_wr": wr,
                "opponent": args.opponent,
                "seed": args.seed,
                "run_id": run_id,
            }, ckpt_path)

    env.close()
    print(f"done. total episodes={ep_count}, "
          f"wall={time.perf_counter() - start:.1f}s")


if __name__ == "__main__":
    main()

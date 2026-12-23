"""Stage 2: masked PPO for four seats, with a KL anchor and an opponent league.

Every seat played by the learner contributes its own trajectory. The only reward
is 1 for winning, so the critic is the value head's own-seat win probability and
it is trained as a four-way classification of who won.

The anchor (CatanGRIP-style) is a frozen copy, normally the imitation model:
``kl_coef * KL(pi || anchor)`` keeps self-play from drifting away from it.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch

from . import data as D
from .budget import Budget
from .env import EnvProtocol
from .losses import outcome_losses
from .model import BoardGNN
from .policy import NetworkPolicy, Policy, RandomPolicy, sample_rows


@dataclass
class PPOConfig:
    iterations: int = 100
    lr: float = 3e-4
    epochs: int = 4
    minibatch: int = 256
    clip: float = 0.2
    value_coef: float = 0.5
    aux_coef: float = 0.1
    entropy_coef: float = 0.01
    kl_coef: float = 0.1  # 0 disables the anchor
    gae_lambda: float = 0.95
    grad_clip: float = 0.5
    self_play_prob: float = 0.5  # otherwise the other seats come from the league
    pool_size: int = 8
    snapshot_every: int = 5


class League:
    """Frozen past selves, plus a uniform-random seat filler to start from."""

    def __init__(self, size: int):
        self.size = size
        self.pool: list[Policy] = [RandomPolicy()]

    def add(self, model: BoardGNN) -> None:
        frozen = copy.deepcopy(model).eval().requires_grad_(False)
        self.pool.append(NetworkPolicy(frozen))
        del self.pool[: max(len(self.pool) - self.size, 0)]

    def sample(self, rng: np.random.Generator) -> Policy:
        return self.pool[rng.integers(len(self.pool))]


@dataclass
class Rollout:
    data: D.Dataset
    log_prob: np.ndarray
    advantage: np.ndarray

    def __len__(self) -> int:
        return len(self.data)


def gae(values: list[float], reward: float, lam: float) -> np.ndarray:
    """Advantages of one seat's decisions when only the last one is rewarded."""
    adv = np.zeros(len(values), np.float32)
    running, nxt = 0.0, reward
    for t in reversed(range(len(values))):
        running = nxt - values[t] + lam * running
        adv[t] = running
        nxt = values[t]
    return adv


def collect(
    env: EnvProtocol,
    model: BoardGNN,
    league: League,
    cfg: PPOConfig,
    rng: np.random.Generator,
    budget: Budget | None = None,
) -> Rollout | None:
    """Play one full game in every env and keep the learner's decisions.

    ``None`` if the budget runs out first.
    """
    budget = budget or Budget()
    env.reset(rng.integers(0, 2**31, env.num_envs))
    seat_policy: list[list[Policy | None]] = []  # None marks the learner
    for _ in range(env.num_envs):
        seats: list[Policy | None] = [None] * 4
        if rng.random() >= cfg.self_play_prob:
            learner = rng.integers(4)
            seats = [None if s == learner else league.sample(rng) for s in range(4)]
        seat_policy.append(seats)

    # trajectories[(env, seat)] = list of (obs, action, log_prob, value)
    trajectories: dict[tuple[int, int], list[tuple]] = {}
    results = [None] * env.num_envs
    model.eval()
    while any(r is None for r in results):
        if budget.expired():
            return None
        obs, seats = env.observe()
        actions = np.zeros(env.num_envs, np.int64)
        groups: dict[int, tuple[Policy | None, list[int]]] = {}
        for i in range(env.num_envs):
            policy = None if results[i] is not None else seat_policy[i][seats[i]]
            groups.setdefault(id(policy), (policy, []))[1].append(i)

        for policy, rows in groups.values():
            sub = obs[np.array(rows)]
            if policy is not None:
                actions[rows] = policy.act(sub, rng)
                continue
            with torch.no_grad():
                out = model.forward_obs(sub)
            log_probs = out.logits.double().log_softmax(-1).cpu().numpy()
            values = out.win_probs()[:, 0].cpu().numpy()
            chosen = sample_rows(np.exp(log_probs), rng)
            actions[rows] = chosen
            for j, i in enumerate(rows):
                if results[i] is None and sub.mask[j].sum() > 1:
                    trajectories.setdefault((i, int(seats[i])), []).append(
                        (sub[j], int(chosen[j]), log_probs[j, chosen[j]], float(values[j]))
                    )
        for i, result in enumerate(env.step(actions)):
            if result is not None:
                results[i] = result

    recorder = D.Recorder(env.num_envs)
    log_prob, advantage = [], []
    for (i, seat), steps in trajectories.items():
        result = results[i]
        values = [s[3] for s in steps]
        # A truncated game has no outcome: bootstrap from the last value.
        reward = values[-1] if result.winner < 0 else float(result.winner == seat)
        advantage.append(gae(values, reward, cfg.gae_lambda))
        for obs, action, lp, _ in steps:
            recorder.add(i, obs, seat, action)
            log_prob.append(lp)
        recorder.finish(i, result)
    return Rollout(recorder.dataset(), np.array(log_prob, np.float32), np.concatenate(advantage))


def masked_kl(log_p: torch.Tensor, log_q: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """``KL(p || q)`` per row over the legal actions."""
    zero = torch.zeros_like(log_p)
    return (log_p.exp() * torch.where(mask, log_p - log_q, zero)).sum(-1)


def ppo_update(
    model: BoardGNN,
    optimizer: torch.optim.Optimizer,
    rollout: Rollout,
    cfg: PPOConfig,
    anchor: BoardGNN | None,
    rng: np.random.Generator,
) -> dict[str, float]:
    device = next(model.parameters()).device
    adv = rollout.advantage
    adv = (adv - adv.mean()) / (adv.std() + 1e-6)
    totals: dict[str, float] = {}
    batches = 0
    model.train()
    for _ in range(cfg.epochs):
        order = rng.permutation(len(rollout))
        for start in range(0, len(order), cfg.minibatch):
            idx = order[start : start + cfg.minibatch]
            batch = rollout.data[idx]
            out = model.forward_obs(batch.obs)
            mask, action, winner, placement, vps, old_lp, a = (
                torch.from_numpy(x).to(device)
                for x in (
                    batch.obs.mask,
                    batch.action,
                    batch.winner,
                    batch.placement,
                    batch.vps,
                    rollout.log_prob[idx],
                    adv[idx],
                )
            )
            log_probs = out.log_probs()
            lp = log_probs.gather(1, action[:, None]).squeeze(1)
            ratio = (lp - old_lp).exp()
            policy = -torch.min(ratio * a, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * a).mean()
            value, aux = outcome_losses(out, winner, placement, vps)
            entropy = -masked_kl(log_probs, torch.zeros_like(log_probs), mask).mean()
            kl = torch.zeros((), device=device)
            if anchor is not None and cfg.kl_coef > 0:
                with torch.no_grad():
                    anchor_lp = anchor.forward_obs(batch.obs).log_probs()
                kl = masked_kl(log_probs, anchor_lp, mask).mean()
            loss = (
                policy
                + cfg.value_coef * value
                + cfg.aux_coef * aux
                - cfg.entropy_coef * entropy
                + cfg.kl_coef * kl
            )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            for name, v in (
                ("loss", loss),
                ("policy_loss", policy),
                ("value_loss", value),
                ("entropy", entropy),
                ("anchor_kl", kl),
            ):
                totals[name] = totals.get(name, 0.0) + v.item()
            batches += 1
    return {k: v / batches for k, v in totals.items()}


def train_ppo(
    model: BoardGNN,
    env: EnvProtocol,
    cfg: PPOConfig,
    anchor: BoardGNN | None = None,
    budget: Budget | None = None,
    seed: int = 0,
) -> dict[str, float]:
    budget = budget or Budget()
    rng = np.random.default_rng(seed)
    if anchor is not None:
        anchor = copy.deepcopy(anchor).eval().requires_grad_(False)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    league = League(cfg.pool_size)
    metrics, iterations, decisions = {}, 0, 0
    while iterations < cfg.iterations and not budget.expired():
        rollout = collect(env, model, league, cfg, rng, budget)
        if rollout is None:
            break
        metrics = ppo_update(model, opt, rollout, cfg, anchor, rng)
        iterations += 1
        decisions += len(rollout)
        if iterations % cfg.snapshot_every == 0:
            league.add(model)
    return metrics | {"iterations": iterations, "decisions": decisions}

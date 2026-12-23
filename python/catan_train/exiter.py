"""Stage 3: Expert Iteration.

A search that is stronger than the raw network plays, the policy head learns its
visit counts and the value head learns who actually won.

``RootSearch`` is deliberately small: PUCT at the root only, each simulation
applying one action to a reseeded copy of the game and asking the network what
the resulting position is worth to the root seat. Anything with the same
``visits`` method (SO-ISMCTS, turn search) replaces it without touching the
training code.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import torch

from . import actions as A
from . import data as D
from . import topology as topo
from .budget import Budget
from .env import SearchableEnv
from .losses import outcome_losses
from .model import BoardGNN
from .policy import sample_rows


class Search(Protocol):
    def visits(self, env: SearchableEnv, rows: list[int], rng: np.random.Generator) -> np.ndarray:
        """``[len(rows), 296]`` visit counts for the listed games."""
        ...


class RootSearch:
    def __init__(self, model: BoardGNN, simulations: int = 32, c_puct: float = 1.5):
        self.model, self.simulations, self.c_puct = model, simulations, c_puct

    def visits(self, env: SearchableEnv, rows: list[int], rng: np.random.Generator) -> np.ndarray:
        obs, seats = env.observe()
        obs, seats = obs[np.array(rows)], seats[rows]
        self.model.eval()
        with torch.no_grad():
            out = self.model.forward_obs(obs)
        prior = out.logits.softmax(-1).cpu().numpy()
        root_value = out.win_probs()[:, 0].cpu().numpy()
        n = np.zeros((len(rows), A.ACTION_SPACE), np.float32)
        w = np.zeros_like(n)

        for _ in range(self.simulations):
            # Unvisited actions start at the parent's value.
            q = np.where(n > 0, w / np.maximum(n, 1), root_value[:, None])
            u = self.c_puct * prior * np.sqrt(n.sum(-1, keepdims=True) + 1) / (1 + n)
            score = np.where(obs.mask, q + u, -np.inf)
            picks = score.argmax(-1)

            value = np.zeros(len(rows), np.float32)
            leaves, owners = [], []
            for j, i in enumerate(rows):
                game = env.clone_game(i, int(rng.integers(2**31)))
                result = game.step(np.array([picks[j]]))[0]
                if result is not None:
                    value[j] = (
                        root_value[j] if result.winner < 0 else float(result.winner == seats[j])
                    )
                    continue
                leaf, leaf_seat = game.observe()
                leaves.append(leaf)
                owners.append((j, int(leaf_seat[0])))
            if leaves:
                with torch.no_grad():
                    probs = self.model.forward_obs(obs.cat(leaves)).win_probs().cpu().numpy()
                for p, (j, leaf_seat) in zip(probs, owners):
                    value[j] = p[(seats[j] - leaf_seat) % 4]
            index = (np.arange(len(rows)), picks)
            n[index] += 1
            w[index] += value
        return n


@dataclass
class ExItConfig:
    iterations: int = 10
    games_per_iter: int = 16
    temperature: float = 1.0
    lr: float = 3e-4
    weight_decay: float = 1e-4
    batch_size: int = 256
    train_steps: int = 64
    window: int = 4  # iterations kept in the replay buffer
    value_coef: float = 1.0
    aux_coef: float = 0.25
    grad_clip: float = 1.0
    d6: bool = False


def self_play(
    env: SearchableEnv,
    search: Search,
    games: int,
    temperature: float,
    rng: np.random.Generator,
    budget: Budget | None = None,
) -> D.Dataset | None:
    """Like ``data.generate``, with the search's visit counts."""
    budget = budget or Budget()
    recorder = D.Recorder(env.num_envs)
    played = 0
    while played < games and not budget.expired():
        env.reset(rng.integers(0, 2**31, env.num_envs))
        live = set(range(env.num_envs))
        while live and not budget.expired():
            obs, seats = env.observe()
            actions = obs.mask.argmax(-1)  # forced moves and finished games
            rows = [i for i in sorted(live) if obs.mask[i].sum() > 1]
            if rows:
                visits = search.visits(env, rows, rng)
                weights = visits.astype(np.float64) ** (1.0 / temperature)
                actions[rows] = sample_rows(weights, rng)
                for i, v in zip(rows, visits):
                    recorder.add(i, obs[i], int(seats[i]), int(actions[i]), v)
            for i, result in enumerate(env.step(actions)):
                if result is not None:
                    recorder.finish(i, result)
                    live.discard(i)
        played += env.num_envs
    return recorder.dataset()


def exit_step(
    model: BoardGNN, optimizer: torch.optim.Optimizer, batch: D.Dataset, cfg: ExItConfig
) -> dict[str, float]:
    device = next(model.parameters()).device
    model.train()
    out = model.forward_obs(batch.obs)
    visits, winner, placement, vps = (
        torch.from_numpy(x).to(device)
        for x in (batch.visits, batch.winner, batch.placement, batch.vps)
    )
    target = visits / visits.sum(-1, keepdim=True)
    # Illegal entries have log-prob ~ -1e38; their target is 0, so drop them.
    log_probs = torch.where(target > 0, out.log_probs(), torch.zeros_like(target))
    policy = -(target * log_probs).sum(-1).mean()
    value, aux = outcome_losses(out, winner, placement, vps)
    loss = policy + cfg.value_coef * value + cfg.aux_coef * aux
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
    optimizer.step()
    return {"loss": loss.item(), "policy_loss": policy.item(), "value_loss": value.item()}


def train_exit(
    model: BoardGNN,
    env: SearchableEnv,
    cfg: ExItConfig,
    search: Search | None = None,
    budget: Budget | None = None,
    seed: int = 0,
) -> dict[str, float]:
    budget = budget or Budget()
    rng = np.random.default_rng(seed)
    search = search or RootSearch(model)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    buffer: deque[D.Dataset] = deque(maxlen=cfg.window)
    metrics, iterations = {}, 0
    while iterations < cfg.iterations and not budget.expired():
        games = self_play(env, search, cfg.games_per_iter, cfg.temperature, rng, budget)
        if games is None:
            break
        buffer.append(games)
        data = D.Dataset.cat(list(buffer))
        for _ in range(cfg.train_steps):
            if budget.expired():
                break
            batch = data[rng.integers(0, len(data), min(cfg.batch_size, len(data)))]
            if cfg.d6:
                batch = batch.augment(rng.integers(0, topo.N_SYMMETRIES, len(batch)))
            metrics = exit_step(model, opt, batch, cfg)
        iterations += 1
    return metrics | {"iterations": iterations}

"""Stage 3: Expert Iteration.

A search that is stronger than the raw network plays, the policy head learns its
visit counts and the value head learns who actually won.

On the real engine the search is ``NativeSearch``, the IS-MCTS of
``catan-bots`` behind ``catan_py.VecEnv.search``. ``RootSearch`` is for the
mock, and is deliberately small: PUCT at the root only, each simulation applying
one action to a reseeded copy of the game and asking the network what the
resulting position is worth to the root seat.
"""

from __future__ import annotations

import tempfile
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from math import prod
from pathlib import Path
from typing import Protocol

import numpy as np
import torch

from . import actions as A
from . import data as D
from . import features as F
from . import topology as topo
from .budget import Budget
from .ctnn import export_ctnn
from .env import EnvProtocol, SearchableEnv
from .losses import outcome_losses
from .model import BoardGNN
from .policy import sample_rows


BACKENDS = ("torch", "cpu", "mlx")


class Search(Protocol):
    def refresh(self) -> None:
        """Take in the model's new weights, before a round of self-play."""
        ...

    def visits(self, env: EnvProtocol, rows: list[int], rng: np.random.Generator) -> np.ndarray:
        """``[len(rows), 296]`` visit counts for the listed games."""
        ...


def torch_evaluator(model: BoardGNN) -> Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """``model``, on its own device, as ``catan_py`` asks an evaluator:
    flat observations ``[B, flat_dim]`` to unmasked policy and value logits."""
    shapes = model.config.input_shapes()
    splits = np.cumsum([prod(shape) for shape in shapes])[:-1]

    def evaluate(flat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        parts = np.split(flat, splits, axis=1)
        # The engine reads only the legal actions, so nothing is masked here.
        mask = np.ones((len(flat), A.ACTION_SPACE), dtype=bool)
        obs = F.Obs(
            *(p.reshape(-1, *s) for p, s in zip(parts, shapes, strict=True)),
            mask,
            schema=model.config.obs_schema,
        )
        with torch.no_grad():
            out = model.forward_obs(obs)
        return out.logits.float().cpu().numpy(), out.value_logits.float().cpu().numpy()

    return evaluate


class NativeSearch:
    """The engine's IS-MCTS over a ``CatanEnv``. It sees what the acting seat
    sees, with its card counting, and guesses the rest in every simulation.

    ``backend`` says who runs ``model``: "torch" here, on the model's device, in
    batches over the searched games; "mlx" the same on an Apple GPU; "cpu" in
    Rust, one game per core. By default it is "cpu" for a model on the CPU, where
    Rust is several times faster than torch, and "torch" for one on a GPU. With
    no model, the engine's hand-written evaluator judges instead: a teacher that
    needs no training.
    """

    def __init__(
        self, model: BoardGNN | None = None, simulations: int = 32, backend: str | None = None
    ):
        if backend is None:
            on_cpu = model is None or next(model.parameters()).device.type == "cpu"
            backend = "cpu" if on_cpu else "torch"
        if backend not in BACKENDS:
            raise ValueError(f"unknown backend {backend!r}, have {list(BACKENDS)}")
        self.model, self.simulations, self.backend = model, simulations, backend
        self.refresh()

    def refresh(self) -> None:
        if self.model is None:
            self.evaluator = "heuristic"
        elif self.backend == "torch":
            self.model.eval()
            self.evaluator = torch_evaluator(self.model)
        else:
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "model.ctnn"
                export_ctnn(self.model, path)
                if self.backend == "cpu":
                    import catan_py

                    self.evaluator = catan_py.Network(path)
                else:
                    from .mlx_eval import MlxEvaluator

                    self.evaluator = MlxEvaluator(path)

    def visits(self, env: EnvProtocol, rows: list[int], rng: np.random.Generator) -> np.ndarray:
        return env.search(
            rows,
            simulations=self.simulations,
            evaluator=self.evaluator,
            seed=int(rng.integers(2**63)),
        )


class RootSearch:
    def __init__(self, model: BoardGNN, simulations: int = 32, c_puct: float = 1.5):
        self.model, self.simulations, self.c_puct = model, simulations, c_puct

    def refresh(self) -> None:
        pass  # it asks the model itself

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


def search_for(
    env: EnvProtocol, model: BoardGNN, simulations: int = 32, backend: str | None = None
) -> Search:
    """The search that runs on ``env``."""
    if hasattr(env, "search"):
        return NativeSearch(model, simulations, backend)
    return RootSearch(model, simulations)


def self_play(
    env: EnvProtocol,
    search: Search,
    games: int,
    temperature: float,
    rng: np.random.Generator,
    budget: Budget | None = None,
) -> D.Dataset | None:
    """``data.record_games`` with the search in every seat."""

    def choose(obs, rows):
        actions = obs.mask[rows].argmax(-1)  # forced moves are not searched
        visits = np.zeros((len(rows), A.ACTION_SPACE), np.float32)
        branching = obs.mask[rows].sum(-1) > 1
        if branching.any():
            visits[branching] = search.visits(env, rows[branching].tolist(), rng)
            weights = visits[branching].astype(np.float64) ** (1.0 / temperature)
            actions[branching] = sample_rows(weights, rng)
        return actions, visits

    return D.record_games(env, choose, games, rng, budget)


def exit_step(
    model: BoardGNN, optimizer: torch.optim.Optimizer, batch: D.Dataset, cfg: ExItConfig
) -> dict[str, float]:
    device = next(model.parameters()).device
    model.train()
    out = model.forward_obs(batch.obs)
    visits = torch.from_numpy(batch.visits).to(device)
    target = visits / visits.sum(-1, keepdim=True)
    # Illegal entries have log-prob ~ -1e38; their target is 0, so drop them.
    log_probs = torch.where(target > 0, out.log_probs(), torch.zeros_like(target))
    policy = -(target * log_probs).sum(-1).mean()
    value, aux = outcome_losses(out, batch)
    loss = policy + cfg.value_coef * value + cfg.aux_coef * aux
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
    optimizer.step()
    stats = torch.stack((loss, policy, value)).tolist()  # one device sync
    return dict(zip(("loss", "policy_loss", "value_loss"), stats, strict=True))


def train_exit(
    model: BoardGNN,
    env: EnvProtocol,
    cfg: ExItConfig,
    search: Search | None = None,
    budget: Budget | None = None,
    seed: int = 0,
) -> dict[str, float]:
    budget = budget or Budget()
    rng = np.random.default_rng(seed)
    search = search or search_for(env, model)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    buffer: deque[D.Dataset] = deque(maxlen=cfg.window)
    metrics, iterations = {}, 0
    while iterations < cfg.iterations and not budget.expired():
        search.refresh()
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

"""Stage 1: behaviour cloning plus outcome prediction, with D6 augmentation.

``python -m catan_train.imitation data.npz --out model.ctnn``

BoardGNN is exactly D6-equivariant, so ``--d6`` does not change what it learns
(``tests/test_model.py`` shows the gradients are equal). The option is for
models or feature schemas that are not, and is therefore off by default.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np
import torch

from . import data as D
from . import topology as topo
from .budget import Budget
from .ctnn import export_ctnn
from .losses import outcome_losses
from .model import BoardGNN, ModelConfig


@dataclass
class ImitationConfig:
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 256
    epochs: int = 10
    value_coef: float = 1.0
    aux_coef: float = 0.25
    grad_clip: float = 1.0
    d6: bool = False


def imitation_loss(
    model: BoardGNN, batch: D.Dataset, cfg: ImitationConfig
) -> tuple[torch.Tensor, dict[str, float]]:
    device = next(model.parameters()).device
    out = model.forward_obs(batch.obs)
    action, winner, placement, vps = (
        torch.from_numpy(a).to(device)
        for a in (batch.action, batch.winner, batch.placement, batch.vps)
    )
    policy = -out.log_probs().gather(1, action[:, None]).mean()
    value, aux = outcome_losses(out, winner, placement, vps)
    loss = policy + cfg.value_coef * value + cfg.aux_coef * aux
    accuracy = (out.logits.argmax(-1) == action).float().mean()
    return loss, {
        "loss": loss.item(),
        "policy_loss": policy.item(),
        "value_loss": value.item(),
        "aux_loss": aux.item(),
        "accuracy": accuracy.item(),
    }


def imitation_step(
    model: BoardGNN,
    optimizer: torch.optim.Optimizer,
    batch: D.Dataset,
    cfg: ImitationConfig,
) -> dict[str, float]:
    loss, metrics = imitation_loss(model, batch, cfg)
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
    optimizer.step()
    return metrics


def train_imitation(
    model: BoardGNN,
    dataset: D.Dataset,
    cfg: ImitationConfig,
    budget: Budget | None = None,
    seed: int = 0,
) -> dict[str, float]:
    budget = budget or Budget()
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps, metrics = 0, {}
    for _ in range(cfg.epochs):
        order = rng.permutation(len(dataset))
        for start in range(0, len(order), cfg.batch_size):
            if budget.expired():
                return metrics | {"steps": steps}
            batch = dataset[order[start : start + cfg.batch_size]]
            if cfg.d6:
                batch = batch.augment(rng.integers(0, topo.N_SYMMETRIES, len(batch)))
            metrics = imitation_step(model, opt, batch, cfg)
            steps += 1
    return metrics | {"steps": steps}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("data", nargs="+", help=".npz or .jsonl trajectory files")
    p.add_argument("--out", required=True, help="output .ctnn")
    p.add_argument("--epochs", type=int, default=ImitationConfig.epochs)
    p.add_argument("--batch-size", type=int, default=ImitationConfig.batch_size)
    p.add_argument("--lr", type=float, default=ImitationConfig.lr)
    p.add_argument("--d6", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)

    torch.manual_seed(args.seed)
    dataset = D.Dataset.cat([D.load(path) for path in args.data])
    model = BoardGNN(ModelConfig.for_spec(dataset.obs.spec())).to(args.device)
    cfg = ImitationConfig(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, d6=args.d6)
    print(train_imitation(model, dataset, cfg, seed=args.seed))
    export_ctnn(model, args.out)


if __name__ == "__main__":
    main()

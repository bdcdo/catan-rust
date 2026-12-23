"""Seat-rotated matches: one candidate against three copies of a baseline."""

from __future__ import annotations

import numpy as np

from catan_train.env import EnvProtocol, play_round
from catan_train.policy import Policy

from .sprt import SPRT, summarize

DEFAULT_SPRT = SPRT()


def play_block(
    env: EnvProtocol,
    candidate: Policy,
    baseline: Policy,
    board_seeds: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Play every board four times. Returns per-board scores and truncated games."""
    score = np.zeros(env.num_envs)
    truncated = np.zeros(env.num_envs, np.int64)
    for candidate_seat in range(4):

        def act(obs, seats, rows, seat=candidate_seat):
            mine = seats[rows] == seat
            actions = np.zeros(len(rows), np.int64)
            for policy, chosen in ((candidate, mine), (baseline, ~mine)):
                if chosen.any():
                    actions[chosen] = policy.act(obs[rows[chosen]], rng)
            return actions

        results = play_round(env, board_seeds, act)
        for i, result in enumerate(results):
            if result.winner < 0:
                truncated[i] += 1
                score[i] += 0.25  # an unfinished game is a four-way draw
            else:
                score[i] += result.winner == candidate_seat
    return score / 4, truncated


def evaluate(
    env: EnvProtocol,
    candidate: Policy,
    baseline: Policy,
    sprt: SPRT = DEFAULT_SPRT,
    max_blocks: int = 512,
    seed: int = 0,
) -> dict:
    rng = np.random.default_rng(seed)
    blocks: list[float] = []
    truncated, verdict = 0, "continue"
    while len(blocks) < max_blocks and verdict == "continue":
        scores, cut = play_block(
            env, candidate, baseline, rng.integers(0, 2**31, env.num_envs), rng
        )
        keep = max_blocks - len(blocks)
        blocks.extend(scores[:keep].tolist())
        truncated += int(cut[:keep].sum())
        verdict = sprt.verdict(blocks)
    return summarize(blocks) | {
        "blocks": len(blocks),
        "games": 4 * len(blocks),
        "truncated_games": truncated,
        "sprt": {
            "elo0": sprt.elo0,
            "elo1": sprt.elo1,
            "alpha": sprt.alpha,
            "beta": sprt.beta,
            "llr": sprt.llr(blocks),
            "bounds": list(sprt.bounds),
            "verdict": "inconclusive" if verdict == "continue" else verdict,
        },
    }

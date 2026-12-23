"""Seat-rotated matches: one candidate against three copies of a baseline."""

from __future__ import annotations

import numpy as np

from catan_train.env import EnvProtocol
from catan_train.policy import Policy

from .sprt import SPRT, summarize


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
        env.reset(board_seeds)
        results = [None] * env.num_envs
        while any(r is None for r in results):
            obs, seats = env.observe()
            actions = obs.mask.argmax(-1)
            for policy, mine in ((candidate, True), (baseline, False)):
                rows = np.array(
                    [
                        i
                        for i in range(env.num_envs)
                        if results[i] is None and (seats[i] == candidate_seat) == mine
                    ]
                )
                if len(rows):
                    actions[rows] = policy.act(obs[rows], rng)
            for i, result in enumerate(env.step(actions)):
                if result is not None:
                    results[i] = result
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
    sprt: SPRT = SPRT(),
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

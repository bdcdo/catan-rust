"""Throughput of the Python boundary: `python crates/catan-py/bench.py`.

Needs a release build (`maturin develop --release`).
"""

import os
import time

import numpy as np

import catan_py


def simulate(players, games, threads):
    start = time.perf_counter()
    stats = catan_py.simulate_batch(players, games, seed=1, n_threads=threads)
    return stats, time.perf_counter() - start


def vecenv(opponents, envs, steps):
    env = catan_py.VecEnv(envs, seed=1, opponents=opponents)
    obs, _ = env.reset()
    mask = obs["action_mask"]
    rng = np.random.default_rng(0)
    inside = 0.0
    for _ in range(steps):
        actions = (rng.random(mask.shape, dtype=np.float32) * mask).argmax(1).astype(np.int64)
        start = time.perf_counter()
        env.step(actions)
        inside += time.perf_counter() - start
    return envs * steps / inside


def main():
    cores = os.cpu_count()
    print(f"{cores} CPUs\n")
    print("simulate_batch, 10 000 games")
    for name in ("random", "value"):
        for threads in sorted({1, 2, 4, 8, cores}):
            if threads > cores:
                continue
            stats, seconds = simulate([name] * 4, 10_000, threads)
            print(
                f"  {name:9} {threads} threads: {seconds:6.2f} s, "
                f"{stats['decisions'] / seconds / 1e6:5.2f} M decisions/s, "
                f"{stats['decisions'] / stats['games']:.1f} decisions/game"
            )

    print("\nVecEnv, 1024 envs, agent decisions/s inside step()")
    for name in ("random", "value"):
        print(f"  {name:9} opponents: {vecenv([name] * 3, 1024, 200):>10,.0f}")
    for name, envs, steps in (("alphabeta", 64, 10), ("turn", 64, 10), ("mcts", 64, 3)):
        rate = vecenv([name] * 3, envs, steps)
        print(f"  {name:9} opponents: {rate:>10,.0f}")
    for width, layers, arch in ((256, 2, "mlp"), (64, 6, "gnn")):
        net = catan_py.Network.random(arch, width=width, layers=layers)
        rate = vecenv([net] * 3, 256, 10)
        print(f"  {arch} {width}x{layers} opponents: {rate:>10,.0f}")


if __name__ == "__main__":
    main()

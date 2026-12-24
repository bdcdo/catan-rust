"""Run one experiment end to end and append it to the ledger.

    python -m experiments.run experiments/configs/t1_smoke.json

The record holds everything needed to judge the result: config, seed, budget,
hardware, commit, per-stage metrics and the match against the baseline.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import importlib.util
import json
import os
import platform
import re
import subprocess
from dataclasses import asdict, fields, replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from catan_train import data as D
from catan_train import topology
from catan_train.budget import Budget
from catan_train.catan_env import CatanEnv
from catan_train.ctnn import export_ctnn, load_ctnn
from catan_train.env import MockCatanEnv
from catan_train.exiter import (
    BACKENDS,
    ExItConfig,
    NativeSearch,
    search_for,
    self_play,
    train_exit,
)
from catan_train.imitation import ImitationConfig, train_imitation
from catan_train.model import BoardGNN, ModelConfig, n_params
from catan_train.policy import BuildFirstPolicy, NetworkPolicy, RandomPolicy
from catan_train.ppo import PPOConfig, train_ppo

from .evaluate import evaluate
from .sprt import SPRT
from .tiers import budget_seconds, gpu_in_tier

ROOT = Path(__file__).resolve().parent
RECORDS = ROOT / "records"
RUNS = ROOT.parent / "runs"

ENVS = {"mock": MockCatanEnv, "catan": CatanEnv}
TEACHERS = ("build_first", "search")
# The teacher plays almost always its most visited move, with some variety.
TEACHER_TEMPERATURE = 0.25


def _pick(cls, d: dict):
    """Build a config dataclass from the keys that belong to it."""
    return cls(**{f.name: d[f.name] for f in fields(cls) if f.name in d})


def _check_keys(where: str, d: dict, cls, extra: set[str]) -> None:
    if unknown := set(d) - {f.name for f in fields(cls)} - extra:
        raise ValueError(f"unknown keys in {where}: {sorted(unknown)}")


STAGES = {
    "imitation": (
        ImitationConfig,
        {"share", "data", "teacher", "teacher_games", "teacher_simulations", "num_envs"},
    ),
    "ppo": (PPOConfig, {"share", "num_envs", "anchor"}),
    "exit": (ExItConfig, {"share", "num_envs", "simulations", "evaluator"}),
}


REQUIRED_KEYS = {"name", "tier", "env", "seed", "baseline", "stages"}
# ``parent`` is the ledger's lineage; ``init`` is the weights to start from.
CONFIG_KEYS = REQUIRED_KEYS | {"ports", "eval", "model", "init", "budget_seconds", "parent"}


def ports_of(config: dict) -> str:
    return config.get("ports", "classic")


def env_factory(config: dict):
    """Builds the config's environment, given a number of envs."""
    return functools.partial(ENVS[config["env"]], ports=ports_of(config))


def validate_config(config: dict) -> None:
    """Fail before spending any budget."""
    missing = REQUIRED_KEYS - set(config)
    if missing:
        raise ValueError(f"config lacks {sorted(missing)}")
    if unknown := set(config) - CONFIG_KEYS:
        raise ValueError(f"unknown keys in config: {sorted(unknown)}")
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", config["name"]):
        raise ValueError("name must be lowercase letters, digits and dashes")
    budget_seconds(config["tier"], config.get("budget_seconds"))
    if config["env"] not in ENVS:
        raise ValueError(f"unknown env {config['env']!r}, have {sorted(ENVS)}")
    if ports_of(config) not in topology.PORT_EDGES:
        raise ValueError(f"unknown ports {config['ports']!r}, have {sorted(topology.PORT_EDGES)}")
    for stage, d in config["stages"].items():
        if stage not in STAGES:
            raise ValueError(f"unknown stage {stage!r}, have {sorted(STAGES)}")
        cls, extra = STAGES[stage]
        _check_keys(f"stage {stage!r}", d, cls, extra)
        if not d.get("share", 0) > 0:
            raise ValueError(f"stage {stage!r} needs a positive share")
    # Weights and datasets carry no layout, and those from before the key existed
    # were made on "shifted": they must not meet the default unannounced.
    if (files := input_files(config)) and "ports" not in config:
        raise ValueError(f"a config that reads {files} needs 'ports', the layout to play them on")
    env = ENVS[config["env"]]
    imitation, exit_ = (config["stages"].get(s, {}) for s in ("imitation", "exit"))
    teacher = imitation.get("teacher", TEACHERS[0])
    if teacher not in TEACHERS:
        raise ValueError(f"unknown teacher {teacher!r}, have {list(TEACHERS)}")
    if "evaluator" in exit_ and exit_["evaluator"] not in BACKENDS:
        raise ValueError(f"unknown evaluator {exit_['evaluator']!r}, have {list(BACKENDS)}")
    if exit_.get("evaluator") == "mlx" and not importlib.util.find_spec("mlx"):
        raise ValueError("the 'mlx' evaluator needs MLX: pip install -e '.[mlx]'")
    for d, key in ((imitation, "teacher_simulations"), (exit_, "simulations")):
        if not (isinstance(n := d.get(key, 1), int) and n >= 1):
            raise ValueError(f"{key} must be a whole number of at least 1, not {n!r}")
    if not hasattr(env, "search"):
        if teacher == "search" or "evaluator" in exit_:
            raise ValueError(f"env {config['env']!r} has no native search")
        if "exit" in config["stages"] and not hasattr(env, "clone_game"):
            raise ValueError(f"env {config['env']!r} cannot be searched, so it cannot run 'exit'")
    _check_keys("'eval'", config.get("eval", {}), SPRT, {"num_envs", "max_blocks"})
    total = sum(d["share"] for d in config["stages"].values())
    if total > 1 + 1e-9:
        raise ValueError(f"stage shares sum to {total}")


def input_files(config: dict) -> list[str]:
    """The local files a config reads."""
    stages = config["stages"]
    paths = (
        config["baseline"],
        config.get("init"),
        stages.get("ppo", {}).get("anchor"),
        *stages.get("imitation", {}).get("data", []),
    )
    return [p for p in paths if p and p != "random"]


def git_commit() -> str:
    try:

        def git(*args):
            return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()

        # New source files count; the ledger's own uncommitted records do not.
        status = git(
            "status", "--porcelain", "--", ":/", ":(top,exclude)python/experiments/records"
        )
        dirty = "-dirty" if status else ""
        return git("rev-parse", "HEAD") + dirty
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def hardware(device: str) -> dict:
    gpu = torch.cuda.get_device_name() if device.startswith("cuda") else None
    return {
        "device": device,
        "gpu": gpu,
        "cpus": os.cpu_count(),
        "machine": platform.machine(),
        "torch": torch.__version__,
        "python": platform.python_version(),
    }


def load_for(env: str, path: str, device: str) -> BoardGNN:
    """A checkpoint that can play on ``env``."""
    model = load_ctnn(path).to(device).eval()
    if model.config.obs_schema != ENVS[env].obs_spec.schema:
        raise ValueError(
            f"{path} reads observation schema {model.config.obs_schema}, not {env!r}'s"
        )
    return model


def train(
    config: dict, model: BoardGNN, total_seconds: float | None, anchor: BoardGNN | None = None
) -> dict:
    """Run the configured stages in order, each with its share of the budget.

    Without an ``anchor``, PPO anchors to the model as imitation left it, or as
    ``init`` gave it; never to random weights.
    """
    make_env, seed, stages = env_factory(config), config["seed"], config["stages"]
    metrics = {}
    pretrained = bool(config.get("init"))
    clock = Budget(total_seconds)

    # A stage that overruns eats into the next ones, not into the total.
    def stage_budget(d):
        if total_seconds is None:
            return Budget()
        return Budget(min(total_seconds * d["share"], clock.remaining()))

    if d := stages.get("imitation"):
        budget = stage_budget(d)
        if d.get("data"):
            dataset = D.Dataset.cat([D.load(p) for p in d["data"]])
        else:
            env = make_env(d.get("num_envs", 16))
            games = d.get("teacher_games", 64)
            if d.get("teacher") == "search":
                search = NativeSearch(simulations=d.get("teacher_simulations", 200))
                rng = np.random.default_rng(seed)
                dataset = self_play(env, search, games, TEACHER_TEMPERATURE, rng, budget)
            else:
                dataset = D.generate(env, BuildFirstPolicy(), games, seed, budget)
            if dataset is None:
                raise RuntimeError("the imitation budget ended before any teacher game did")
        m = train_imitation(model, dataset, _pick(ImitationConfig, d), budget, seed)
        metrics["imitation"] = m | {"records": len(dataset), "seconds": budget.elapsed()}
        del dataset  # the later stages never read it
        pretrained = pretrained or m["steps"] > 0

    if d := stages.get("ppo"):
        if anchor is None and pretrained:
            anchor = model
        budget = stage_budget(d)
        env = make_env(d.get("num_envs", 16))
        m = train_ppo(model, env, _pick(PPOConfig, d), anchor, budget, seed)
        metrics["ppo"] = m | {"seconds": budget.elapsed()}

    if d := stages.get("exit"):
        budget = stage_budget(d)
        env = make_env(d.get("num_envs", 16))
        search = search_for(env, model, d.get("simulations", 32), d.get("evaluator"))
        m = train_exit(model, env, _pick(ExItConfig, d), search, budget, seed)
        metrics["exit"] = m | {"seconds": budget.elapsed()}
    return metrics


def starting_model(config: dict, device: str) -> BoardGNN:
    """The model the first stage trains: ``init``'s weights, or new ones."""
    env, asked = config["env"], config.get("model", {})
    if not (path := config.get("init")):
        return BoardGNN(ModelConfig.for_spec(ENVS[env].obs_spec, **asked)).to(device)
    model = load_for(env, path, device)
    if replace(model.config, **asked) != model.config:
        raise ValueError(f"'model' asks for {asked}, but {path} is {asdict(model.config)}")
    return model


def fingerprint(path: str | Path) -> dict:
    """What a record says about a weights file."""
    path = Path(path)
    return {"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def run_experiment(
    config: dict, out_dir: Path = RUNS, device: str | None = None, commit: str | None = None
) -> dict:
    """Train, evaluate, export. Returns the record without writing it.

    ``commit`` is for hosts without the git checkout.
    """
    validate_config(config)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(config["seed"])
    seconds = budget_seconds(config["tier"], config.get("budget_seconds"))
    started = datetime.now(timezone.utc)
    hw = hardware(device)
    commit = commit or git_commit()  # the code that is about to run

    # Load what the config points at before spending the budget.
    baseline = config["baseline"]
    opponent = (
        RandomPolicy()
        if baseline == "random"
        else NetworkPolicy(load_for(config["env"], baseline, device))
    )
    path = config["stages"].get("ppo", {}).get("anchor")
    anchor = load_for(config["env"], path, device) if path else None
    model = starting_model(config, device)
    init = fingerprint(config["init"]) if config.get("init") else None
    clock = Budget(seconds)
    metrics = train(config, model, seconds, anchor)
    train_seconds = clock.elapsed()

    out_dir.mkdir(parents=True, exist_ok=True)
    # Unique per run: a rerun must never overwrite an accepted baseline.
    stamp = started.strftime("%Y%m%dT%H%M%S%f")
    weights = out_dir / f"{config['name']}-s{config['seed']}-{stamp}.ctnn"
    export_ctnn(model, weights)

    e = dict(config.get("eval", {}))
    env = env_factory(config)(e.pop("num_envs", 16))
    max_blocks = e.pop("max_blocks", 256)
    result = evaluate(
        env, NetworkPolicy(model.eval()), opponent, SPRT(**e), max_blocks, config["seed"] + 1
    )

    # A mock-env match exercises the harness; it is never a strength result.
    status = (
        "smoke"
        if config["env"] == "mock"
        else {"H1": "accepted", "H0": "rejected"}.get(result["sprt"]["verdict"], "inconclusive")
    )
    return {
        "status": status,
        "started_utc": started.isoformat(timespec="seconds"),
        "commit": commit,
        "ports": ports_of(config),
        "tier": config["tier"],
        "seed": config["seed"],
        "budget_seconds": seconds,
        "train_seconds": round(train_seconds, 1),
        "total_seconds": round(clock.elapsed(), 1),
        "hardware": hw,
        "hardware_in_tier": gpu_in_tier(config["tier"], hw["gpu"]),
        "params": n_params(model),
        "model": asdict(model.config),
        "init": init,
        "weights": fingerprint(weights),
        "metrics": metrics,
        "eval": {"baseline": baseline} | result,
        "config": config,
    }


def write_record(record: dict, records: Path = RECORDS) -> Path:
    """Append-only: every record gets the next number and is never rewritten."""
    records.mkdir(parents=True, exist_ok=True)
    taken = [int(m[1]) for p in records.iterdir() if (m := re.match(r"(\d+)-", p.name))]
    number = max(taken, default=-1) + 1
    path = records / f"{number:04d}-{record['config']['name']}"
    path.mkdir()
    (path / "record.json").write_text(json.dumps({"id": number} | record, indent=2) + "\n")
    return path


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("config", type=Path)
    p.add_argument("--records", type=Path, default=RECORDS)
    p.add_argument("--out", type=Path, default=RUNS, help="where weights go")
    p.add_argument("--device")
    args = p.parse_args(argv)
    record = run_experiment(json.loads(args.config.read_text()), args.out, args.device)
    print(write_record(record, args.records))


if __name__ == "__main__":
    main()

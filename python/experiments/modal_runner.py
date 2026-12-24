"""Run an experiment config on a Modal GPU, with the tier's budget and a hard timeout.

From ``python/``::

    pip install -e '.[modal]' && modal setup
    modal run -m experiments.modal_runner --config experiments/configs/t1_smoke.json

The image compiles ``catan-py`` from this checkout, so ``env: catan`` runs the
engine as it is here. The record and the weights come back to this machine, so
the ledger stays in git.
Tier T3 is open: choose the hardware with ``CATAN_T3_GPU`` and the hard limit
with ``CATAN_T3_HOURS`` (Modal caps a call at 24 h).
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import modal

from .run import (
    RUNS,
    git_commit,
    input_files,
    run_experiment,
    validate_config,
    write_record,
)
from .tiers import TIERS

# Setup, data loading and the final match happen outside the training budget.
GRACE = 20 * 60
T3_GPU = os.environ.get("CATAN_T3_GPU", "H100")
T3_HOURS = min(float(os.environ.get("CATAN_T3_HOURS", "12")), 24)
# The engine and the game generation run on CPU; Modal reserves 0.125 cores
# unless asked.
CPUS = 8
# The checkout on this machine. In the container this file sits elsewhere and
# the image is already built, so nothing is read from there.
REPO = Path(__file__).resolve().parents[2]

app = modal.App("catan-train")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("build-essential", "curl")
    # No default toolchain: rustup takes the one rust-toolchain.toml pins.
    .run_commands(
        # Two commands, not a pipe: a failed download must fail the build.
        "curl -sSf https://sh.rustup.rs -o /tmp/rustup.sh",
        "sh /tmp/rustup.sh -y --profile minimal --default-toolchain none",
    )
    .uv_pip_install("torch==2.16.0", "numpy==2.5.5")
    # Its own layer, so a change to the engine does not download Rust again.
    .add_local_file(REPO / "rust-toolchain.toml", "/src/rust-toolchain.toml", copy=True)
    .run_commands('cd /src && "$HOME/.cargo/bin/rustup" toolchain install')
    .add_local_file(REPO / "Cargo.toml", "/src/Cargo.toml", copy=True)
    .add_local_file(REPO / "Cargo.lock", "/src/Cargo.lock", copy=True)
    # Bytecode from local test runs would rebuild the engine for nothing.
    .add_local_dir(REPO / "crates", "/src/crates", copy=True, ignore=["**/__pycache__"])
    .run_commands('PATH="$HOME/.cargo/bin:$PATH" pip install /src/crates/catan-py')
    .env(
        {
            "CATAN_T3_GPU": T3_GPU,
            "CATAN_T3_HOURS": str(T3_HOURS),
            # The engine's threads match the cores paid for, not the host's.
            "RAYON_NUM_THREADS": str(CPUS),
        }
    )
    .add_local_python_source("catan_train", "experiments")
)


def _remote(config: dict, commit: str) -> tuple[dict, bytes]:
    out = Path(tempfile.mkdtemp())
    record = run_experiment(config, out, device="cuda", commit=commit)
    record["hardware"]["cpus_reserved"] = CPUS  # "cpus" counts the host's
    return record, (out / record["weights"]["file"]).read_bytes()


@app.function(
    image=image,
    gpu=list(TIERS["T1"].gpus),
    cpu=CPUS,
    timeout=int(TIERS["T1"].max_seconds + GRACE),
)
def run_t1(config: dict, commit: str):
    return _remote(config, commit)


# "H100!" keeps Modal from upgrading to an H200, which is outside the tier.
T2_GPU = [g + "!" if g == "H100" else g for g in TIERS["T2"].gpus]


@app.function(image=image, gpu=T2_GPU, cpu=CPUS, timeout=int(TIERS["T2"].max_seconds + GRACE))
def run_t2(config: dict, commit: str):
    return _remote(config, commit)


@app.function(image=image, gpu=T3_GPU, cpu=CPUS, timeout=int(T3_HOURS * 3600))
def run_t3(config: dict, commit: str):
    return _remote(config, commit)


@app.local_entrypoint()
def main(config: str):
    cfg = json.loads(Path(config).read_text())
    validate_config(cfg)
    inputs = input_files(cfg)
    if inputs:
        raise SystemExit(f"local input files are not uploaded yet: {inputs}")
    remote = {"T1": run_t1, "T2": run_t2, "T3": run_t3}[cfg["tier"]]
    record, weights = remote.remote(cfg, git_commit())
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / record["weights"]["file"]).write_bytes(weights)
    print(write_record(record))

import json

import numpy as np
import pytest

from catan_train.env import MockCatanEnv
from catan_train.policy import BuildFirstPolicy, RandomPolicy
from experiments import run
from experiments.evaluate import evaluate
from experiments.sprt import SPRT, elo_to_winrate, winrate_to_elo
from experiments.tiers import budget_seconds, gpu_in_tier


def test_elo_of_four_player_win_rates():
    assert winrate_to_elo(0.25) == pytest.approx(0)
    assert elo_to_winrate(0) == pytest.approx(0.25)
    assert winrate_to_elo(elo_to_winrate(120)) == pytest.approx(120)


def test_sprt_decides_both_ways_and_waits_for_data():
    rng = np.random.default_rng(0)
    test = SPRT(elo1=50)
    strong = (rng.binomial(4, 0.45, 400) / 4).tolist()
    weak = (rng.binomial(4, 0.15, 400) / 4).tolist()
    assert test.verdict(strong) == "H1"
    assert test.verdict(weak) == "H0"
    assert test.verdict(strong[:8]) == "continue"


def test_tier_budgets_are_locked():
    assert budget_seconds("T1", None) == 900
    assert budget_seconds("T2", None) == 7200
    assert budget_seconds("T3", None) is None
    assert budget_seconds("T3", 10**6) == 10**6
    for tier, seconds in (("T1", 901), ("T2", 7201), ("T1", 0)):
        with pytest.raises(ValueError):
            budget_seconds(tier, seconds)
    assert gpu_in_tier("T1", "Tesla T4") and gpu_in_tier("T2", "NVIDIA A100-SXM4-40GB")
    assert not gpu_in_tier("T1", "NVIDIA L40S") and not gpu_in_tier("T2", None)


def test_max_blocks_is_a_hard_cap():
    env = MockCatanEnv(4, max_turns=20)
    result = evaluate(env, RandomPolicy(), RandomPolicy(), max_blocks=6, seed=0)
    assert result["blocks"] == 6 and result["games"] == 24


def test_evaluation_is_seeded_and_paired():
    def play():
        return evaluate(
            MockCatanEnv(4, max_turns=40), BuildFirstPolicy(), RandomPolicy(), max_blocks=4, seed=3
        )

    result = play()
    assert result == play()
    assert result["games"] == 16 and 0 <= result["win_rate"] <= 1


@pytest.mark.parametrize(
    "path", sorted((run.ROOT / "configs").glob("*.json")), ids=lambda p: p.stem
)
def test_shipped_configs_are_valid(path):
    run.validate_config(json.loads(path.read_text()))


def test_a_misspelled_key_fails_before_training():
    config = json.loads((run.ROOT / "configs/t1_smoke.json").read_text())
    config["stages"]["ppo"]["kl_coeff"] = 1.0
    with pytest.raises(ValueError, match="kl_coeff"):
        run.validate_config(config)


@pytest.mark.parametrize("stage", [{"ppo": {}}, {"pp0": {"share": 0.5}}])
def test_a_bad_stage_fails_before_training(stage):
    config = json.loads((run.ROOT / "configs/t1_smoke.json").read_text()) | {"stages": stage}
    with pytest.raises(ValueError, match="stage"):
        run.validate_config(config)


@pytest.mark.parametrize(
    "stages, match",
    [
        ({"imitation": {"share": 0.5, "teacher": "search"}}, "no native search"),
        ({"exit": {"share": 0.5, "evaluator": "cpu"}}, "no native search"),
        ({"exit": {"share": 0.5, "evaluator": "gpu"}}, "unknown evaluator"),
        ({"imitation": {"share": 0.5, "teacher": "mcts"}}, "unknown teacher"),
        ({"imitation": {"share": 0.5, "teacher_simulations": 0}}, "teacher_simulations"),
        ({"exit": {"share": 0.5, "simulations": 1.5}}, "simulations"),
    ],
)
def test_search_settings_are_checked_before_training(stages, match):
    config = json.loads((run.ROOT / "configs/t1_smoke.json").read_text()) | {"stages": stages}
    with pytest.raises(ValueError, match=match):
        run.validate_config(config)


def test_the_committed_configs_are_valid():
    for path in (run.ROOT / "configs").glob("*.json"):
        run.validate_config(json.loads(path.read_text()))


@pytest.mark.parametrize(
    "change", [{"eval": {"max_block": 4}}, {"baseline": "no-such.ctnn"}], ids=["eval", "baseline"]
)
def test_what_would_fail_after_training_fails_before(tmp_path, monkeypatch, change):
    monkeypatch.setattr(run, "train", lambda *a: pytest.fail("trained anyway"))
    config = json.loads((run.ROOT / "configs/t1_smoke.json").read_text()) | change
    with pytest.raises((ValueError, FileNotFoundError)):
        run.run_experiment(config, tmp_path, device="cpu")


def test_experiment_writes_an_append_only_record(tmp_path):
    config = {
        "name": "unit",
        "tier": "T1",
        "env": "mock",
        "seed": 2,
        "baseline": "random",
        "model": {"width": 8, "layers": 1},
        "stages": {
            "imitation": {"share": 0.3, "num_envs": 2, "teacher_games": 2, "epochs": 1},
            "ppo": {"share": 0.3, "num_envs": 2, "iterations": 1, "epochs": 1},
        },
        "eval": {"num_envs": 2, "max_blocks": 2},
    }
    record = run.run_experiment(config, tmp_path / "runs", device="cpu")
    assert record["status"] == "smoke"
    assert record["budget_seconds"] == 900 and record["hardware_in_tier"] is False
    assert record["metrics"]["ppo"]["iterations"] == 1
    first = run.write_record(record, tmp_path / "records")
    second = run.write_record(record, tmp_path / "records")
    assert (first.name, second.name) == ("0000-unit", "0001-unit")
    assert json.loads((second / "record.json").read_text())["id"] == 1

    # The exported weights work as the next experiment's baseline.
    config["baseline"] = str(tmp_path / "runs" / record["weights"]["file"])
    config["stages"] = {}
    again = run.run_experiment(config, tmp_path / "runs", device="cpu")
    assert again["eval"]["games"] == 8
    assert again["weights"]["file"] != record["weights"]["file"]  # baseline left intact

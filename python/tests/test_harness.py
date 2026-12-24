import json

import numpy as np
import pytest
import torch
from torch.nn.utils import parameters_to_vector

from catan_train import features as F
from catan_train import topology as topo
from catan_train.ctnn import export_ctnn, load_ctnn
from catan_train.env import MockCatanEnv
from catan_train.model import BoardGNN, ModelConfig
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
    "change",
    [{"eval": {"max_block": 4}}, {"baseline": "no-such.ctnn", "ports": "classic"}],
    ids=["eval", "baseline"],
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
    config["ports"] = record["ports"]
    config["stages"] = {}
    again = run.run_experiment(config, tmp_path / "runs", device="cpu")
    assert again["eval"]["games"] == 8
    assert again["weights"]["file"] != record["weights"]["file"]  # baseline left intact


# The classic board's nine harbors, as corner pairs; the engine pins the same.
CLASSIC_HARBORS = [
    (0, 3),
    (1, 5),
    (10, 15),
    (11, 16),
    (26, 32),
    (33, 38),
    (42, 46),
    (47, 51),
    (49, 52),
]


def test_the_mock_deals_the_chosen_ports():
    assert sorted(topo.EDGE_ENDS[e] for e in topo.PORT_EDGES["classic"]) == CLASSIC_HARBORS
    for ports, env in (("classic", MockCatanEnv()), ("shifted", MockCatanEnv(ports="shifted"))):
        edges = topo.PORT_EDGES[ports]
        obs, _ = env.observe()
        assert np.flatnonzero(obs.edge[0, :, F.EDGE["port"]]).tolist() == sorted(edges)
        assert set(env.games[0].port) == {v for e in edges for v in topo.EDGE_ENDS[e]}


@pytest.mark.parametrize("change", [{"ports": "modern"}, {"port": "shifted"}])
def test_unknown_ports_fail_before_training(change):
    config = json.loads((run.ROOT / "configs/t1_smoke.json").read_text()) | change
    with pytest.raises(ValueError, match="port"):
        run.validate_config(config)


@pytest.mark.parametrize(
    "change",
    [
        {"baseline": "weights.ctnn"},
        {"init": "weights.ctnn"},
        {"stages": {"ppo": {"share": 1.0, "anchor": "weights.ctnn"}}},
        {"stages": {"imitation": {"share": 1.0, "data": ["games.npz"]}}},
    ],
    ids=["baseline", "init", "anchor", "data"],
)
def test_a_config_that_reads_files_states_its_ports(change):
    config = json.loads((run.ROOT / "configs/t1_smoke.json").read_text()) | change
    with pytest.raises(ValueError, match="needs 'ports'"):
        run.validate_config(config)
    run.validate_config(config | {"ports": "shifted"})


def test_the_config_picks_the_ports_of_every_env(tmp_path, monkeypatch):
    dealt = []

    class Spy(MockCatanEnv):
        def __init__(self, num_envs, ports="classic"):
            dealt.append(ports)
            super().__init__(num_envs, ports=ports, max_turns=20)

    monkeypatch.setitem(run.ENVS, "mock", Spy)
    config = json.loads((run.ROOT / "configs/t1_smoke.json").read_text()) | {
        "ports": "shifted",
        "stages": {"ppo": {"share": 1.0, "num_envs": 2, "iterations": 1}},
        "eval": {"num_envs": 2, "max_blocks": 1},
    }
    record = run.run_experiment(config, tmp_path, device="cpu")
    assert dealt == ["shifted", "shifted"]
    assert record["ports"] == "shifted"


def _saved_model(path, spec=F.MOCK_OBS):
    export_ctnn(BoardGNN(ModelConfig.for_spec(spec, width=8, layers=1)), path)
    return str(path)


def _from_weights(init, **change):
    config = json.loads((run.ROOT / "configs/t1_smoke.json").read_text())
    start = {"ports": "classic", "init": init, "stages": {}}
    return config | start | {"eval": {"num_envs": 2, "max_blocks": 1}} | change


def test_a_run_without_stages_exports_the_weights_it_started_from(tmp_path):
    init = _saved_model(tmp_path / "init.ctnn")
    record = run.run_experiment(_from_weights(init), tmp_path / "runs", device="cpu")
    exported = tmp_path / "runs" / record["weights"]["file"]
    assert exported.read_bytes() == (tmp_path / "init.ctnn").read_bytes()
    assert record["init"] == {"file": "init.ctnn", "sha256": record["weights"]["sha256"]}
    assert record["model"]["width"] == 8  # the weights' shape, not the default


@pytest.mark.parametrize("given", [False, True], ids=["anchor-from-init", "anchor-given"])
def test_ppo_starts_from_the_init_weights(tmp_path, monkeypatch, given):
    init = _saved_model(tmp_path / "init.ctnn")
    other = _saved_model(tmp_path / "other.ctnn")
    seen = {}

    def spy(model, env, cfg, anchor, budget, seed):
        seen["model"] = parameters_to_vector(model.parameters())
        seen["anchor"] = parameters_to_vector(anchor.parameters())
        return {}

    monkeypatch.setattr(run, "train_ppo", spy)
    ppo = {"share": 1.0, "num_envs": 2} | ({"anchor": other} if given else {})
    run.run_experiment(_from_weights(init, stages={"ppo": ppo}), tmp_path / "runs", device="cpu")
    for name, path in (("model", init), ("anchor", other if given else init)):
        assert torch.equal(seen[name], parameters_to_vector(load_ctnn(path).parameters()))


@pytest.mark.parametrize(
    "spec, change, error, match",
    [
        (None, {}, FileNotFoundError, "init.ctnn"),
        (F.CATAN_OBS, {}, ValueError, "observation schema"),
        (F.MOCK_OBS, {"model": {"width": 16}}, ValueError, "'model'"),
    ],
    ids=["missing", "schema", "model"],
)
def test_unusable_init_weights_fail_before_training(
    tmp_path, monkeypatch, spec, change, error, match
):
    monkeypatch.setattr(run, "train", lambda *a: pytest.fail("trained anyway"))
    init = tmp_path / "init.ctnn"
    if spec:
        _saved_model(init, spec)
    with pytest.raises(error, match=match):
        run.run_experiment(_from_weights(str(init), **change), tmp_path, device="cpu")

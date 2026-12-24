"""Against the real engine. Skipped unless the ``catan-py`` extension is installed."""

import numpy as np
import pytest
import torch

catan_py = pytest.importorskip("catan_py")

from catan_train import actions as A
from catan_train import data as D
from catan_train import features as F
from catan_train import ppo
from catan_train import topology as topo
from catan_train.catan_env import CatanEnv
from catan_train.ctnn import export_ctnn
from catan_train.exiter import ExItConfig, NativeSearch, torch_evaluator, train_exit
from catan_train.imitation import ImitationConfig, imitation_step
from catan_train.model import BoardGNN, ModelConfig
from catan_train.policy import BuildFirstPolicy, RandomPolicy


@pytest.fixture(scope="module")
def played():
    return D.generate(CatanEnv(4), BuildFirstPolicy(), games=4, seed=0)


def test_whole_games_are_recorded(played):
    played.validate()
    assert set(played.winner) <= {-1, 0, 1, 2, 3}
    assert (played.winner >= 0).any() and played.vps.max() >= 10


def test_each_game_reports_its_result_once():
    env = CatanEnv(3)
    rng = np.random.default_rng(0)
    results = [[] for _ in range(3)]
    while not all(results):
        obs, _ = env.observe()
        for i, result in enumerate(env.step(RandomPolicy().act(obs, rng))):
            if result is not None:
                results[i].append(result)
    for _ in range(3):
        obs, _ = env.observe()
        assert (obs.mask.sum(-1) == 1).all() and obs.mask[:, A.index("skip")].all()
        assert env.step(np.full(3, A.index("skip"))) == [None] * 3
    assert [len(r) for r in results] == [1, 1, 1]


def test_a_seed_replays_the_same_game():
    def trace():
        env = CatanEnv(2)
        env.reset([11, 12])
        seen = []
        for _ in range(60):
            obs, seats = env.observe()
            seen.append((obs.hex, obs.vertex, obs.global_, seats))
            env.step(obs.mask.argmax(-1))
        return seen

    for a, b in zip(trace(), trace(), strict=True):
        for x, y in zip(a, b, strict=True):
            np.testing.assert_array_equal(x, y)


def test_imitation_and_ppo_steps_on_the_engine(played):
    model = BoardGNN(ModelConfig(width=16, layers=2))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    imitation_step(model, opt, played[np.arange(32)], ImitationConfig())
    rng = np.random.default_rng(0)
    cfg = ppo.PPOConfig(epochs=1, minibatch=512)
    rollout = ppo.collect(CatanEnv(2), model, ppo.League(2), cfg, rng)
    metrics = ppo.ppo_update(model, opt, rollout, cfg, None, rng)
    assert all(np.isfinite(v) for v in metrics.values())


def test_rust_runs_the_exported_weights_like_pytorch(tmp_path, played):
    model = BoardGNN().eval()
    export_ctnn(model, tmp_path / "m.ctnn")
    obs = played[np.arange(0, len(played), max(len(played) // 16, 1))].obs
    flat = np.concatenate(
        [a.reshape(len(obs), -1) for a in (obs.hex, obs.vertex, obs.edge, obs.global_)], axis=1
    )
    assert flat.shape[1] == catan_py.FLAT_DIM
    policy, value, aux = catan_py.Network(tmp_path / "m.ctnn").forward(flat)
    with torch.no_grad():
        want = model.forward_obs(obs)
    np.testing.assert_allclose(policy[obs.mask], want.logits.numpy()[obs.mask], atol=1e-5)
    np.testing.assert_allclose(value, want.value_logits.numpy(), atol=1e-5)
    np.testing.assert_allclose(aux, want.aux.numpy(), atol=1e-5)


@pytest.mark.parametrize("ports", ["classic", "shifted"])
def test_the_engine_puts_ports_where_the_mock_does(ports):
    obs, _ = CatanEnv(1, ports=ports).observe()
    corners = {v for e in topo.PORT_EDGES[ports] for v in topo.EDGE_ENDS[e]}
    # Vertex features 9..15 are the port kind.
    assert set(np.flatnonzero(obs.vertex[0, :, 9:15].any(-1))) == corners


def small_net():
    return BoardGNN(ModelConfig.for_spec(F.CATAN_OBS, width=8, layers=1))


@pytest.mark.parametrize("backend", ["heuristic", "torch", "cpu", "mlx"])
def test_native_search_spreads_its_simulations_over_legal_actions(backend):
    if backend == "mlx":
        pytest.importorskip("mlx.core")
    env = CatanEnv(3)
    model = None if backend == "heuristic" else small_net()
    search = NativeSearch(model, 8, None if model is None else backend)
    obs, _ = env.observe()
    visits = search.visits(env, [0, 2], np.random.default_rng(0))
    assert visits.shape == (2, A.ACTION_SPACE)
    assert (visits.sum(-1) == 8).all()
    assert not visits[~obs.mask[[0, 2]]].any()


def test_torch_evaluator_answers_like_the_rust_one(tmp_path):
    model = small_net()
    export_ctnn(model, tmp_path / "m.ctnn")
    env = CatanEnv(3)
    flat = np.array(env._obs["flat"])
    ours = torch_evaluator(model)(flat)
    theirs = catan_py.Network(tmp_path / "m.ctnn").forward(flat)
    for a, b in zip(ours, theirs[:2], strict=True):
        np.testing.assert_allclose(a, b, atol=1e-5)


def test_search_takes_no_temperature(tmp_path):
    export_ctnn(small_net(), tmp_path / "m.ctnn")
    env = CatanEnv(1)
    with pytest.raises(ValueError, match="temperature"):
        env.search([0], simulations=2, evaluator=(str(tmp_path / "m.ctnn"), 0.5))


def test_expert_iteration_runs_on_the_engine():
    model = small_net()
    before = [p.detach().clone() for p in model.parameters()]
    cfg = ExItConfig(iterations=1, games_per_iter=2, train_steps=2, batch_size=16)
    metrics = train_exit(model, CatanEnv(2), cfg, NativeSearch(model, 4))
    assert metrics["iterations"] == 1 and np.isfinite(metrics["loss"])
    assert any(not torch.equal(a, b) for a, b in zip(before, model.parameters(), strict=True))

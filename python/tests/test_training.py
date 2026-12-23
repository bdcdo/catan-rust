import json

import numpy as np
import pytest
import torch

from catan_train import actions as A
from catan_train import data as D
from catan_train import ppo
from catan_train.budget import Budget
from catan_train.env import GameResult, MockCatanEnv
from catan_train.exiter import ExItConfig, RootSearch, exit_step, self_play, train_exit
from catan_train.imitation import ImitationConfig, imitation_step
from catan_train.policy import RandomPolicy


def _weights(model):
    return torch.cat([p.detach().flatten().clone() for p in model.parameters()])


def test_mock_games_end_and_cover_the_board_heads(records):
    records.validate()
    kinds = {name for name, sl in A.SLICE.items() if records.obs.mask[:, sl].any()}
    assert {"settlement", "city", "road", "robber", "trade", "end_turn"} <= kinds
    assert set(records.winner) <= {-1, 0, 1, 2, 3}


def test_game_loops_stop_when_the_budget_is_spent(small_model):
    env = MockCatanEnv(2)
    spent = Budget(0)
    rng = np.random.default_rng(0)
    assert D.generate(env, RandomPolicy(), games=2, seed=0, budget=spent) is None
    assert self_play(env, RootSearch(small_model, 1), 2, 1.0, rng, spent) is None
    cfg = ppo.PPOConfig()
    assert ppo.collect(env, small_model, ppo.League(2), cfg, rng, spent) is None
    rollout = ppo.collect(env, small_model, ppo.League(2), cfg, rng)
    before = _weights(small_model)
    opt = torch.optim.Adam(small_model.parameters())
    assert ppo.ppo_update(small_model, opt, rollout, cfg, None, rng, spent) == {}
    assert torch.equal(before, _weights(small_model))


def test_mixed_visit_data_concatenates_in_either_order(records):
    plain = records[np.arange(3)]
    searched = records[np.arange(3)]
    searched.visits = searched.obs.mask.astype(np.float32)
    for parts in ([plain, searched], [searched, plain]):
        assert D.Dataset.cat(parts).visits is None
    assert D.Dataset.cat([searched, searched]).visits.shape == (6, A.ACTION_SPACE)


def test_the_last_observation_is_indexable(records):
    np.testing.assert_array_equal(records.obs[-1].vertex, records.obs.vertex[-1:])


def test_outcome_targets_are_egocentric():
    winner, placement, vps = D.outcome_targets(GameResult(2, (3, 4, 5, 3)), seat=1)
    assert winner == 1
    assert placement.tolist() == [1, 0, 2, 2]  # seats 1, 2, 3, 0
    assert vps.tolist() == [4, 5, 3, 3]


@pytest.mark.parametrize("suffix", ["npz", "jsonl"])
def test_dataset_round_trip(tmp_path, records, suffix):
    subset = records[np.arange(5)]
    path = tmp_path / f"d.{suffix}"
    if suffix == "npz":
        subset.save_npz(path)
    else:
        arrays = subset.obs.arrays()
        rows = [
            {"obs_schema": subset.obs.schema}
            | {k: v[i].tolist() for k, v in arrays.items()}
            | {k: getattr(subset, k)[i].tolist() for k in ("action", "winner", "placement", "vps")}
            for i in range(5)
        ]
        path.write_text("\n".join(json.dumps(r) for r in rows))
    loaded = D.load(path)
    np.testing.assert_array_equal(loaded.obs.vertex, subset.obs.vertex)
    np.testing.assert_array_equal(loaded.action, subset.action)
    assert loaded.obs.spec() == subset.obs.spec()


def test_an_illegal_recorded_action_is_rejected(records):
    bad = records[np.arange(3)]
    bad.action[0] = int(np.flatnonzero(~bad.obs.mask[0])[0])
    with pytest.raises(ValueError):
        bad.validate()


def test_imitation_step_fits_a_fixed_batch(records, small_model):
    batch = records[np.arange(32)]
    opt = torch.optim.Adam(small_model.parameters(), lr=1e-2)
    first = imitation_step(small_model, opt, batch, ImitationConfig())
    for _ in range(30):
        last = imitation_step(small_model, opt, batch, ImitationConfig())
    assert last["loss"] < first["loss"]
    assert last["policy_loss"] < first["policy_loss"]


def test_gae_of_one_seat():
    np.testing.assert_allclose(ppo.gae([0.25, 0.5], 1.0, lam=1.0), [0.75, 0.5])
    np.testing.assert_allclose(ppo.gae([0.25, 0.5], 1.0, lam=0.0), [0.25, 0.5])


def test_one_ppo_step_with_anchor_and_league(small_model):
    rng = np.random.default_rng(0)
    cfg = ppo.PPOConfig(epochs=1, minibatch=64, self_play_prob=0.5, kl_coef=1.0)
    env = MockCatanEnv(4, max_turns=40)
    league = ppo.League(cfg.pool_size)
    rollout = ppo.collect(env, small_model, league, cfg, rng)
    rollout.data.validate()
    assert len(rollout) == len(rollout.log_prob) == len(rollout.advantage) > 0
    assert np.isfinite(rollout.advantage).all() and (rollout.log_prob <= 0).all()

    anchor = ppo.copy.deepcopy(small_model).requires_grad_(False)
    before = _weights(small_model)
    opt = torch.optim.Adam(small_model.parameters(), lr=1e-3)
    metrics = ppo.ppo_update(small_model, opt, rollout, cfg, anchor, rng)
    assert all(np.isfinite(v) for v in metrics.values())
    assert metrics["entropy"] > 0 and metrics["anchor_kl"] >= -1e-6
    assert not torch.equal(before, _weights(small_model))


def test_masked_kl_is_zero_against_itself(records, small_model):
    log_p = small_model.forward_obs(records.obs).log_probs()
    mask = torch.from_numpy(records.obs.mask)
    torch.testing.assert_close(ppo.masked_kl(log_p, log_p, mask), torch.zeros(len(records)))


def test_league_keeps_a_bounded_pool(small_model):
    league = ppo.League(3)
    for _ in range(5):
        league.add(small_model)
    assert len(league.pool) == 3


def test_search_visits_and_one_exit_step(small_model):
    env = MockCatanEnv(2, max_turns=20)
    rng = np.random.default_rng(0)
    search = RootSearch(small_model, simulations=6)
    obs, _ = env.observe()
    visits = search.visits(env, [0, 1], rng)
    assert (visits.sum(-1) == 6).all() and (visits[~obs.mask] == 0).all()
    np.testing.assert_array_equal(env.observe()[0].vertex, obs.vertex)  # search left no trace

    data = self_play(env, search, games=2, temperature=1.0, rng=rng)
    data.validate()
    image = data.augment(np.full(len(data), 7))
    image.validate()
    before = _weights(small_model)
    opt = torch.optim.Adam(small_model.parameters(), lr=1e-3)
    metrics = exit_step(small_model, opt, data[np.arange(min(32, len(data)))], ExItConfig())
    assert all(np.isfinite(v) for v in metrics.values())
    assert not torch.equal(before, _weights(small_model))


def test_train_exit_runs_the_loop(small_model):
    cfg = ExItConfig(iterations=1, games_per_iter=2, train_steps=2, batch_size=16)
    env = MockCatanEnv(2, max_turns=12)
    metrics = train_exit(small_model, env, cfg, RootSearch(small_model, simulations=2))
    assert metrics["iterations"] == 1 and np.isfinite(metrics["loss"])

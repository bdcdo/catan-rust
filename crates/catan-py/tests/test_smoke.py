"""Smoke tests of the built extension: `maturin develop --release`, then `pytest`."""

import numpy as np
import pytest

import catan_py


def legal_actions(mask, rng):
    """One uniformly random legal action per row."""
    return (rng.random(mask.shape) * mask).argmax(axis=1).astype(np.int64)


def test_shapes_and_shared_memory():
    env = catan_py.VecEnv(8, seed=1)
    obs, info = env.reset()
    assert obs["flat"].shape == (8, catan_py.FLAT_DIM)
    assert obs["hex"].shape == (8, 19, catan_py.F_HEX)
    assert obs["vertex"].shape == (8, 54, catan_py.F_VERTEX)
    assert obs["edge"].shape == (8, 72, catan_py.F_EDGE)
    assert obs["global"].shape == (8, catan_py.F_GLOBAL)
    assert obs["action_mask"].shape == (8, catan_py.ACTION_SPACE)
    assert obs["action_mask"].dtype == bool
    for name in ("hex", "vertex", "edge", "global"):
        assert np.shares_memory(obs[name], obs["flat"]), name
    flat = np.concatenate([obs[n].reshape(8, -1) for n in ("hex", "vertex", "edge", "global")], 1)
    assert np.array_equal(flat, obs["flat"])
    assert obs["flat"].any()
    assert info["seat"].shape == (8,)
    assert info["vps"].shape == info["vp_delta"].shape == (8, 4)


def test_step_fills_the_same_arrays_and_episodes_finish():
    env = catan_py.VecEnv(32, seed=2, opponents=["random", "heuristic", "random"])
    obs, _ = env.reset()
    flat, mask = obs["flat"], obs["action_mask"]
    rng = np.random.default_rng(0)
    finished = wins = 0
    points = np.zeros((32, 4), int)
    for _ in range(3000):
        obs, reward, done, info = env.step(legal_actions(mask, rng))
        assert obs["flat"] is flat and obs["action_mask"] is mask
        assert mask.any(axis=1).all()
        points += info["vp_delta"]
        assert np.array_equal(points, info["vps"])
        points[done] = 0
        assert (info["player"] == 0).all()
        finished += int(done.sum())
        wins += int(reward.sum())
        assert (info["winner"][done] >= 0).all()
        assert (info["rewards"][done].sum(axis=1) == 1).all()
        assert (info["rewards"][~done] == 0).all()
        if finished >= 50:
            break
    assert finished >= 50
    assert 0 <= wins < finished


def test_errors():
    env = catan_py.VecEnv(2)
    with pytest.raises(RuntimeError):
        env.step(np.zeros(2, np.int64))
    obs, _ = env.reset()
    before = obs["flat"].copy()
    illegal = (~obs["action_mask"]).argmax(axis=1).astype(np.int64)
    with pytest.raises(ValueError, match="not legal"):
        env.step(illegal)
    assert np.array_equal(before, obs["flat"])
    with pytest.raises(ValueError):
        catan_py.VecEnv(2, opponents=["random"])
    with pytest.raises(ValueError):
        catan_py.VecEnv(2, seats=["random"] * 4)
    with pytest.raises(ValueError):
        catan_py.VecEnv(2, opponents=["minimax", "random", "random"])
    with pytest.raises(ValueError):
        catan_py.simulate_batch(["agent"] + ["random"] * 3, 1)


def test_self_play_without_auto_reset():
    env = catan_py.VecEnv(2, seats=["agent"] * 4, shuffle_seats=False, auto_reset=False)
    obs, info = env.reset(seeds=[5, 6])
    assert (info["seat"] == 0).all()
    rng = np.random.default_rng(1)
    reports = np.zeros(2, int)
    for _ in range(20000):
        _, _, done, info = env.step(legal_actions(obs["action_mask"], rng))
        reports += done
        if reports.all():
            break
    env.step(legal_actions(obs["action_mask"], rng))
    assert (reports == 1).all()
    assert (info["seat"] == -1).all()
    assert (obs["action_mask"].sum(axis=1) == 1).all()


def test_checkpoint_opponents_and_forward(tmp_path):
    net = catan_py.Network.random("gnn", width=16, layers=2, seed=3)
    path = tmp_path / "net.ctnn"
    net.save(path)
    env = catan_py.VecEnv(4, opponents=[path, (str(path), 0.0), "heuristic"])
    obs, _ = env.reset()
    rng = np.random.default_rng(2)
    for _ in range(50):
        env.step(legal_actions(obs["action_mask"], rng))
    policy, value, aux = catan_py.Network(path).forward(obs["flat"])
    assert policy.shape == (4, catan_py.ACTION_SPACE)
    assert value.shape == (4, 4)
    assert aux.shape == (4, 16)
    assert np.isfinite(policy).all()
    env.set_opponents(["random"] * 3)

    # Memory layout must not change what gets computed.
    fortran, _, _ = catan_py.Network(path).forward(np.asfortranarray(obs["flat"]))
    c_order, _, _ = catan_py.Network(path).forward(obs["flat"].copy())
    assert np.array_equal(fortran, c_order)

    path.write_bytes(path.read_bytes()[:-4])
    with pytest.raises(ValueError, match="payload"):
        catan_py.Network(path)


def test_every_board_mode_deals_its_own_boards():
    seen = []
    for board in ("standard", "shuffled", "random_spiral", "random_tokens"):
        env = catan_py.VecEnv(4, board=board, shuffle_seats=False)
        obs, _ = env.reset(seeds=[1, 2, 3, 4])
        seen.append(obs["hex"].copy())
    for i, a in enumerate(seen):
        for b in seen[i + 1 :]:
            assert not np.array_equal(a, b)
    with pytest.raises(ValueError):
        catan_py.VecEnv(1, board="flat_earth")


def test_simulate_batch():
    players = ["heuristic", "random", "random", "random"]
    one = catan_py.simulate_batch(players, 200, seed=4, n_threads=1)
    many = catan_py.simulate_batch(players, 200, seed=4, n_threads=4)
    assert one == many
    assert one["games"] == 200 and one["stalemates"] == 0
    assert sum(one["player_wins"]) == 200
    assert one["player_wins"][0] > 150


# The classic board's nine harbors, as corner pairs.
CLASSIC_HARBORS = [0, 1, 3, 5, 10, 11, 15, 16, 26, 32, 33, 38, 42, 46, 47, 49, 51, 52]


def harbor_corners(**kwargs):
    env = catan_py.VecEnv(2, shuffle_seats=False, **kwargs)
    obs, _ = env.reset(seeds=[1, 2])
    # Vertex features 9..15 are the port kind.
    return [np.flatnonzero(v[:, 9:15].any(axis=1)).tolist() for v in obs["vertex"]]


@pytest.mark.parametrize("board", ["standard", "shuffled", "random_spiral", "random_tokens"])
def test_ports_are_classic_unless_asked_otherwise(board):
    assert harbor_corners(board=board) == [CLASSIC_HARBORS] * 2
    assert harbor_corners(board=board, ports="classic") == [CLASSIC_HARBORS] * 2
    shifted = harbor_corners(board=board, ports="shifted")
    assert shifted[0] == shifted[1] != CLASSIC_HARBORS
    assert len(shifted[0]) == 18


def test_ports_reach_simulate_batch():
    players = ["heuristic"] * 4
    classic = catan_py.simulate_batch(players, 50, seed=4, board="standard")
    shifted = catan_py.simulate_batch(players, 50, seed=4, board="standard", ports="shifted")
    assert classic == catan_py.simulate_batch(players, 50, seed=4, board="standard", ports="classic")
    assert classic != shifted
    for bad in (dict(ports="flat_earth"), dict(ports="Classic")):
        with pytest.raises(ValueError, match="ports"):
            catan_py.simulate_batch(players, 1, **bad)
        with pytest.raises(ValueError, match="ports"):
            catan_py.VecEnv(1, **bad)

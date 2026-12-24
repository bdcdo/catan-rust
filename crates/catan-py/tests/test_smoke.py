"""Smoke tests of the built extension: `maturin develop --release`, then `pytest`."""

import zlib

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
    env = catan_py.VecEnv(32, seed=2, opponents=["random", "value", "random"])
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
    env = catan_py.VecEnv(4, opponents=[path, (str(path), 0.0), "value"])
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
    players = ["value", "random", "random", "random"]
    one = catan_py.simulate_batch(players, 200, seed=4, n_threads=1)
    many = catan_py.simulate_batch(players, 200, seed=4, n_threads=4)
    assert one == many
    assert one["games"] == 200 and one["stalemates"] == 0
    assert sum(one["player_wins"]) == 200
    assert one["player_wins"][0] > 150


def test_every_bot_sits_by_name_with_a_budget(tmp_path):
    net = catan_py.Network.random("gnn", width=8, layers=1, seed=1)
    path = tmp_path / "net.ctnn"
    net.save(path)
    bots = [
        "first",
        "random",
        "weighted",
        "value",
        "alphabeta:depth=1",
        "turn:node_budget=40,max_depth=3",
        "mcts:iterations=8,c_puct=1.0",
        ("mcts:iterations=4", net),
        ("mcts:iterations=4", str(path)),
    ]
    for i in range(0, len(bots), 3):
        players = ["random", *bots[i : i + 3]]
        one = catan_py.simulate_batch(players, 2, seed=5, n_threads=1, max_actions=200)
        many = catan_py.simulate_batch(players, 2, seed=5, n_threads=4, max_actions=200)
        assert one == many, players
        env = catan_py.VecEnv(2, opponents=bots[i : i + 3])
        obs, _ = env.reset()
        rng = np.random.default_rng(3)
        for _ in range(5):
            env.step(legal_actions(obs["action_mask"], rng))


@pytest.mark.parametrize(
    "player, why",
    [
        ("heuristic", "use .value."),
        ("minimax", "unknown bot"),
        ("value:depth=2", "no parameter"),
        ("mcts:iterations=0", "^mcts: iterations must be"),
        ("mcts:time_ms=5", "wall-clock"),
        (("value", "net.ctnn"), "No such file|os error"),
        (("mcts", "value"), "evaluator is a Network"),
        (("mcts", "heuristic"), "already uses the heuristic"),
        (("mcts", 0.5), "only a checkpoint takes a temperature"),
    ],
)
def test_players_that_are_refused(player, why):
    with pytest.raises(ValueError, match=why):
        catan_py.VecEnv(1, opponents=[player, "random", "random"])


def test_only_mcts_takes_a_checkpoint():
    net = catan_py.Network.random("gnn", width=8, layers=1)
    with pytest.raises(ValueError, match="only mcts"):
        catan_py.VecEnv(1, opponents=[("alphabeta", net), "random", "random"])
    with pytest.raises(ValueError, match="evaluator is a Network"):
        catan_py.VecEnv(1, opponents=[("mcts", (net, 0.5)), "random", "random"])


def test_a_search_that_overflows_asks_for_a_reset(tmp_path):
    path = tmp_path / "huge.ctnn"
    catan_py.Network.random("gnn", width=8, layers=1).save(path)
    data = bytearray(path.read_bytes())
    data[64:] = np.full((len(data) - 64) // 4, 3e38, np.float32).tobytes()
    data[56:60] = zlib.crc32(data[64:], zlib.crc32(data[:56])).to_bytes(4, "little")
    path.write_bytes(data)
    # The agent sits first, so the checkpoint only moves inside `step`.
    env = catan_py.VecEnv(2, opponents=[("mcts:iterations=4", path)] * 3, shuffle_seats=False)
    obs, _ = env.reset()
    rng = np.random.default_rng(0)
    with pytest.raises(BaseException, match="NaN or an infinity"):
        for _ in range(4):
            env.step(legal_actions(obs["action_mask"], rng))
    with pytest.raises(RuntimeError, match="reset"):
        env.step(legal_actions(obs["action_mask"], rng))
    obs, info = env.reset()
    assert (info["seat"] == 0).all()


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
    # Not "value": on the standard board it only builds where both layouts have
    # the same harbor.
    players = ["weighted"] * 4
    classic = catan_py.simulate_batch(players, 50, seed=4, board="standard")
    shifted = catan_py.simulate_batch(players, 50, seed=4, board="standard", ports="shifted")
    assert classic == catan_py.simulate_batch(players, 50, seed=4, board="standard", ports="classic")
    assert classic != shifted
    for bad in (dict(ports="flat_earth"), dict(ports="Classic")):
        with pytest.raises(ValueError, match="ports"):
            catan_py.simulate_batch(players, 1, **bad)
        with pytest.raises(ValueError, match="ports"):
            catan_py.VecEnv(1, **bad)

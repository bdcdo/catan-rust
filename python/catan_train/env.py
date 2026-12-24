"""The environment interface, and a stand-in until ``catan-py`` exists.

``MockCatanEnv`` is NOT Catan. It uses the real board graph, action encoding and
observation layout so that the pipeline runs end to end, but it has no
development cards, no discards, no longest road or largest army, and ends at a
low VP target. Strength measured on it says nothing about strength at Catan.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from . import actions as A
from . import features as F
from . import topology as topo
from .budget import Budget


@dataclass(frozen=True)
class GameResult:
    winner: int  # absolute seat, or -1 if the game was truncated
    vps: tuple[int, int, int, int]  # absolute seats


class EnvProtocol(Protocol):
    """A batch of independent games. Seats in the return values are absolute;
    observations, masks and actions are egocentric to the acting seat.

    A finished game does not reset itself. It reports its ``GameResult`` once,
    then offers only ``skip`` and ignores it until the next ``reset``.
    """

    num_envs: int
    obs_spec: F.ObsSpec

    def reset(self, seeds: Sequence[int]) -> None: ...

    def observe(self) -> tuple[F.Obs, np.ndarray]:
        """Observations of all games and the acting seat of each."""
        ...

    def step(self, actions: np.ndarray) -> list[GameResult | None]:
        """One action per game. Non-``None`` exactly when that game just ended."""
        ...


class SearchableEnv(EnvProtocol, Protocol):
    def clone_game(self, i: int, seed: int) -> EnvProtocol:
        """A one-game copy of game ``i`` with its chance outcomes reseeded.

        Only the mock offers this. A copy of a real game would have to
        resample everything the acting seat cannot see, or search would read the
        opponents' cards, so ``CatanEnv`` searches inside the engine instead.
        """
        ...


def play_round(
    env: EnvProtocol,
    seeds: Sequence[int],
    act: Callable[[F.Obs, np.ndarray, np.ndarray], np.ndarray],
    budget: Budget | None = None,
) -> list[GameResult | None]:
    """Play one game in every env; every game loop goes through here.

    ``act(obs, seats, rows)`` gets all games and returns one action for each
    unfinished one, listed in ``rows``. A game the budget cut short is ``None``.
    """
    budget = budget or Budget()
    env.reset(seeds)
    results: list[GameResult | None] = [None] * env.num_envs
    while not budget.expired() and any(r is None for r in results):
        obs, seats = env.observe()
        rows = np.flatnonzero([r is None for r in results])
        actions = obs.mask.argmax(-1)  # a finished game offers only a no-op
        actions[rows] = act(obs, seats, rows)
        for i, result in enumerate(env.step(actions)):
            if result is not None:
                results[i] = result
    return results


_PIPS = {2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 8: 5, 9: 4, 10: 3, 11: 2, 12: 1}
_NUMBER_SLOT = {n: i for i, n in enumerate((2, 3, 4, 5, 6, 8, 9, 10, 11, 12))}
_TOKENS = (5, 2, 6, 3, 8, 10, 9, 12, 11, 4, 8, 10, 9, 4, 5, 6, 3, 11)
_PHASE = {"setup_settle": 0, "setup_road": 1, "roll": 2, "robber": 4, "steal": 5, "main": 6}
_COSTS = {
    "road": np.array([1, 1, 0, 0, 0]),
    "settlement": np.array([1, 1, 1, 1, 0]),
    "city": np.array([0, 0, 0, 2, 3]),
}
_PIECES = {"road": 15, "settlement": 5, "city": 4}

_VERTEX_EDGES = [
    [e for e, ends in enumerate(topo.EDGE_ENDS) if v in ends] for v in range(topo.N_VERTICES)
]
_NEIGHBORS = [
    [a + b - v for a, b in (topo.EDGE_ENDS[e] for e in _VERTEX_EDGES[v])]
    for v in range(topo.N_VERTICES)
]


class _Game:
    def __init__(self, seed: int, win_vps: int, max_turns: int, port_edges: list[int]):
        self.win_vps, self.max_turns = win_vps, max_turns
        self.rng = np.random.default_rng(seed)
        resources = self.rng.permutation([0] * 4 + [1] * 3 + [2] * 4 + [3] * 4 + [4] * 3 + [5])
        self.resource = [int(r) for r in resources]
        tokens = iter(_TOKENS)
        self.number = [0 if r == 5 else next(tokens) for r in self.resource]
        kinds = self.rng.permutation([0, 1, 2, 3, 4, 5, 5, 5, 5])
        self.port_edges = port_edges
        self.port = {}
        for e, kind in zip(port_edges, kinds):
            for v in topo.EDGE_ENDS[e]:
                self.port[v] = int(kind)
        self.robber = self.resource.index(5)
        self.hand = np.zeros((4, 5), dtype=np.int64)
        self.owner = [-1] * topo.N_VERTICES
        self.is_city = [False] * topo.N_VERTICES
        self.road = [-1] * topo.N_EDGES
        self.turn = 0
        self.seat = 0
        self.phase = "setup_settle"
        self.last_settlement = -1
        self.result: GameResult | None = None

    # -- queries ------------------------------------------------------------
    def vps(self) -> tuple[int, int, int, int]:
        out = [0, 0, 0, 0]
        for o, city in zip(self.owner, self.is_city):
            if o >= 0:
                out[o] += 2 if city else 1
        return tuple(out)

    def _count(self, piece: str, seat: int) -> int:
        if piece == "road":
            return self.road.count(seat)
        city = piece == "city"
        return sum(o == seat and c == city for o, c in zip(self.owner, self.is_city))

    def _free(self, v: int) -> bool:
        return self.owner[v] < 0 and all(self.owner[n] < 0 for n in _NEIGHBORS[v])

    def _can_pay(self, piece: str) -> bool:
        s = self.seat
        return (
            bool((self.hand[s] >= _COSTS[piece]).all()) and self._count(piece, s) < _PIECES[piece]
        )

    def _road_spot(self, e: int) -> bool:
        if self.road[e] >= 0:
            return False
        for v in topo.EDGE_ENDS[e]:
            if self.owner[v] == self.seat:
                return True
            if self.owner[v] < 0 and any(self.road[f] == self.seat for f in _VERTEX_EDGES[v]):
                return True
        return False

    def _victims(self) -> list[int]:
        seats = {self.owner[v] for v in topo.HEX_VERTICES[self.robber]}
        return sorted(s for s in seats if s >= 0 and s != self.seat and self.hand[s].sum() > 0)

    def _rate(self, give: int) -> int:
        mine = {kind for v, kind in self.port.items() if self.owner[v] == self.seat}
        return 2 if give in mine else 3 if 5 in mine else 4

    def legal(self) -> list[int]:
        s = self.seat
        if self.result is not None:
            return [A.index("skip")]
        if self.phase == "setup_settle":
            return [A.index("settlement", v) for v in range(topo.N_VERTICES) if self._free(v)]
        if self.phase == "setup_road":
            return [
                A.index("road", e) for e in _VERTEX_EDGES[self.last_settlement] if self.road[e] < 0
            ]
        if self.phase == "roll":
            return [A.index("roll")]
        if self.phase == "robber":
            return [A.index("robber", h) for h in range(topo.N_HEXES) if h != self.robber]
        if self.phase == "steal":
            return [A.index("steal", (v - s) % 4) for v in self._victims()]
        out = [A.index("end_turn")]
        if self._can_pay("road"):
            out += [A.index("road", e) for e in range(topo.N_EDGES) if self._road_spot(e)]
        if self._can_pay("settlement"):
            out += [
                A.index("settlement", v)
                for v in range(topo.N_VERTICES)
                if self._free(v) and any(self.road[e] == s for e in _VERTEX_EDGES[v])
            ]
        if self._can_pay("city"):
            out += [
                A.index("city", v)
                for v in range(topo.N_VERTICES)
                if self.owner[v] == s and not self.is_city[v]
            ]
        for give in range(5):
            rate = self._rate(give)
            if self.hand[s, give] >= rate:
                out += [
                    A.index("trade", (4 - rate) * 25 + give * 5 + get)
                    for get in range(5)
                    if get != give
                ]
        return out

    # -- transitions ----------------------------------------------------------
    def apply(self, action: int) -> None:
        kind, arg = next(
            (name, action - sl.start)
            for name, sl in A.SLICE.items()
            if sl.start <= action < sl.stop
        )
        s = self.seat
        if kind == "settlement":
            self.owner[arg] = s
            if self.phase == "setup_settle":
                self.last_settlement = arg
                if self.turn >= 4:
                    for h, vs in enumerate(topo.HEX_VERTICES):
                        if arg in vs and self.resource[h] < 5:
                            self.hand[s, self.resource[h]] += 1
                self.phase = "setup_road"
            else:
                self.hand[s] -= _COSTS["settlement"]
        elif kind == "city":
            self.is_city[arg] = True
            self.hand[s] -= _COSTS["city"]
        elif kind == "road":
            self.road[arg] = s
            if self.phase == "setup_road":
                self._next_turn()
            else:
                self.hand[s] -= _COSTS["road"]
        elif kind == "roll":
            self._roll(int(self.rng.integers(1, 7) + self.rng.integers(1, 7)))
        elif kind == "robber":
            self.robber = arg
            self.phase = "steal" if self._victims() else "main"
        elif kind == "steal":
            victim = (s + arg) % 4
            cards = np.repeat(np.arange(5), self.hand[victim])
            card = int(self.rng.choice(cards))
            self.hand[victim, card] -= 1
            self.hand[s, card] += 1
            self.phase = "main"
        elif kind == "trade":
            rate = 4 - arg // 25
            give, get = divmod(arg % 25, 5)
            self.hand[s, give] -= rate
            self.hand[s, get] += 1
        elif kind == "end_turn":
            self._next_turn()

        if self.vps()[s] >= self.win_vps:
            self.result = GameResult(s, self.vps())
        elif self.turn >= self.max_turns:
            self.result = GameResult(-1, self.vps())

    def _roll(self, total: int) -> None:
        if total == 7:
            self.phase = "robber"
            return
        for h, vs in enumerate(topo.HEX_VERTICES):
            if self.number[h] != total or h == self.robber:
                continue
            for v in vs:
                if self.owner[v] >= 0:
                    self.hand[self.owner[v], self.resource[h]] += 2 if self.is_city[v] else 1
        self.phase = "main"

    def _next_turn(self) -> None:
        self.turn += 1
        t = self.turn
        self.seat = t if t < 4 else 7 - t if t < 8 else (t - 8) % 4
        self.phase = "setup_settle" if t < 8 else "roll"

    # -- observation ----------------------------------------------------------
    def encode(self, obs: F.Obs, i: int) -> None:
        me = self.seat
        for h in range(topo.N_HEXES):
            row = obs.hex[i, h]
            row[F.HEX["resource"].start + self.resource[h]] = 1
            n = self.number[h]
            if n:
                row[F.HEX["number"].start + _NUMBER_SLOT[n]] = 1
                row[F.HEX["pips"]] = _PIPS[n] / 5
            row[F.HEX["robber"]] = h == self.robber
        for v in range(topo.N_VERTICES):
            row = obs.vertex[i, v]
            o = self.owner[v]
            if o >= 0:
                key = "city_seat" if self.is_city[v] else "settlement_seat"
                row[F.VERTEX[key].start + (o - me) % 4] = 1
            if v in self.port:
                row[F.VERTEX["port"].start + self.port[v]] = 1
            row[F.VERTEX["blocked"]] = not self._free(v)
        for e in range(topo.N_EDGES):
            if self.road[e] >= 0:
                obs.edge[i, e, F.EDGE["road_seat"].start + (self.road[e] - me) % 4] = 1
            obs.edge[i, e, F.EDGE["port"]] = e in self.port_edges

        g, G = obs.global_[i], F.GLOBAL
        g[G["own_hand"]] = self.hand[me] / 19
        g[G["bank"]] = 1  # the mock's bank is unlimited
        g[G["dev_deck_size"]] = 1
        vps = self.vps()
        for rel in range(4):
            s = (me + rel) % 4
            g[G["hand_size"].start + rel] = self.hand[s].sum() / 19
            g[G["public_vps"].start + rel] = vps[s] / 10
            for piece, key in (
                ("road", "roads_left"),
                ("settlement", "settlements_left"),
                ("city", "cities_left"),
            ):
                g[G[key].start + rel] = 1 - self._count(piece, s) / _PIECES[piece]
        g[G["phase"].start + _PHASE[self.phase]] = 1
        g[G["turn"]] = self.turn / 100
        g[G["rolled"]] = self.phase in ("main", "robber", "steal")


class MockCatanEnv:
    """Implements ``SearchableEnv``. See the module docstring for what it is not."""

    obs_spec = F.MOCK_OBS

    def __init__(
        self,
        num_envs: int = 1,
        win_vps: int = 5,
        max_turns: int = 120,
        seed: int = 0,
        ports: str = "classic",
    ):
        self.num_envs, self.win_vps, self.max_turns = num_envs, win_vps, max_turns
        self.port_edges = topo.PORT_EDGES[ports]
        self.reset([seed + i for i in range(num_envs)])

    def reset(self, seeds: Sequence[int]) -> None:
        assert len(seeds) == self.num_envs
        self.games = [_Game(int(s), self.win_vps, self.max_turns, self.port_edges) for s in seeds]

    def observe(self) -> tuple[F.Obs, np.ndarray]:
        obs = F.Obs.zeros(self.num_envs, self.obs_spec)
        for i, game in enumerate(self.games):
            game.encode(obs, i)
            obs.mask[i, game.legal()] = True
        return obs, np.array([g.seat for g in self.games])

    def step(self, actions: np.ndarray) -> list[GameResult | None]:
        out: list[GameResult | None] = []
        for game, action in zip(self.games, actions):
            if game.result is not None:
                out.append(None)
                continue
            if int(action) not in game.legal():
                raise ValueError(f"illegal action {int(action)} in phase {game.phase}")
            game.apply(int(action))
            out.append(game.result)
        return out

    def clone_game(self, i: int, seed: int) -> MockCatanEnv:
        other = copy.copy(self)
        other.num_envs = 1
        other.games = [copy.deepcopy(self.games[i])]
        other.games[0].rng = np.random.default_rng(seed)
        return other

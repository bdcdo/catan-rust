"""Batched Catan environment and parallel playouts, in Rust.

Action indices are `catan_obs`'s: cumulative kind offsets, with the steal block
relative to the acting seat (`291 + (victim - me) % 4`). Observations are
egocentric, `(me, +1, +2, +3)`. Everything in `info` is by absolute seat.
"""

from os import PathLike
from typing import Any, Callable, Sequence

import numpy as np
from numpy.typing import NDArray

ACTION_SPACE: int
OBS_SCHEMA: int
F_HEX: int
F_VERTEX: int
F_EDGE: int
F_GLOBAL: int
FLAT_DIM: int

# Who sits somewhere:
#   "agent"                          decided from Python (VecEnv only)
#   a bot of `catan-bots`, by name   see below
#   a .ctnn path or a Network        samples at temperature 1
#   (path or Network, temperature)   0 plays the argmax
#   (mcts bot, path or Network)      IS-MCTS with the checkpoint as evaluator
#
# Bots are "first", "random", "weighted", "value" (one ply), "alphabeta",
# "turn" (the rest of the turn) and "mcts", each optionally followed by ":" and
# key=value pairs separated by commas:
#   alphabeta: depth (2)
#   turn:      top_k (6), max_depth (6), node_budget (600), worlds (1)
#   mcts:      iterations (600), c_puct (0.6, or 1.5 with a checkpoint)
# as in "mcts:iterations=200,c_puct=1.0". ("random" on its own is the engine's
# uniform policy, the same play as the bot's.) A wall-clock `time_ms` is refused, so
# that the same seed gives the same games on any machine and thread count.
#
# A bot sees what its seat sees. Named bots sample the hidden cards from that
# alone; (mcts, checkpoint) also counts cards, as `VecEnv.search` does.
#
# Loading refuses weights that are not finite. A checkpoint that still overflows
# while (mcts, checkpoint) searches with it raises `PanicException`, and the
# VecEnv needs a `reset` before the next `step`.
Player = Any

class Network:
    """A `.ctnn` checkpoint run by the Rust forward pass."""

    def __init__(self, path: str | PathLike[str]) -> None: ...
    @staticmethod
    def random(
        arch: str = "gnn",
        *,
        width: int = 64,
        layers: int = 6,
        aux_dim: int = 16,
        seed: int = 0,
    ) -> "Network": ...
    def save(self, path: str | PathLike[str]) -> None: ...
    def dims(self) -> tuple[int, int, int, int, int]:
        """(obs_schema, f_hex, f_vertex, f_edge, f_global)."""
    def forward(
        self, flat: NDArray[np.float32]
    ) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
        """Unmasked (policy [B, 296], value [B, 4], aux [B, A]) logits."""

# flat [B, FLAT_DIM] float32 -> (policy [B, 296], value [B, 4], ...) float32
# logits, unmasked, value egocentric: what Network.forward returns. B varies.
Evaluator = Callable[[NDArray[np.float32]], Sequence[NDArray[np.float32]]]

class VecEnv:
    """`num_envs` games stepped together on a rayon pool.

    `board`: "shuffled" (resources and ports), "random_spiral" (also where the
    number spiral starts and which way it runs), "random_tokens" (the numbers
    too, no adjacent 6/8) or "standard" (one fixed board).

    `ports`: where the nine harbors sit, on any `board`. "classic" is the
    classic board's positions; "shifted" moves that ring three coastal edges
    forward.

    Every `step` applies one agent action per env, then plays forced moves and
    all other seats in Rust until each env has another agent decision.

    The arrays returned are owned by the env and overwritten by the next
    `reset` or `step`: copy what you keep, and do not read them from another
    thread while a call is running.

    `obs`: "flat" [N, FLAT_DIM] float32; "hex", "vertex", "edge", "global"
    are views into it; "action_mask" [N, 296] bool.

    `info`: "seat" [N] int8 (absolute seat now to act), "player" [N] int8 (the
    lineup index at that seat: which of your policies to ask), "acted_seat" [N] int8,
    "rewards" [N, 4] float32 (1 for the winner), "truncated" [N] bool,
    "winner" [N] int8, "vps" [N, 4] uint8, "vp_delta" [N, 4] int8, "players"
    [N, 4] uint8 (index into the lineup at each seat). After a `done`, all but
    "seat" and "player" describe the game that just ended. "vps" counts hidden
    victory-point cards: a training signal, not a policy input. The "vp_delta"
    returned by `step` over one game adds up to its final "vps".
    """

    num_envs: int
    obs: dict[str, NDArray[Any]]
    info: dict[str, NDArray[Any]]

    def __init__(
        self,
        num_envs: int,
        seed: int = 0,
        opponents: Sequence[Player] | None = None,
        *,
        seats: Sequence[Player] | None = None,
        shuffle_seats: bool = True,
        auto_reset: bool = True,
        board: str = "shuffled",
        ports: str = "classic",
        best_rate_only: bool = False,
        max_actions: int = 100_000,
        n_threads: int | None = None,
    ) -> None:
        """One agent and three `opponents` (default random), or all four `seats`."""
    def reset(
        self, seeds: Sequence[int] | None = None
    ) -> tuple[dict[str, NDArray[Any]], dict[str, NDArray[Any]]]:
        """(obs, info). `seeds`, one per env, replays particular games."""
    def step(
        self, actions: NDArray[np.int64]
    ) -> tuple[
        dict[str, NDArray[Any]],
        NDArray[np.float32],
        NDArray[np.bool_],
        dict[str, NDArray[Any]],
    ]:
        """(obs, reward, done, info). `reward` is 1 when the action's seat won.

        An illegal action raises ValueError before any env moves.
        """
    def search(
        self,
        rows: Sequence[int] | None = None,
        *,
        simulations: int = 600,
        c_puct: float | None = None,
        evaluator: "str | PathLike[str] | Network | Evaluator | None" = None,
        seed: int = 0,
    ) -> NDArray[np.float32]:
        """IS-MCTS on the pending decision of each env in `rows` (default all).

        Returns [len(rows), 296] visit counts by action index; a forced decision
        is not searched and gets all `simulations`. The games do not move. The
        search sees what the acting seat sees and guesses the rest afresh in
        every simulation.

        `c_puct` defaults to 0.6 for the heuristic and 1.5 for a network.

        `evaluator`: "heuristic" (default), a `Network` or `.ctnn` path run in
        Rust, or an `Evaluator` called in batches from all the searched games,
        on the calling thread. With an `Evaluator`, each row in `rows` searches
        on a thread of its own, whatever `n_threads` says: the batch is made of
        the games waiting on an answer.
        """
    def set_opponents(
        self,
        opponents: Sequence[Player] | None = None,
        *,
        seats: Sequence[Player] | None = None,
    ) -> None:
        """Change the lineup; each env picks it up at its next game."""

def simulate_batch(
    players: Sequence[Player],
    n_games: int,
    seed: int = 0,
    n_threads: int | None = None,
    *,
    rotate_seats: bool = True,
    board: str = "shuffled",
    ports: str = "classic",
    max_actions: int = 100_000,
) -> dict[str, Any]:
    """Play whole games in Rust.

    Keys: games, decisions, actions, turns, stalemates, winners (by seat),
    player_wins (by position in `players`), vp_hist, phase_decisions,
    phase_actions.
    """

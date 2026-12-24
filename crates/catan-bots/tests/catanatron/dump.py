# SPDX-License-Identifier: GPL-3.0-or-later
"""Dump positions from Catanatron (https://github.com/bcollazo/catanatron) with
what Catanatron itself makes of them, for `tests/catanatron.rs` to compare.

    pip install "git+https://github.com/bcollazo/catanatron@d3f4ad05"
    PYTHONHASHSEED=0 python dump.py --positions 10000 > corpus.jsonl

One JSON object per line: the layout, the position, the playable actions in
Catanatron's order, the features and value of every seat, the value after each
deterministic action, and two depth-2 alpha-beta answers: Catanatron's own, and
a reference search that is its algorithm with two faults mended. At `d3f4ad05`:

- `execute_spectrum` passes no `action_record` for a roll or a purchase, so each
  of the eleven "outcomes" of a roll throws random dice, and every purchase
  outcome draws the card really on top of the deck;
- the alpha-beta window is passed into the children of a chance node, where a
  cut-off is not sound.
"""

import argparse
import json
import math
import multiprocessing
import random

from catanatron.features import (
    build_production_features,
    reachability_features,
    resource_hand_features,
)
from catanatron.game import Game
from catanatron.models.enums import (
    CITY,
    DEVELOPMENT_CARDS,
    RESOURCES,
    SETTLEMENT,
    ActionRecord,
    ActionType,
)
from catanatron.models.map import (
    PORT_DIRECTION_TO_NODEREFS,
    LandTile,
    Port,
    number_probability,
)
from catanatron.models.player import Color, RandomPlayer
from catanatron.players.minimax import AlphaBetaPlayer
from catanatron.players.tree_search_utils import execute_spectrum
from catanatron.players.value import ValueFunctionPlayer, base_fn, value_production
from catanatron.players.weighted_random import WeightedRandomPlayer
from catanatron.state_functions import get_dev_cards_in_hand, player_key

# The order of `catan_core::cards`.
DEVS = ["KNIGHT", "VICTORY_POINT", "ROAD_BUILDING", "YEAR_OF_PLENTY", "MONOPOLY"]
assert sorted(DEVS) == sorted(DEVELOPMENT_CARDS)
NODEREFS = ["NORTH", "NORTHEAST", "SOUTHEAST", "SOUTH", "SOUTHWEST", "NORTHWEST"]
VALUE = base_fn()


def layout(game):
    tiles, ports = [], []
    for (x, _, z), tile in game.state.board.map.tiles.items():
        if isinstance(tile, LandTile):
            nodes = {ref.name: n for ref, n in tile.nodes.items()}
            tiles.append(
                [x, z, tile.resource, tile.number, [nodes[r] for r in NODEREFS]]
            )
        elif isinstance(tile, Port):
            a, b = PORT_DIRECTION_TO_NODEREFS[tile.direction]
            ports.append([tile.resource, tile.nodes[a], tile.nodes[b]])
    return tiles, ports


def features(game, color):
    """The terms of `base_fn`, computed as it computes them."""
    state = game.state
    key = player_key(state, color)
    production = build_production_features(True)(game, color)
    reach = reachability_features(game, color, 2)
    hand = resource_hand_features(game, color)
    held = {r: hand[f"P0_{r}_IN_HAND"] for r in RESOURCES}
    to_city = (max(2 - held["WHEAT"], 0) + max(3 - held["ORE"], 0)) / 5.0
    to_settlement = (
        sum(max(1 - held[r], 0) for r in ["WHEAT", "SHEEP", "BRICK", "WOOD"]) / 4.0
    )
    buildings = state.buildings_by_color[color]
    tiles = set()
    for node in buildings[SETTLEMENT] + buildings[CITY]:
        tiles.update(state.board.map.adjacent_tiles[node])
    return {
        "public_vps": state.player_state[f"{key}_VICTORY_POINTS"],
        "production": value_production(production, "P0"),
        "enemy_production": value_production(production, "P1", False),
        "reachable_production_0": sum(
            reach[f"P0_0_ROAD_REACHABLE_{r}"] for r in RESOURCES
        ),
        "reachable_production_1": sum(
            reach[f"P0_1_ROAD_REACHABLE_{r}"] for r in RESOURCES
        ),
        "hand_synergy": (2 - to_city - to_settlement) / 2,
        "buildable_nodes": len(state.board.buildable_node_ids(color)),
        "num_tiles": len(tiles),
        "num_in_hand": sum(held.values()),
        "longest_road": state.player_state[f"{key}_LONGEST_ROAD_LENGTH"],
        "hand_devs": sum(state.player_state[f"{key}_{d}_IN_HAND"] for d in DEVS),
        "army_size": state.player_state[f"{key}_PLAYED_KNIGHT"],
    }


def encode(action, seats):
    kind, value = action.action_type.value, action.value
    if kind == "BUILD_SETTLEMENT":
        return ["SETTLE", value]
    if kind == "BUILD_CITY":
        return ["CITY", value]
    if kind == "BUILD_ROAD":
        return ["ROAD", value[0], value[1]]
    if kind == "MOVE_ROBBER":
        (x, _, z), victim = value
        return ["ROBBER", x, z, None if victim is None else seats[victim]]
    if kind == "DISCARD_RESOURCE":
        return ["DISCARD", RESOURCES.index(value)]
    if kind == "PLAY_YEAR_OF_PLENTY":
        return ["YOP"] + sorted(RESOURCES.index(r) for r in value)
    if kind == "PLAY_MONOPOLY":
        return ["MONOPOLY", RESOURCES.index(value)]
    if kind == "MARITIME_TRADE":
        rate = sum(r is not None for r in value[:-1])
        return ["TRADE", rate, RESOURCES.index(value[0]), RESOURCES.index(value[-1])]
    return [
        {
            "ROLL": "ROLL",
            "END_TURN": "END",
            "BUY_DEVELOPMENT_CARD": "BUY",
            "PLAY_KNIGHT_CARD": "KNIGHT",
            "PLAY_ROAD_BUILDING": "ROAD_BUILDING",
        }[kind]
    ]


def position(game, seats):
    state = game.state
    board = state.board
    players = []
    for color in state.colors:
        get = lambda name, key=player_key(state, color): state.player_state[
            f"{key}_{name}"
        ]
        players.append(
            {
                "hand": [get(f"{r}_IN_HAND") for r in RESOURCES],
                "devs": [get(f"{d}_IN_HAND") for d in DEVS],
                "played": [
                    0 if d == "VICTORY_POINT" else get(f"PLAYED_{d}") for d in DEVS
                ],
                "owned_at_start": [
                    d != "VICTORY_POINT" and get(f"{d}_OWNED_AT_START") for d in DEVS
                ],
                "vps": get("ACTUAL_VICTORY_POINTS"),
                "longest_road": get("LONGEST_ROAD_LENGTH"),
                "has_road": get("HAS_ROAD"),
                "has_army": get("HAS_ARMY"),
                "has_rolled": get("HAS_ROLLED"),
                "played_dev": get("HAS_PLAYED_DEVELOPMENT_CARD_IN_TURN"),
            }
        )
    tiles, ports = layout(game)
    x, _, z = board.robber_coordinate
    return {
        "tiles": tiles,
        "ports": ports,
        "robber": [x, z],
        "buildings": [
            [node, seats[color], kind == CITY]
            for node, (color, kind) in board.buildings.items()
        ],
        "roads": [
            [a, b, seats[color]] for (a, b), color in board.roads.items() if a < b
        ],
        "players": players,
        # What the road award is worked out from, which the position alone does
        # not give: it depends on what was built first. `get`, so as not to add
        # keys to their `defaultdict`s, whose order breaks ties.
        "road_lengths": [board.road_lengths.get(c, 0) for c in state.colors],
        "road_nodes": [
            sorted(set().union(*board.connected_components.get(c, [])))
            for c in state.colors
        ],
        "bank": state.resource_freqdeck,
        "deck": [state.development_listdeck.count(d) for d in DEVS],
        "prompt": state.current_prompt.value,
        "road_building": state.is_road_building,
        "free_roads": state.free_roads_available,
        "current": state.current_player_index,
        "owner": state.current_turn_index,
        "discard": state.discard_counts,
    }


def forced(game, action, result):
    """A copy of `game` after `action` came out as `result`."""
    copy = game.copy()
    record = ActionRecord(action=action, result=result)
    copy.execute(action, validate_action=False, action_record=record)
    return copy


def spectrum(game, action):
    """`execute_spectrum`, with the rolls and draws it means to make."""
    if action.action_type == ActionType.ROLL:
        return [
            (forced(game, action, (n // 2, math.ceil(n / 2))), number_probability(n))
            for n in range(2, 13)
        ]
    if action.action_type == ActionType.BUY_DEVELOPMENT_CARD:
        unseen = game.state.development_listdeck.copy()
        for color in game.state.colors:
            if color != action.color:
                for card in DEVELOPMENT_CARDS:
                    held = get_dev_cards_in_hand(game.state, color, card)
                    unseen += [card] * held
        outcomes = []
        for card in DEVELOPMENT_CARDS:
            if card not in unseen:
                continue
            # A card that is only in a rival's hand cannot be drawn, and they
            # leave the position as it was.
            copy = game.copy()
            if card in game.state.development_listdeck:
                copy = forced(game, action, card)
            outcomes.append((copy, unseen.count(card) / len(unseen)))
        return outcomes
    return execute_spectrum(game, action)


def search(game, me, depth, alpha, beta):
    """`AlphaBetaPlayer.alphabeta` over `spectrum`, window reopened at chance."""
    if depth == 0 or game.winning_color() is not None:
        return VALUE(game, me), None
    maximizing = game.state.current_color() == me
    best, choice = float("-inf") if maximizing else float("inf"), None
    for i, action in enumerate(game.playable_actions):
        outcomes = spectrum(game, action)
        window = (alpha, beta) if len(outcomes) == 1 else (float("-inf"), float("inf"))
        value = 0
        for outcome, probability in outcomes:
            value += probability * search(outcome, me, depth - 1, *window)[0]
        if maximizing:
            if value > best:
                best, choice = value, i
            alpha = max(alpha, best)
        else:
            if value < best:
                best, choice = value, i
            beta = min(beta, best)
        if alpha >= beta:
            break
    return best, choice


def after(game, action):
    """The value for the actor after a deterministic action, else None."""
    kind = action.action_type.value
    chance = kind in ("ROLL", "BUY_DEVELOPMENT_CARD") or (
        kind == "MOVE_ROBBER" and action.value[1] is not None
    )
    if chance:
        return None
    copy = game.copy()
    copy.execute(action)
    return VALUE(copy, action.color)


def record(game, seats):
    me = game.state.current_color()
    actions = list(game.playable_actions)
    best, choice = search(game.copy(), me, 2, float("-inf"), float("inf"))
    theirs = AlphaBetaPlayer(me).decide(game.copy(), actions)
    out = position(game, seats)
    out.update(
        actions=[encode(a, seats) for a in actions],
        features=[features(game, c) for c in game.state.colors],
        values=[VALUE(game, c) for c in game.state.colors],
        after=[after(game, a) for a in actions],
        search={"best": best, "choice": choice, "catanatron": actions.index(theirs)},
    )
    return json.dumps(out, separators=(",", ":"))


def play(job):
    seed, rate = job
    random.seed(seed)
    colors = [Color.RED, Color.BLUE, Color.ORANGE, Color.WHITE]
    kinds = [RandomPlayer, WeightedRandomPlayer, ValueFunctionPlayer]
    players = [random.choices(kinds, [1, 2, 3])[0](c) for c in colors]
    game = Game(
        players,
        seed=seed,
        number_placement=random.choice(["official_spiral", "random"]),
    )
    seats = {color: i for i, color in enumerate(game.state.colors)}
    # Its own stream, so that sampling does not change how the game goes.
    sampler = random.Random(seed)
    lines = []
    while game.winning_color() is None and game.state.num_turns < 1000:
        if len(game.playable_actions) > 1 and sampler.random() < rate:
            saved = random.getstate()
            lines.append(record(game, seats))
            random.setstate(saved)
        game.play_tick()
    return lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--positions", type=int, default=10_000)
    parser.add_argument("--rate", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    left = args.positions
    jobs = ((seed, args.rate) for seed in range(args.seed, args.seed + left))
    with multiprocessing.Pool() as pool:
        for lines in pool.imap(play, jobs):
            for line in lines[:left]:
                print(line)
            left -= len(lines)
            if left <= 0:
                break


if __name__ == "__main__":
    main()

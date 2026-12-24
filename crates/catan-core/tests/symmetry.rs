//! The twelve symmetries are exact automorphisms, form a group, and carry
//! whole games onto equivalent games.

mod common;

use std::collections::BTreeSet;

use catan_core::action::*;
use catan_core::board::Board;
use catan_core::rng;
use catan_core::rules;
use catan_core::state::{GameState, Phase};
use catan_core::topology::symmetry::*;
use catan_core::topology::*;
use common::check_invariants;

fn assert_bijection(perm: &[u8]) {
    let images: BTreeSet<u8> = perm.iter().copied().collect();
    assert_eq!(images.len(), perm.len());
    assert_eq!(images.last(), Some(&(perm.len() as u8 - 1)));
}

#[test]
fn every_symmetry_is_an_automorphism_of_the_topology() {
    for s in 0..N_SYMMETRIES {
        let (hex, vert, edge) = (&HEX_PERM[s], &VERTEX_PERM[s], &EDGE_PERM[s]);
        assert_bijection(hex);
        assert_bijection(vert);
        assert_bijection(edge);

        for h in 0..N_HEXES {
            let to = hex[h] as usize;
            assert_eq!(
                permute_vertices(s, HEX_INTERSECTIONS[h]),
                HEX_INTERSECTIONS[to]
            );
            let sides: BTreeSet<u8> = HEX_EDGES[h].iter().map(|&e| edge[e as usize]).collect();
            assert_eq!(sides, HEX_EDGES[to].into_iter().collect());
            assert_eq!(
                permute_hexes(s, HEX_NEIGHBOR_MASK[h]),
                HEX_NEIGHBOR_MASK[to]
            );
        }
        for v in 0..N_INTERSECTIONS {
            let to = vert[v] as usize;
            assert_eq!(permute_vertices(s, NEIGHBOR_MASK[v]), NEIGHBOR_MASK[to]);
            assert_eq!(
                permute_edges(s, INTERSECTION_EDGE_MASK[v]),
                INTERSECTION_EDGE_MASK[to]
            );
        }
        for (e, &(a, b)) in EDGE_ENDS.iter().enumerate() {
            let (x, y) = (vert[a as usize], vert[b as usize]);
            assert_eq!(EDGE_ENDS[edge[e] as usize], (x.min(y), x.max(y)));
        }
        assert_eq!(permute_edges(s, BOUNDARY_EDGES), BOUNDARY_EDGES);
    }
}

/// `a` after `b`, found by looking it up: there must be exactly one.
fn compose(a: usize, b: usize) -> usize {
    let matches: Vec<usize> = (0..N_SYMMETRIES)
        .filter(|&c| {
            (0..N_HEXES).all(|i| HEX_PERM[c][i] == HEX_PERM[a][HEX_PERM[b][i] as usize])
                && (0..N_INTERSECTIONS)
                    .all(|i| VERTEX_PERM[c][i] == VERTEX_PERM[a][VERTEX_PERM[b][i] as usize])
                && (0..N_EDGES).all(|i| EDGE_PERM[c][i] == EDGE_PERM[a][EDGE_PERM[b][i] as usize])
        })
        .collect();
    assert_eq!(matches.len(), 1, "{a} after {b} is not one of the twelve");
    matches[0]
}

#[test]
fn the_symmetries_form_the_dihedral_group() {
    let distinct: BTreeSet<_> = VERTEX_PERM.iter().collect();
    assert_eq!(distinct.len(), N_SYMMETRIES);
    for (a, &inverse) in INV_PERM.iter().enumerate() {
        assert_eq!(compose(0, a), a, "0 must be the identity");
        assert_eq!(compose(a, 0), a);
        for b in 0..N_SYMMETRIES {
            compose(a, b);
        }
        assert_eq!(compose(a, inverse), 0);
        assert_eq!(compose(inverse, a), 0);
    }
    // Rotations add their angles; every mirror is its own inverse.
    for turns in 0..6 {
        assert_eq!(compose(1, turns), (turns + 1) % 6);
        assert_eq!(INV_PERM[6 + turns], 6 + turns);
    }
}

#[test]
fn a_sixth_of_a_turn_and_a_mirror_move_what_they_should() {
    // Pin the orientation the module documents. Hex 0 is top left; turned 60°
    // counter-clockwise it is the left corner, and mirrored it is top right.
    assert_eq!(HEX_PERM[1][0], 7);
    assert_eq!(HEX_PERM[6][0], 2);
    assert_eq!(HEX_PERM[1][9], 9);
}

#[test]
fn actions_permute_one_to_one() {
    let all: Vec<Action> = (0..N_KINDS as u8)
        .flat_map(|k| (0..KIND_ARITY[k as usize] as u8).map(move |a| Action::new(k, a)))
        .collect();
    for (s, &inverse) in INV_PERM.iter().enumerate() {
        let images: BTreeSet<Action> = all.iter().map(|&a| permute_action(s, a)).collect();
        assert_eq!(images, all.iter().copied().collect(), "symmetry {s}");
        for &a in &all {
            let b = permute_action(s, a);
            assert_eq!(b.kind(), a.kind());
            assert_eq!(permute_action(inverse, b), a);
            let spatial = matches!(
                a.kind(),
                K_BUILD_SETTLEMENT | K_BUILD_CITY | K_BUILD_ROAD | K_MOVE_ROBBER
            );
            assert!(spatial || a == b);
        }
    }
}

#[test]
fn boards_permute_with_their_ports() {
    for layout in PortLayout::ALL {
        check_permuted_ports(layout);
    }
}

fn check_permuted_ports(layout: PortLayout) {
    let board = Board::random_tokens(11).with_port_layout(layout);
    let mut keep_the_port_frame = Vec::new();
    for s in 0..N_SYMMETRIES {
        let b = permute_board(s, &board);
        assert_eq!(permute_board(INV_PERM[s], &b), board);
        assert_eq!(b.desert, HEX_PERM[s][board.desert as usize]);
        for (h, &to) in HEX_PERM[s].iter().enumerate() {
            let to = to as usize;
            assert_eq!(b.hex_resource[to], board.hex_resource[h]);
            assert_eq!(b.hex_number[to], board.hex_number[h]);
        }
        for (k, &mask) in board.port_masks.iter().enumerate() {
            assert_eq!(b.port_masks[k], permute_vertices(s, mask));
        }
        let mut order = Vec::new();
        for (p, &e) in b.port_edges.iter().enumerate() {
            assert!(BOUNDARY_EDGES & (1u128 << e) != 0);
            let mask = EDGE_END_MASK[e as usize];
            assert_eq!(b.port_masks[b.port_kind[p] as usize] & mask, mask);
            order.push(COASTLINE.iter().position(|&c| c == e).unwrap());
        }
        assert!(order.is_sorted(), "ports left coastline order");
        for t in 0..N_SYMMETRIES {
            assert_eq!(permute_board(t, &b), permute_board(compose(t, s), &board));
        }
        if b.port_edges == layout.edges() {
            keep_the_port_frame.push(s);
        }
    }
    assert_eq!(board, permute_board(0, &board));
    // The ring of 2, 2, 3 gaps repeats every 120 degrees. Whether a mirror also
    // keeps it depends on where the ring starts.
    let expected: &[usize] = match layout {
        PortLayout::Classic => &[0, 2, 4, 7, 9, 11],
        PortLayout::Shifted => &[0, 2, 4],
    };
    assert_eq!(keep_the_port_frame, expected, "{layout:?}");
}

/// The state on the mirrored board. The generator is copied untouched, so the
/// dice and the card draws stay the same.
fn permute_state(sym: usize, s: &GameState) -> GameState {
    let mut t = *s;
    for p in &mut t.players {
        p.roads = permute_edges(sym, p.roads);
        p.settlements = permute_vertices(sym, p.settlements);
        p.cities = permute_vertices(sym, p.cities);
        p.road_ends = permute_vertices(sym, p.road_ends);
    }
    t.occupied = permute_vertices(sym, t.occupied);
    t.blocked = permute_vertices(sym, t.blocked);
    t.robber = HEX_PERM[sym][t.robber as usize];
    t
}

/// Play a game and its image side by side: the same actions are legal, and
/// applying the image of a move gives the image of the result.
#[test]
fn whole_games_are_equivariant() {
    let mut played = BTreeSet::new();
    for sym in 0..N_SYMMETRIES {
        for seed in 0..6u64 {
            let board = Board::random_tokens(seed);
            let mirror = permute_board(sym, &board);
            let mut a = GameState::new(seed, &board);
            let mut b = GameState::new(seed, &mirror);
            assert!(b == permute_state(sym, &a));
            let mut choice = rng::seed_state(seed);
            for _ in 0..3_000 {
                if a.phase == Phase::GameOver {
                    break;
                }
                let la = rules::generate(&a).to_vec();
                let expected: BTreeSet<Action> =
                    la.iter().map(|&x| permute_action(sym, x)).collect();
                let got: BTreeSet<Action> = rules::generate(&b).to_vec().into_iter().collect();
                assert_eq!(got, expected, "symmetry {sym}, seed {seed}, {:?}", a.phase);

                let x = la[rng::below(&mut choice, la.len() as u32) as usize];
                played.insert(x.kind());
                rules::apply(&mut a, &board, x);
                rules::apply(&mut b, &mirror, permute_action(sym, x));
                assert!(
                    b == permute_state(sym, &a),
                    "symmetry {sym}, seed {seed}: states diverged after {x:?}"
                );
                check_invariants(&b, &mirror);
            }
        }
    }
    for kind in [
        K_BUILD_SETTLEMENT,
        K_BUILD_CITY,
        K_BUILD_ROAD,
        K_MOVE_ROBBER,
        K_MARITIME_TRADE,
    ] {
        assert!(played.contains(&kind), "no game exercised kind {kind}");
    }
}

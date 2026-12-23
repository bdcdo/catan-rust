//! The tensors say what the board says.

// Indices name a resource, card kind or seat across parallel arrays.
#![allow(clippy::needless_range_loop)]

mod common;

use std::collections::BTreeSet;

use catan_core::action::*;
use catan_core::cards::*;
use catan_core::rules;
use catan_core::state::{GameState, Phase};
use catan_core::topology::N_INTERSECTIONS;
use catan_obs::{
    ACTION_SPACE, BeliefTracker, EncodeOptions, F_G, F_H, F_V, GraphObs, ObserverView,
    action_from_index, action_index, encode,
};
use common::Game;

fn encoded(g: &Game, seat: u8, best_rate_only: bool) -> GraphObs {
    let mut obs = GraphObs::new();
    let view = ObserverView::of(&g.state, seat);
    let options = EncodeOptions { best_rate_only };
    encode(
        &view,
        &g.board,
        &g.trackers[seat as usize],
        options,
        obs.as_mut(),
    );
    obs
}

fn set_bits(obs: &GraphObs) -> BTreeSet<usize> {
    (0..ACTION_SPACE)
        .filter(|&i| obs.action_mask[i] == 1.0)
        .collect()
}

#[test]
fn action_indices_round_trip_for_every_seat() {
    for seat in 0..4 {
        for i in 0..ACTION_SPACE {
            assert_eq!(action_index(action_from_index(i, seat), seat), i);
        }
        // Steal victims are relative: the next seat over is always the same bit.
        let next = Action::new(K_STEAL_FROM, (seat + 1) % 4);
        assert_eq!(action_index(next, seat), 291 + 1);
    }
    assert_eq!(action_index(Action::new(K_BUILD_ROAD, 0), 0), 108);
    assert_eq!(action_index(Action::new(K_SKIP, 0), 0), 295);
}

#[test]
fn the_mask_is_the_legal_set_for_whoever_is_to_act() {
    let mut steals = 0;
    for seed in 0..12 {
        let mut g = Game::new(seed);
        while !g.over() {
            let s = &g.state;
            let legal = rules::generate(s).to_vec();
            steals += u32::from(s.phase == Phase::Steal);
            let expected = legal.iter().map(|&a| action_index(a, s.current)).collect();
            assert_eq!(set_bits(&encoded(&g, s.current, false)), expected);
            for seat in (0..4).filter(|&p| p != s.current) {
                assert!(set_bits(&encoded(&g, seat, false)).is_empty());
            }
            g.step();
        }
    }
    assert!(steals > 100);
}

#[test]
fn best_rate_only_drops_exactly_the_worse_rates() {
    let mut dropped = 0;
    for seed in 0..12 {
        let mut g = Game::new(seed);
        while !g.over() {
            let seat = g.state.current;
            let all = set_bits(&encoded(&g, seat, false));
            let best = set_bits(&encoded(&g, seat, true));
            assert!(best.is_subset(&all));
            let me = g.state.players[seat as usize];
            for &i in &all {
                let a = action_from_index(i, seat);
                if a.kind() != K_MARITIME_TRADE {
                    assert!(best.contains(&i));
                    continue;
                }
                let (rate, give, get) = a.trade_triple();
                assert_eq!(best.contains(&i), rate == me.trade_rate(give));
                // The exchange itself is never lost, only the bad price.
                let cheapest = Action::trade(me.trade_rate(give), give, get);
                assert!(best.contains(&action_index(cheapest, seat)));
                dropped += u32::from(rate != me.trade_rate(give));
            }
            g.step();
        }
    }
    assert!(dropped > 1_000, "{dropped}");
}

#[test]
fn seat_channels_are_egocentric_and_every_value_is_bounded() {
    for seed in 0..20 {
        let g = Game::at(seed, 100 + seed as u32 * 71);
        for seat in 0..4u8 {
            let obs = encoded(&g, seat, false);
            for v in 0..N_INTERSECTIONS {
                let f = &obs.vertex[v * F_V..][..F_V];
                for rel in 0..4 {
                    let p = &g.state.players[(seat as usize + rel) % 4];
                    assert_eq!(f[rel] == 1.0, p.settlements & (1 << v) != 0);
                    assert_eq!(f[4 + rel] == 1.0, p.cities & (1 << v) != 0);
                }
            }
            // Hand size leads each seat block.
            for rel in 0..4 {
                let p = &g.state.players[(seat as usize + rel) % 4];
                assert_eq!(obs.global[rel * 23], p.hand_size() as f32 / 10.0);
            }
            assert_eq!(obs.hex.chunks(F_H).filter(|f| f[18] == 1.0).count(), 1);
            assert_eq!(obs.global.len(), F_G);
            for &x in obs
                .hex
                .iter()
                .chain(&obs.vertex)
                .chain(&obs.edge)
                .chain(&obs.global)
            {
                assert!((0.0..=10.0).contains(&x), "{x}");
            }
        }
    }
}

#[test]
fn a_dirty_buffer_is_overwritten_completely() {
    let g = Game::at(5, 400);
    let clean = encoded(&g, 1, false);
    let mut obs = GraphObs::new();
    obs.hex.fill(7.0);
    obs.vertex.fill(7.0);
    obs.edge.fill(7.0);
    obs.global.fill(7.0);
    obs.action_mask.fill(7.0);
    let view = ObserverView::of(&g.state, 1);
    let belief: &BeliefTracker = &g.trackers[1];
    encode(
        &view,
        &g.board,
        belief,
        EncodeOptions::default(),
        obs.as_mut(),
    );
    assert_eq!(obs, clean);
}

#[test]
fn a_view_counts_only_public_victory_points() {
    let g = Game::at(1, 0);
    let mut s: GameState = g.state;
    s.players[1].devs[VICTORY_POINT as usize] = 2;
    s.players[1].vps = s.recompute_vps(1);
    let other = ObserverView::of(&s, 0);
    assert_eq!(other.seats[1].public_vps, 0);
    assert_eq!(other.seats[1].dev_count, 2);
    let own = ObserverView::of(&s, 1);
    assert_eq!((own.vps, own.seats[0].public_vps), (2, 0));
}

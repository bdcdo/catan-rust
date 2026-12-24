// SPDX-License-Identifier: GPL-3.0-or-later
// Ported from Catanatron (https://github.com/bcollazo/catanatron).

//! The weights, as data, and the weighted sum.

use catan_core::cards::HAND_LIMIT;

use super::features::Features;

macro_rules! weights {
    ($($(#[$doc:meta])* $name:ident),+ $(,)?) => {
        /// One weight per term. Flat and `f64` so an optimiser can perturb it
        /// as a vector ([`Self::to_array`] / [`Self::from_array`]).
        #[derive(Clone, Copy, Debug, PartialEq)]
        pub struct ValueWeights {
            $($(#[$doc])* pub $name: f64,)+
        }

        impl ValueWeights {
            pub const NAMES: [&'static str; Self::LEN] = [$(stringify!($name)),+];
            pub const LEN: usize = [$(stringify!($name)),+].len();

            pub fn to_array(&self) -> [f64; Self::LEN] {
                [$(self.$name),+]
            }

            pub fn from_array(a: [f64; Self::LEN]) -> ValueWeights {
                let [$($name),+] = a;
                ValueWeights { $($name),+ }
            }
        }
    };
}

weights!(
    public_vps,
    production,
    enemy_production,
    num_tiles,
    reachable_production_0,
    reachable_production_1,
    buildable_nodes,
    /// Per road of the longest road, when there is nowhere left to settle.
    longest_road,
    /// The same when there is. A literal `0.1` in Catanatron.
    longest_road_idle,
    hand_synergy,
    hand_resources,
    /// Added once when the hand is over the discard limit.
    discard_penalty,
    hand_devs,
    army_size,
    /// Per own victory-point card. Catanatron has no such term.
    hidden_vps,
);

impl ValueWeights {
    /// `DEFAULT_WEIGHTS` of Catanatron's `players/value.py` at `d3f4ad05`.
    pub const CATANATRON: ValueWeights = ValueWeights {
        public_vps: 3e14,
        production: 1e8,
        enemy_production: -1e8,
        num_tiles: 1.0,
        reachable_production_0: 0.0,
        reachable_production_1: 1e4,
        buildable_nodes: 1e3,
        longest_road: 10.0,
        longest_road_idle: 0.1,
        hand_synergy: 1e2,
        hand_resources: 1.0,
        discard_penalty: -5.0,
        hand_devs: 10.0,
        army_size: 10.1,
        hidden_vps: 0.0,
    };

    /// `CONTENDER_WEIGHTS` from the same file.
    pub const CATANATRON_CONTENDER: ValueWeights = ValueWeights {
        public_vps: 300000000000001.94,
        production: 100000002.04188395,
        enemy_production: -99999998.03389844,
        num_tiles: 2.91440418,
        reachable_production_0: 2.03820085,
        reachable_production_1: 10002.01877315,
        buildable_nodes: 1001.86278466,
        longest_road: 12.127388499999999,
        longest_road_idle: 0.1,
        hand_synergy: 102.40606877,
        hand_resources: 2.43644327,
        discard_penalty: -3.00141993,
        hand_devs: 10.7216698,
        army_size: 12.93844622,
        hidden_vps: 0.0,
    };

    /// The same terms in log-odds units, for a value head. Catanatron's scale
    /// is a priority order spanning fourteen digits, which no probability can
    /// hold. Fitted to the winners of self-play games by `examples/tune.rs`;
    /// the terms are correlated, so no single weight reads as the worth of its
    /// term.
    pub const WIN_PROB: ValueWeights = ValueWeights {
        public_vps: 0.424,
        production: 1.685,
        enemy_production: 0.158,
        num_tiles: -0.005,
        reachable_production_0: 0.746,
        reachable_production_1: 0.200,
        buildable_nodes: -0.095,
        longest_road: 0.082,
        longest_road_idle: 0.103,
        hand_synergy: 0.059,
        hand_resources: 0.059,
        discard_penalty: -0.027,
        hand_devs: 0.397,
        army_size: 0.119,
        hidden_vps: 0.161,
    };
}

/// The weighted sum, **in Catanatron's order of addition**. Do not reorder.
pub fn score(f: &Features, w: &ValueWeights) -> f64 {
    let discard = if f.num_in_hand > f64::from(HAND_LIMIT) {
        w.discard_penalty
    } else {
        0.0
    };
    let road_factor = if f.buildable_nodes == 0.0 {
        w.longest_road
    } else {
        w.longest_road_idle
    };
    f.public_vps * w.public_vps
        + f.production * w.production
        + f.enemy_production * w.enemy_production
        + f.reachable_production_0 * w.reachable_production_0
        + f.reachable_production_1 * w.reachable_production_1
        + f.hand_synergy * w.hand_synergy
        + f.buildable_nodes * w.buildable_nodes
        + f.num_tiles * w.num_tiles
        + f.num_in_hand * w.hand_resources
        + discard
        + f.longest_road * road_factor
        + f.hand_devs * w.hand_devs
        + f.army_size * w.army_size
        + f.vp_cards * w.hidden_vps
}

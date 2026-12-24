//! Stable benchmark positions, captured from real playouts.
//!
//! Benchmarks against hand-built toy states measure the wrong thing: real
//! `generate` cost depends on how full the board is and how many resources are
//! in hand. These snapshots come from actual deterministic games, so the
//! numbers move only when the engine does.

#![allow(dead_code)]

use catan_core::action::{Action, KIND_NAMES, N_KINDS};
use catan_core::board::Board;
use catan_core::legal::LegalActions;
use catan_core::policy::{Policies, RandomPolicy};
use catan_core::rules;
use catan_core::state::{GameState, N_PHASES, Phase};
use catan_core::view::PlayerView;

/// How many games may be played to find every action kind.
const MAX_GAMES: u64 = 16;

pub struct Corpus {
    pub board: Board,
    /// One representative state per phase, or `None` for phases the first game
    /// never reached.
    pub by_phase: [Option<GameState>; N_PHASES],
    /// States sampled by turn number, for early / mid / late `Main` positions.
    pub by_turn: Vec<(u16, GameState)>,
    /// `(state, action)` pairs indexed by action kind, all legal.
    pub by_kind: Vec<(GameState, Action)>,
}

impl Corpus {
    /// Drive deterministic games and snapshot along the way.
    ///
    /// Phases and turns come from the game seeded with `seed` alone. The games
    /// after it only fill in action kinds it never offered, so adding one does
    /// not move the positions the other benchmarks time.
    pub fn build(seed: u64) -> Corpus {
        let board = Board::standard();
        let mut by_phase: [Option<GameState>; N_PHASES] = [None; N_PHASES];
        let mut by_turn: Vec<(u16, GameState)> = Vec::new();
        let mut by_kind: Vec<Option<(GameState, Action)>> = vec![None; N_KINDS];
        // Turn 8 is the first non-setup turn; earlier ones never reach Main.
        let mut want_turns = vec![8u16, 20, 40, 70, 140];

        for game in 0..MAX_GAMES {
            let mut policies = RandomPolicy::seats(seed + game);
            let mut s = GameState::new(seed + game, &board);
            // The same bound `sim::play_game` uses. Without it a rules bug that
            // stalls a game hangs `cargo bench` with no output until the CI job
            // times out, which is a far worse way to find out.
            let mut actions = 0u32;
            while s.phase != Phase::GameOver && actions < catan_core::sim::MAX_ACTIONS {
                let la = rules::generate(&s);
                let n = la.count();

                if game == 0 {
                    if by_phase[s.phase.index()].is_none() {
                        by_phase[s.phase.index()] = Some(s);
                    }
                    if s.phase == Phase::Main {
                        // Snapshot at the first Main decision at or after each
                        // wanted turn, labelled by the turn that was asked for.
                        while let Some(&t) = want_turns.first() {
                            if s.turn < t {
                                break;
                            }
                            by_turn.push((t, s));
                            want_turns.remove(0);
                        }
                    }
                }
                for k in 0..n {
                    let a = la.select(k);
                    let slot = &mut by_kind[a.kind() as usize];
                    if slot.is_none() {
                        *slot = Some((s, a));
                    }
                }

                let k = policies.choose(PlayerView::to_act(&s), &board, &la, n);
                rules::apply(&mut s, &board, la.select(k));
                actions += 1;
            }
            if by_kind.iter().all(Option::is_some) {
                break;
            }
        }

        let by_kind = by_kind
            .into_iter()
            .zip(KIND_NAMES)
            .map(|(slot, name)| {
                slot.unwrap_or_else(|| panic!("no sample for {name} in {MAX_GAMES} games"))
            })
            .collect();

        Corpus {
            board,
            by_phase,
            by_turn,
            by_kind,
        }
    }

    pub fn phase(&self, p: Phase) -> GameState {
        self.by_phase[p.index()].unwrap_or_else(|| panic!("no sample for {p:?}"))
    }

    pub fn turn(&self, t: u16) -> GameState {
        self.by_turn
            .iter()
            .find(|(x, _)| *x == t)
            .map(|(_, s)| *s)
            .unwrap_or_else(|| panic!("no sample for turn {t}"))
    }

    pub fn kind(&self, k: u8) -> (GameState, Action) {
        self.by_kind[k as usize]
    }

    pub fn legal(&self, s: &GameState) -> LegalActions {
        rules::generate(s)
    }
}

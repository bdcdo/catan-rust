//! A seated bot may depend only on what its seat can see.

mod common;

use catan_bots::bot::{Kind, Seated};
use catan_bots::{Determinizer, FromView};
use catan_core::policy::Policy;
use catan_core::rng::seed_state;
use catan_core::rules;
use catan_obs::ObserverView;

#[test]
fn decisions_ignore_hidden_cards_and_future_dice() {
    let mut rng = seed_state(1000);
    let positions = common::positions(8, 17);
    let mut changed = 0;
    for (i, (board, s)) in positions.iter().enumerate() {
        // Same view, hidden cards dealt again, another dice generator.
        let view = ObserverView::of(s, s.current);
        let other = FromView.sample(&view, board, &mut rng);
        assert_eq!(ObserverView::of(&other, s.current), view);
        changed += usize::from(other.players.map(|p| p.hand) != s.players.map(|p| p.hand));

        let la = rules::generate(s);
        assert_eq!(la, rules::generate(&other), "own legal actions are public");
        for kind in Kind::ALL {
            let n = la.count();
            assert_eq!(
                Seated(kind.build(7)).choose(s, board, &la, n),
                Seated(kind.build(7)).choose(&other, board, &la, n),
                "{} saw something hidden at position {i} ({:?})",
                kind.name(),
                s.phase
            );
        }
    }
    assert!(
        changed > positions.len() / 3,
        "only {changed} of {} positions were actually reshuffled",
        positions.len()
    );
}

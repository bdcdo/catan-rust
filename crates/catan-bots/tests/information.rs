//! A seated bot may depend only on what its seat can see.

mod common;

use catan_bots::bot::{Kind, Seated};
use catan_bots::search::SoIsmctsBot;
use catan_bots::{Determinizer, Evaluation, Evaluator, FromView, HeuristicEvaluator};
use catan_core::policy::Policy;
use catan_core::rng::seed_state;
use catan_core::{Board, GameState, LegalActions, PlayerView, rules};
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
        let seen = |s| PlayerView::new(s, view.seat);
        for kind in Kind::ALL {
            let n = la.count();
            assert_eq!(
                Seated(kind.build(7)).choose(seen(s), board, &la, n),
                Seated(kind.build(7)).choose(seen(&other), board, &la, n),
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

/// The heuristic behind the path a network takes: a card counter per seat along
/// each line, one evaluation per new node.
struct Counting(HeuristicEvaluator);

impl Evaluator for Counting {
    fn evaluate(&mut self, view: &ObserverView, board: &Board, la: &LegalActions) -> Evaluation {
        self.0.evaluate(view, board, la)
    }

    fn counts_cards(&self) -> bool {
        true
    }
}

/// A determinizer that peeks, to show the comparison below can fail.
struct Cheat(GameState);

impl Determinizer for Cheat {
    fn sample(&mut self, _: &ObserverView, _: &Board, _: &mut u64) -> GameState {
        self.0
    }
}

#[test]
fn root_visits_ignore_hidden_cards() {
    fn visits<E: Evaluator, D: Determinizer>(
        mut bot: SoIsmctsBot<E, D>,
        view: &ObserverView,
        board: &Board,
        la: &LegalActions,
    ) -> Vec<u32> {
        bot.config.iterations = 100;
        bot.visits(view, board, la)
    }
    let heuristic = HeuristicEvaluator::default;
    let bot = |seed| SoIsmctsBot::new(seed, heuristic());
    let counting = |seed| SoIsmctsBot::new(seed, Counting(heuristic()));

    let mut rng = seed_state(2000);
    let mut peeked = 0;
    for (board, s) in common::positions(6, 23) {
        let view = ObserverView::of(&s, s.current);
        let other = FromView.sample(&view, &board, &mut rng);
        let la = rules::generate(&s);

        let plain = visits(bot(7), &view, &board, &la);
        assert_eq!(plain.iter().sum::<u32>(), 100);
        let again = ObserverView::of(&other, s.current);
        assert_eq!(plain, visits(bot(7), &again, &board, &la));
        assert_eq!(
            visits(counting(7), &view, &board, &la),
            visits(counting(7), &again, &board, &la)
        );
        peeked += usize::from(
            visits(bot(7).with_determinizer(Cheat(s)), &view, &board, &la)
                != visits(bot(7).with_determinizer(Cheat(other)), &view, &board, &la),
        );
    }
    assert!(peeked > 0, "a search that peeks went unnoticed");
}

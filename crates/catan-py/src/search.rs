//! The engine's IS-MCTS over the games of a [`VecEnv`](crate::venv::VecEnv),
//! judged by the heuristic, by a `.ctnn` run here, or by a batched evaluator
//! outside this crate (torch or MLX, on whatever device it likes).
//!
//! A search asks for one position at a time, so the batch comes from searching
//! many games at once: each game has a thread of its own, which blocks on every
//! question, and the calling thread answers them all together once every
//! thread is either waiting or done. A game's tree is therefore exactly the one
//! it would grow alone, given the same answers.

use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, SyncSender, channel, sync_channel};

use catan_bots::eval::{softmax_in_place, winner_value};
use catan_bots::{Evaluation, Evaluator};
use catan_core::action::ACTION_SPACE;
use catan_core::{Board, LegalActions, N_PLAYERS};
use catan_nn::{Network, Observation, Output, Scratch};
use catan_obs::{BeliefTracker, ObserverView, action_index, relative_seat};

use crate::table::{FLAT_DIM, encode_view};

/// A network's two heads for one position, both unnormalised: policy by action
/// index, value in the seat order of the features.
#[derive(Clone, Copy)]
pub struct Heads {
    policy: [f32; ACTION_SPACE],
    value: [f32; N_PLAYERS],
}

/// Where a [`NetEvaluator`] gets its numbers.
pub trait Forward {
    /// `None` once whoever was answering has given up, and the search's result
    /// is going to be thrown away.
    fn forward(&mut self, flat: &[f32]) -> Option<Heads>;
}

/// A `.ctnn` on the searching thread.
pub struct Local {
    net: Arc<Network>,
    scratch: Scratch,
    out: Output,
}

impl Local {
    pub fn new(net: Arc<Network>) -> Local {
        Local {
            net,
            scratch: Scratch::default(),
            out: Output::default(),
        }
    }
}

impl Forward for Local {
    fn forward(&mut self, flat: &[f32]) -> Option<Heads> {
        let obs = Observation::from_flat(self.net.header(), flat);
        self.net.forward(obs, &mut self.scratch, &mut self.out);
        Some(Heads {
            policy: self.out.policy,
            value: self.out.value,
        })
    }
}

/// A question to the thread that evaluates in batches.
enum Message {
    Ask {
        job: usize,
        flat: Vec<f32>,
        reply: SyncSender<Heads>,
    },
    Done,
}

/// The evaluator of one searching thread in [`batched`].
pub struct Remote {
    job: usize,
    ask: Sender<Message>,
}

impl Forward for Remote {
    fn forward(&mut self, flat: &[f32]) -> Option<Heads> {
        let (reply, answer) = sync_channel(1);
        let question = Message::Ask {
            job: self.job,
            flat: flat.to_vec(),
            reply,
        };
        self.ask.send(question).ok()?;
        answer.recv().ok()
    }
}

/// A searching thread is done with its evaluator when it drops it, however it
/// ends.
impl Drop for Remote {
    fn drop(&mut self) {
        // Nobody is listening if the evaluator failed, and nobody needs to.
        let _ = self.ask.send(Message::Done);
    }
}

/// Run `jobs` searches, each on its own thread, answering their questions in
/// batches on this one.
///
/// `evaluate` takes `[B, FLAT_DIM]` observations, row-major, and returns
/// policy `[B, 296]` and value `[B, 4]` the same way. Rows are in job order.
/// If it fails, the searches run out on uniform guesses and the error is
/// returned.
pub fn batched<R: Send, E>(
    jobs: usize,
    search: impl Fn(usize, Remote) -> R + Sync,
    evaluate: impl FnMut(Vec<f32>) -> Result<(Vec<f32>, Vec<f32>), E>,
) -> Result<Vec<R>, E> {
    let (ask, questions) = channel();
    let search = &search;
    std::thread::scope(|scope| {
        let threads: Vec<_> = (0..jobs)
            .map(|job| {
                let ask = ask.clone();
                scope.spawn(move || search(job, Remote { job, ask }))
            })
            .collect();
        drop(ask);
        let served = serve(questions, jobs, evaluate);
        let results = threads
            .into_iter()
            .map(|t| t.join().unwrap_or_else(|p| std::panic::resume_unwind(p)))
            .collect();
        served.map(|()| results)
    })
}

/// Takes the receiver by value: returning drops it, which is what releases the
/// threads still asking.
fn serve<E>(
    questions: Receiver<Message>,
    mut running: usize,
    mut evaluate: impl FnMut(Vec<f32>) -> Result<(Vec<f32>, Vec<f32>), E>,
) -> Result<(), E> {
    let mut batch = Vec::with_capacity(running);
    loop {
        while batch.len() < running {
            match questions.recv() {
                Ok(Message::Ask { job, flat, reply }) => batch.push((job, flat, reply)),
                Ok(Message::Done) => running -= 1,
                Err(_) => return Ok(()),
            }
        }
        if batch.is_empty() {
            return Ok(());
        }
        // Arrival order is the scheduler's; a batch must not depend on it.
        batch.sort_by_key(|&(job, ..)| job);
        let mut flat = Vec::with_capacity(batch.len() * FLAT_DIM);
        for (_, row, _) in &batch {
            flat.extend_from_slice(row);
        }
        let (policy, value) = evaluate(flat)?;
        assert_eq!(policy.len(), batch.len() * ACTION_SPACE, "policy size");
        assert_eq!(value.len(), batch.len() * N_PLAYERS, "value size");
        let rows = policy
            .chunks_exact(ACTION_SPACE)
            .zip(value.chunks_exact(N_PLAYERS));
        for ((_, _, reply), (p, v)) in batch.drain(..).zip(rows) {
            let heads = Heads {
                policy: p.try_into().expect("chunk size"),
                value: v.try_into().expect("chunk size"),
            };
            // A thread waits for every question it sends.
            let _ = reply.send(heads);
        }
    }
}

/// A policy/value network as `catan-bots`' searches see it.
pub struct NetEvaluator<'a, F> {
    forward: F,
    flat: Vec<f32>,
    broken: &'a mut bool,
}

impl<'a, F: Forward> NetEvaluator<'a, F> {
    /// `broken` is set if the network returns a NaN or an infinity somewhere it
    /// is read. The caller keeps it, because the search takes the evaluator.
    pub fn new(forward: F, broken: &'a mut bool) -> Self {
        NetEvaluator {
            forward,
            flat: vec![0.0; FLAT_DIM],
            broken,
        }
    }
}

impl<F: Forward> Evaluator for NetEvaluator<'_, F> {
    fn evaluate(&mut self, view: &ObserverView, board: &Board, la: &LegalActions) -> Evaluation {
        self.evaluate_counted(view, &BeliefTracker::from_view(view), board, la)
    }

    fn counts_cards(&self) -> bool {
        true
    }

    fn evaluate_counted(
        &mut self,
        view: &ObserverView,
        counts: &BeliefTracker,
        board: &Board,
        la: &LegalActions,
    ) -> Evaluation {
        if let Some(value) = winner_value(view) {
            return Evaluation {
                priors: Vec::new(),
                value,
            };
        }
        let mut mask = [0.0; ACTION_SPACE];
        // Checkpoints play with whatever the engine allows.
        encode_view(view, board, counts, false, &mut self.flat, &mut mask);
        let heads = self.forward.forward(&self.flat).unwrap_or(Heads {
            policy: [0.0; ACTION_SPACE],
            value: [0.0; N_PLAYERS],
        });
        let mut priors: Vec<f32> = (0..la.count())
            .map(|k| heads.policy[action_index(la.select(k), view.seat)])
            .collect();
        let mut egocentric = heads.value;
        *self.broken |= !priors.iter().chain(&egocentric).all(|x| x.is_finite());
        softmax_in_place(&mut priors);
        softmax_in_place(&mut egocentric);
        Evaluation {
            priors,
            value: std::array::from_fn(|p| egocentric[relative_seat(view.seat, p as u8) as usize]),
        }
    }
}

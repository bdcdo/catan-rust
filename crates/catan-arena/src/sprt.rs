//! Sequential probability ratio test for a 4-player duel.
//!
//! The observation is a **board**: the number of its four rotations the
//! candidate won, 0 to 4. That is the analogue of Fishtest's pentanomial game
//! pairs, and it keeps the test valid when the games of a board are correlated.
//! The log-likelihood ratio is the generalised one: each hypothesis gets the
//! maximum likelihood distribution over the five outcomes with its mean.
//!
//! Strength is on the Plackett-Luce scale: an Elo difference `d` against three
//! equal opponents is a win probability of `g / (g + 3)`, `g = 10^(d / 400)`.
//! Even strength is 25%.

/// Win probability against three opponents `elo` points weaker.
pub fn win_probability(elo: f64) -> f64 {
    let g = 10f64.powf(elo / 400.0);
    g / (g + 3.0)
}

/// Inverse of [`win_probability`].
pub fn elo_of(p: f64) -> f64 {
    400.0 * (3.0 * p / (1.0 - p)).log10()
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sprt {
    pub elo0: f64,
    pub elo1: f64,
    /// Chance of accepting H1 when H0 holds.
    pub alpha: f64,
    /// Chance of accepting H0 when H1 holds.
    pub beta: f64,
}

impl Default for Sprt {
    fn default() -> Self {
        Sprt {
            elo0: 0.0,
            elo1: 30.0,
            alpha: 0.05,
            beta: 0.05,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    AcceptH0,
    AcceptH1,
    Continue,
}

impl Sprt {
    pub fn validate(&self) -> Result<(), String> {
        let rates = 0.0 < self.alpha && self.alpha < 0.5 && 0.0 < self.beta && self.beta < 0.5;
        if !rates {
            return Err("alpha and beta must be between 0 and 0.5".into());
        }
        if !(self.elo0 < self.elo1 && self.elo0.abs() < 2000.0 && self.elo1.abs() < 2000.0) {
            return Err("elo0 must be below elo1, both within 2000".into());
        }
        Ok(())
    }

    /// Stop and accept H0 at or below the first, H1 at or above the second.
    pub fn bounds(&self) -> (f64, f64) {
        (
            (self.beta / (1.0 - self.alpha)).ln(),
            ((1.0 - self.beta) / self.alpha).ln(),
        )
    }

    /// Log-likelihood ratio of H1 to H0 given `boards[w]` boards with `w` wins.
    pub fn llr(&self, boards: &[u64; 5]) -> f64 {
        if boards.iter().all(|&n| n == 0) {
            return 0.0;
        }
        // Fishtest's regularisation: an outcome never seen is rare, not impossible.
        let n: [f64; 5] = boards.map(|c| if c == 0 { 1e-3 } else { c as f64 });
        let s0 = win_probability(self.elo0);
        let s1 = win_probability(self.elo1);
        let (x0, x1) = (tilt(&n, s0), tilt(&n, s1));
        (0..5)
            .map(|w| {
                let score = w as f64 / 4.0;
                n[w] * ((1.0 + x0 * (score - s0)).ln() - (1.0 + x1 * (score - s1)).ln())
            })
            .sum()
    }

    pub fn verdict(&self, boards: &[u64; 5]) -> Verdict {
        let llr = self.llr(boards);
        let (low, high) = self.bounds();
        if llr >= high {
            Verdict::AcceptH1
        } else if llr <= low {
            Verdict::AcceptH0
        } else {
            Verdict::Continue
        }
    }
}

/// The `x` for which `p_w / (1 + x (w/4 - s))` has mean `s`.
fn tilt(n: &[f64; 5], s: f64) -> f64 {
    let excess = |x: f64| -> f64 {
        (0..5)
            .map(|w| {
                let d = w as f64 / 4.0 - s;
                n[w] * d / (1.0 + x * d)
            })
            .sum()
    };
    // Decreasing between the poles at -1/(1 - s) and 1/s.
    let (mut low, mut high) = (-1.0 / (1.0 - s), 1.0 / s);
    for _ in 0..200 {
        let mid = 0.5 * (low + high);
        if excess(mid) > 0.0 {
            low = mid;
        } else {
            high = mid;
        }
    }
    0.5 * (low + high)
}

#[cfg(test)]
mod tests {
    use super::*;
    use catan_core::rng::{next_u32, seed_state};

    #[test]
    fn the_elo_scale_is_centred_on_a_quarter() {
        assert!((win_probability(0.0) - 0.25).abs() < 1e-12);
        assert!((win_probability(30.0) - 0.2838).abs() < 1e-4);
        for elo in [-200.0, -10.0, 0.0, 35.0, 400.0] {
            assert!((elo_of(win_probability(elo)) - elo).abs() < 1e-9);
        }
    }

    /// One game of four at exactly 25% is H0; the ratio must drift down.
    #[test]
    fn identical_agents_are_accepted_as_h0() {
        let sprt = Sprt::default();
        assert_eq!(sprt.llr(&[0; 5]), 0.0);
        assert_eq!(sprt.verdict(&[0, 30, 0, 0, 0]), Verdict::Continue);
        assert_eq!(sprt.verdict(&[0, 200, 0, 0, 0]), Verdict::AcceptH0);
        assert_eq!(sprt.verdict(&[0, 0, 0, 20, 20]), Verdict::AcceptH1);
    }

    /// Draw boards of four independent games and count how often each
    /// hypothesis is accepted: the error rates the test claims to have.
    fn accept_h1_rate(sprt: Sprt, p: f64, seed: u64) -> f64 {
        let mut rng = seed_state(seed);
        let threshold = (p * (1u64 << 32) as f64) as u64;
        let runs = 600;
        let mut accepted = 0;
        for _ in 0..runs {
            let mut boards = [0u64; 5];
            loop {
                let wins = (0..4)
                    .filter(|_| (next_u32(&mut rng) as u64) < threshold)
                    .count();
                boards[wins] += 1;
                match sprt.verdict(&boards) {
                    Verdict::Continue => {}
                    verdict => {
                        accepted += u32::from(verdict == Verdict::AcceptH1);
                        break;
                    }
                }
            }
        }
        accepted as f64 / runs as f64
    }

    #[test]
    fn the_error_rates_are_about_what_was_asked() {
        // A wide gap, so each run takes tens of boards rather than thousands.
        let sprt = Sprt {
            elo1: 120.0,
            ..Sprt::default()
        };
        let under_h0 = accept_h1_rate(sprt, win_probability(0.0), 1);
        let under_h1 = accept_h1_rate(sprt, win_probability(120.0), 2);
        assert!(under_h0 < 0.08, "false positives: {under_h0}");
        assert!(under_h1 > 0.92, "power: {under_h1}");
    }

    #[test]
    fn nonsense_parameters_are_refused() {
        assert!(Sprt::default().validate().is_ok());
        for bad in [
            Sprt {
                elo1: 0.0,
                ..Sprt::default()
            },
            Sprt {
                alpha: 0.0,
                ..Sprt::default()
            },
            Sprt {
                beta: 0.7,
                ..Sprt::default()
            },
            Sprt {
                elo1: f64::NAN,
                ..Sprt::default()
            },
        ] {
            assert!(bad.validate().is_err(), "{bad:?}");
        }
    }
}

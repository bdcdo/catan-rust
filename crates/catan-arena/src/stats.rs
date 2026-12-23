//! Intervals: Wilson per game, and the cluster bootstrap over boards.
//!
//! The four games of a board share it, so they are not four independent
//! observations. The bootstrap resamples **boards**, and is the interval to
//! quote; Wilson is reported beside it because other projects publish it.

use catan_core::rng::{below_unbiased, seed_state};

/// The 97.5% point of the normal distribution.
pub const Z95: f64 = 1.959_963_984_540_054;

pub const BOOTSTRAP_SAMPLES: usize = 10_000;

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Interval {
    pub low: f64,
    pub high: f64,
}

/// Wilson score interval for `wins` in `games`.
pub fn wilson(wins: u64, games: u64, z: f64) -> Interval {
    if games == 0 {
        return Interval {
            low: 0.0,
            high: 1.0,
        };
    }
    let n = games as f64;
    let p = wins as f64 / n;
    let z2 = z * z;
    let centre = (p + z2 / (2.0 * n)) / (1.0 + z2 / n);
    let half = z / (1.0 + z2 / n) * (p * (1.0 - p) / n + z2 / (4.0 * n * n)).sqrt();
    Interval {
        low: (centre - half).max(0.0),
        high: (centre + half).min(1.0),
    }
}

/// Percentile interval of `statistic` over boards drawn with replacement.
///
/// `statistic` gets the indices of the drawn boards.
pub fn cluster_bootstrap(
    clusters: usize,
    samples: usize,
    seed: u64,
    mut statistic: impl FnMut(&[usize]) -> f64,
) -> Interval {
    assert!(clusters > 0 && samples > 0, "nothing to resample");
    let mut rng = seed_state(seed);
    let mut drawn = vec![0usize; clusters];
    let mut values: Vec<f64> = (0..samples)
        .map(|_| {
            for slot in drawn.iter_mut() {
                *slot = below_unbiased(&mut rng, clusters as u32) as usize;
            }
            statistic(&drawn)
        })
        .collect();
    values.sort_by(f64::total_cmp);
    percentile_interval(&values)
}

/// The central 95% of `sorted`, which is in ascending order and not empty.
pub fn percentile_interval(sorted: &[f64]) -> Interval {
    let at = |q: f64| sorted[((sorted.len() - 1) as f64 * q).round() as usize];
    Interval {
        low: at(0.025),
        high: at(0.975),
    }
}

/// Bootstrap of a ratio of sums: `(numerator, denominator)` per board.
pub fn bootstrap_ratio(per_cluster: &[(f64, f64)], samples: usize, seed: u64) -> Interval {
    cluster_bootstrap(per_cluster.len(), samples, seed, |drawn| {
        let (mut top, mut bottom) = (0.0, 0.0);
        for &i in drawn {
            top += per_cluster[i].0;
            bottom += per_cluster[i].1;
        }
        if bottom == 0.0 { 0.0 } else { top / bottom }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wilson_matches_the_textbook() {
        let i = wilson(50, 200, Z95);
        assert!((i.low - 0.19508).abs() < 1e-4, "{i:?}");
        assert!((i.high - 0.31434).abs() < 1e-4, "{i:?}");
        assert_eq!(wilson(0, 10, Z95).low, 0.0);
        assert!(wilson(10, 10, Z95).high <= 1.0);
        assert_eq!(
            wilson(0, 0, Z95),
            Interval {
                low: 0.0,
                high: 1.0
            }
        );
    }

    #[test]
    fn a_constant_statistic_has_no_width() {
        let boards = vec![(1.0, 4.0); 30];
        let i = bootstrap_ratio(&boards, 500, 1);
        assert_eq!((i.low, i.high), (0.25, 0.25));
    }

    /// The reason the bootstrap is over boards: when the games of a board agree,
    /// there are only as many observations as boards.
    #[test]
    fn correlated_boards_widen_the_interval() {
        // Half the boards are won four times, half never.
        let boards: Vec<(f64, f64)> = (0..100).map(|i| ((i % 2 * 4) as f64, 4.0)).collect();
        let cluster = bootstrap_ratio(&boards, 4_000, 2);
        let naive = wilson(200, 400, Z95);
        assert!(cluster.high - cluster.low > 1.7 * (naive.high - naive.low));
        assert!(cluster.low < 0.5 && 0.5 < cluster.high);
    }
}

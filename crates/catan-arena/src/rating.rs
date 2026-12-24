//! Plackett-Luce ratings from finishing orders at a table.
//!
//! Under Plackett-Luce the winner is seat `i` with probability
//! `g_i / sum g`, second place is drawn the same way from the rest, and so on.
//! Ratings are `400 log10(g)`. Fitted with Hunter's MM iteration (2004).
//!
//! Tied places (losers often finish level on points) count as every order of the
//! tied seats, each with an equal share of the game.

use catan_core::state::N_PLAYERS;

/// A finishing order, best first; each group is a tie. Entries are player
/// indices, and one player may fill several seats of a table.
pub type Ranking = Vec<Vec<usize>>;

/// Weight of each of the two virtual head-to-head results between every pair of
/// players. It keeps the rating of an unbeaten player finite.
const PRIOR: f64 = 0.5;

/// `seats` best first by victory points, equal points tied. `player[seat]`
/// names who sat where.
pub(crate) fn by_points(
    seats: impl Iterator<Item = usize>,
    vp: &[u8; N_PLAYERS],
    player: &[usize; N_PLAYERS],
) -> Ranking {
    let mut seats: Vec<usize> = seats.collect();
    seats.sort_by_key(|&s| std::cmp::Reverse(vp[s]));
    let ties = seats.chunk_by(|&a, &b| vp[a] == vp[b]);
    ties.map(|tie| {
        let mut group: Vec<usize> = tie.iter().map(|&s| player[s]).collect();
        group.sort_unstable();
        group
    })
    .collect()
}

/// The winner, then the others by victory points.
pub(crate) fn finishing_order(
    winner: u8,
    vp: &[u8; N_PLAYERS],
    player: &[usize; N_PLAYERS],
) -> Ranking {
    let winner = winner as usize;
    let mut groups = vec![vec![player[winner]]];
    groups.extend(by_points(
        (0..N_PLAYERS).filter(|&s| s != winner),
        vp,
        player,
    ));
    groups
}

/// `player`'s share of each place, ties splitting the places they cover.
pub(crate) fn placements(ranking: &Ranking, player: usize) -> [f64; N_PLAYERS] {
    let mut out = [0.0; N_PLAYERS];
    let mut place = 0;
    for group in ranking {
        let mine = group.iter().filter(|&&p| p == player).count();
        for slot in &mut out[place..place + group.len()] {
            *slot += mine as f64 / group.len() as f64;
        }
        place += group.len();
    }
    out
}

/// The finishing orders of a run, board by board, to refit the ratings on
/// resampled boards.
#[derive(Default)]
pub(crate) struct BoardRankings {
    distinct: Vec<Ranking>,
    /// Which of `distinct` each board produced.
    boards: Vec<Vec<usize>>,
}

impl BoardRankings {
    pub fn push(&mut self, rankings: impl IntoIterator<Item = Ranking>) {
        let board = rankings
            .into_iter()
            .map(|ranking| {
                let known = self.distinct.iter().position(|r| *r == ranking);
                known.unwrap_or_else(|| {
                    self.distinct.push(ranking);
                    self.distinct.len() - 1
                })
            })
            .collect();
        self.boards.push(board);
    }

    /// [`fit`] over the games of the `drawn` boards.
    pub fn fit(&self, players: usize, drawn: &[usize], anchor: usize) -> Vec<f64> {
        let mut weight = vec![0.0; self.distinct.len()];
        for &board in drawn {
            for &r in &self.boards[board] {
                weight[r] += 1.0;
            }
        }
        let games: Vec<(Ranking, f64)> = self
            .distinct
            .iter()
            .cloned()
            .zip(weight)
            .filter(|g| g.1 > 0.0)
            .collect();
        fit(players, &games, anchor)
    }
}

fn orders(groups: &[Vec<usize>]) -> Vec<Vec<usize>> {
    fn permute(rest: &mut Vec<usize>, from: usize, out: &mut Vec<Vec<usize>>) {
        if from + 1 >= rest.len() {
            out.push(rest.clone());
            return;
        }
        for i in from..rest.len() {
            rest.swap(from, i);
            permute(rest, from + 1, out);
            rest.swap(from, i);
        }
    }
    let mut all = vec![Vec::new()];
    for group in groups {
        let mut ways = Vec::new();
        permute(&mut group.clone(), 0, &mut ways);
        all = all
            .iter()
            .flat_map(|head| ways.iter().map(|tail| [&head[..], tail].concat()))
            .collect();
    }
    all
}

/// Elo ratings of `players` players, `games` given as `(ranking, weight)`, with
/// `anchor` fixed at zero.
pub fn fit(players: usize, games: &[(Ranking, f64)], anchor: usize) -> Vec<f64> {
    let mut rows: Vec<(Vec<usize>, f64)> = Vec::new();
    for (ranking, weight) in games {
        let all = orders(ranking);
        let share = weight / all.len() as f64;
        rows.extend(all.into_iter().map(|order| (order, share)));
    }
    for a in 0..players {
        for b in 0..players {
            if a != b {
                rows.push((vec![a, b], PRIOR));
            }
        }
    }

    // Times each player was picked ahead of somebody.
    let mut picks = vec![0.0; players];
    for (order, weight) in &rows {
        for &i in &order[..order.len().saturating_sub(1)] {
            picks[i] += weight;
        }
    }

    let mut g = vec![1.0; players];
    for _ in 0..10_000 {
        let mut exposure = vec![0.0; players];
        for (order, weight) in &rows {
            let mut left: f64 = order.iter().map(|&i| g[i]).sum();
            // `share` accumulates over the stages a seat is still in.
            let mut share = 0.0;
            for (place, &i) in order.iter().enumerate() {
                if place + 1 < order.len() {
                    share += weight / left;
                }
                exposure[i] += share;
                left -= g[i];
            }
        }
        let next: Vec<f64> = (0..players).map(|i| picks[i] / exposure[i]).collect();
        let scale = next[anchor];
        let mut moved: f64 = 0.0;
        for i in 0..players {
            let value = next[i] / scale;
            moved = moved.max((value / g[i] - 1.0).abs());
            g[i] = value;
        }
        if moved < 1e-10 {
            break;
        }
    }
    g.iter().map(|x| 400.0 * x.log10()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn head_to_head_recovers_elo() {
        // Three wins to one is g = 3, which is 190.8 Elo.
        let games = vec![
            (vec![vec![1], vec![0]], 3000.0),
            (vec![vec![0], vec![1]], 1000.0),
        ];
        let elo = fit(2, &games, 0);
        assert_eq!(elo[0], 0.0);
        assert!((elo[1] - 190.85).abs() < 0.2, "{elo:?}");
    }

    #[test]
    fn a_full_tie_is_no_evidence_either_way() {
        let games = vec![(vec![vec![0, 1, 1, 1]], 500.0)];
        let elo = fit(2, &games, 1);
        assert!(elo[0].abs() < 1e-6, "{elo:?}");
    }

    /// Tables drawn from the model give back the strength that drew them.
    #[test]
    fn four_seat_tables_recover_the_strengths() {
        let strength = [2.0f64, 1.0];
        let seats = [0usize, 1, 1, 1];
        let mut games = Vec::new();
        // Every order of the four seats, weighted by its exact probability.
        for order in orders(&[vec![0, 1, 2, 3]]) {
            let mut left: f64 = seats.iter().map(|&p| strength[p]).sum();
            let mut probability = 1.0;
            for &seat in &order {
                probability *= strength[seats[seat]] / left;
                left -= strength[seats[seat]];
            }
            let ranking: Ranking = order.iter().map(|&s| vec![seats[s]]).collect();
            games.push((ranking, probability * 1e6));
        }
        let elo = fit(2, &games, 1);
        assert!((elo[0] - 400.0 * 2f64.log10()).abs() < 0.1, "{elo:?}");
    }

    #[test]
    fn an_unbeaten_player_still_has_a_finite_rating() {
        let games = vec![(vec![vec![0], vec![1, 1, 1]], 100.0)];
        let elo = fit(2, &games, 1);
        assert!(elo[0] > 300.0 && elo[0] < 3000.0, "{elo:?}");
    }
}

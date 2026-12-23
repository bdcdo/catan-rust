//! What happens at the table, as a stream of events.
//!
//! [`apply_observed`] is [`rules::apply`] plus a description of what it did. It
//! is a wrapper, not a hook: `apply` is not parameterised by a sink, so the
//! playout and search paths that do not want a log pay nothing for its
//! existence.
//!
//! Events carry the **referee's** knowledge. Two fields are not public —
//! [`Event::Stole::resource`] and [`Event::DevBought::kind`] — and
//! [`Event::redacted_for`] removes them for a seat that was not entitled to see
//! them. Anything that belongs to a seat must be fed redacted events.
//!
//! Everything else is public at a real table and is derivable from public state
//! here: discards and monopoly hand-overs both move the (visible) bank or a
//! (visible) hand size.
//!
//! [`rules::apply`]: crate::rules::apply

use crate::action::*;
use crate::board::Board;
use crate::cards::*;
use crate::rules;
use crate::state::{GameState, N_PLAYERS, Phase};

/// A piece placed on the board.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Piece {
    Road,
    Settlement,
    City,
}

/// One thing that happened. Seats are absolute (`0..4`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Event {
    DiceRolled {
        seat: u8,
        roll: u8,
    },
    /// Cards received from the bank by production, including the starting hand
    /// paid by the second settlement. What was actually received, so a short
    /// bank is already accounted for.
    Produced {
        seat: u8,
        cards: [u8; N_RESOURCES],
    },
    Discarded {
        seat: u8,
        resource: u8,
    },
    RobberMoved {
        seat: u8,
        hex: u8,
    },
    /// `resource` is known to `thief` and `victim` only.
    Stole {
        thief: u8,
        victim: u8,
        resource: Option<u8>,
    },
    /// `paid` is false for setup placements and Road Building roads. `at` is an
    /// intersection for buildings and an edge for roads.
    Built {
        seat: u8,
        piece: Piece,
        at: u8,
        paid: bool,
    },
    /// `kind` is known to `seat` only.
    DevBought {
        seat: u8,
        kind: Option<u8>,
    },
    DevPlayed {
        seat: u8,
        kind: u8,
    },
    /// A Year of Plenty pick.
    TookResource {
        seat: u8,
        resource: u8,
    },
    /// `taken[q]` is how many cards seat `q` handed over.
    Monopolized {
        seat: u8,
        resource: u8,
        taken: [u8; N_PLAYERS],
    },
    MaritimeTraded {
        seat: u8,
        rate: u8,
        give: u8,
        get: u8,
    },
    TurnEnded {
        seat: u8,
    },
}

impl Event {
    /// The event as `viewer` sees it: card identities `viewer` was not shown
    /// are removed.
    #[inline]
    pub const fn redacted_for(self, viewer: u8) -> Event {
        match self {
            Event::Stole { thief, victim, .. } if viewer != thief && viewer != victim => {
                Event::Stole {
                    thief,
                    victim,
                    resource: None,
                }
            }
            Event::DevBought { seat, .. } if viewer != seat => {
                Event::DevBought { seat, kind: None }
            }
            e => e,
        }
    }
}

/// [`rules::apply`], reporting what happened to `sink`. The resulting state is
/// identical to what `apply` alone would have produced.
///
/// One action produces at most five events: a roll that pays all four seats.
///
/// [`rules::apply`]: crate::rules::apply
pub fn apply_observed(s: &mut GameState, board: &Board, a: Action, sink: &mut impl FnMut(Event)) {
    let before = *s;
    let seat = before.current;
    let p = seat as usize;

    rules::apply(s, board, a);

    let gained = |s: &GameState, q: usize| -> [u8; N_RESOURCES] {
        std::array::from_fn(|r| s.players[q].hand[r].saturating_sub(before.players[q].hand[r]))
    };
    let built = |piece, paid| Event::Built {
        seat,
        piece,
        at: a.arg(),
        paid,
    };

    match a.kind() {
        K_BUILD_SETTLEMENT => {
            sink(built(Piece::Settlement, before.phase == Phase::Main));
            let cards = gained(s, p);
            if cards != [0; N_RESOURCES] {
                sink(Event::Produced { seat, cards });
            }
        }
        K_BUILD_CITY => sink(built(Piece::City, true)),
        K_BUILD_ROAD => sink(built(Piece::Road, before.phase == Phase::Main)),
        K_MOVE_ROBBER => sink(Event::RobberMoved { seat, hex: a.arg() }),
        K_MARITIME_TRADE => {
            let (rate, give, get) = a.trade_triple();
            sink(Event::MaritimeTraded {
                seat,
                rate,
                give,
                get,
            });
        }
        K_ROLL => {
            // The dice are never stored. Read them off a copy of the generator
            // as it stood before `apply` advanced it.
            let mut probe = before;
            sink(Event::DiceRolled {
                seat,
                roll: probe.roll_dice(),
            });
            for q in 0..N_PLAYERS {
                let cards = gained(s, q);
                if cards != [0; N_RESOURCES] {
                    sink(Event::Produced {
                        seat: q as u8,
                        cards,
                    });
                }
            }
        }
        K_BUY_DEV => {
            let kind = (0..N_DEV_KINDS).find(|&k| s.players[p].devs[k] > before.players[p].devs[k]);
            sink(Event::DevBought {
                seat,
                kind: kind.map(|k| k as u8),
            });
        }
        K_PLAY_KNIGHT => sink(Event::DevPlayed { seat, kind: KNIGHT }),
        K_PLAY_ROAD_BUILDING => sink(Event::DevPlayed {
            seat,
            kind: ROAD_BUILDING,
        }),
        K_PLAY_YEAR_OF_PLENTY => sink(Event::DevPlayed {
            seat,
            kind: YEAR_OF_PLENTY,
        }),
        K_PLAY_MONOPOLY => sink(Event::DevPlayed {
            seat,
            kind: MONOPOLY,
        }),
        K_DISCARD => sink(Event::Discarded {
            seat,
            resource: a.arg(),
        }),
        K_CHOOSE_RESOURCE => {
            let resource = a.arg();
            if before.phase == Phase::Monopoly {
                let taken = std::array::from_fn(|q| {
                    if q == p {
                        0
                    } else {
                        before.players[q].hand[resource as usize]
                    }
                });
                sink(Event::Monopolized {
                    seat,
                    resource,
                    taken,
                });
            } else {
                sink(Event::TookResource { seat, resource });
            }
        }
        K_STEAL_FROM => {
            let stolen = gained(s, p).iter().position(|&n| n > 0);
            sink(Event::Stole {
                thief: seat,
                victim: a.arg(),
                resource: stolen.map(|r| r as u8),
            });
        }
        _ => {}
    }

    if s.turn != before.turn {
        sink(Event::TurnEnded {
            seat: before.owner(),
        });
    }
}

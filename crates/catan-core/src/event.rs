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
use crate::cards::{N_DEV_KINDS, N_RESOURCES};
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

/// Where [`apply_observed`] sends events. Implemented for [`EventBuf`] and for
/// any `FnMut(Event)`.
pub trait EventSink {
    fn emit(&mut self, event: Event);
}

impl<F: FnMut(Event)> EventSink for F {
    #[inline]
    fn emit(&mut self, event: Event) {
        self(event)
    }
}

/// The most events one action can produce is five (a roll that pays all four
/// seats); the rest is headroom.
pub const EVENT_BUF_CAP: usize = 8;

/// A fixed-capacity, heap-free sink for the events of **one** action. Call
/// [`clear`](EventBuf::clear) before reusing it.
#[derive(Clone, Copy, Debug)]
pub struct EventBuf {
    events: [Event; EVENT_BUF_CAP],
    len: u8,
}

impl EventBuf {
    pub const fn new() -> EventBuf {
        EventBuf {
            events: [Event::TurnEnded { seat: 0 }; EVENT_BUF_CAP],
            len: 0,
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
    }

    #[inline]
    pub fn as_slice(&self) -> &[Event] {
        &self.events[..self.len as usize]
    }
}

impl Default for EventBuf {
    fn default() -> Self {
        EventBuf::new()
    }
}

impl EventSink for EventBuf {
    #[inline]
    fn emit(&mut self, event: Event) {
        self.events[self.len as usize] = event;
        self.len += 1;
    }
}

/// [`rules::apply`], reporting what happened to `sink`. The resulting state is
/// identical to what `apply` alone would have produced.
///
/// [`rules::apply`]: crate::rules::apply
pub fn apply_observed<S: EventSink + ?Sized>(
    s: &mut GameState,
    board: &Board,
    a: Action,
    sink: &mut S,
) {
    let before = *s;
    let seat = before.current;
    let p = seat as usize;
    // The dice are never stored. Read them off a copy of the generator, which
    // `apply` is about to advance identically.
    let roll = (a.kind() == K_ROLL).then(|| {
        let mut probe = before;
        probe.roll_dice()
    });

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
            sink.emit(built(Piece::Settlement, before.phase == Phase::Main));
            let cards = gained(s, p);
            if cards != [0; N_RESOURCES] {
                sink.emit(Event::Produced { seat, cards });
            }
        }
        K_BUILD_CITY => sink.emit(built(Piece::City, true)),
        K_BUILD_ROAD => sink.emit(built(Piece::Road, before.phase == Phase::Main)),
        K_MOVE_ROBBER => sink.emit(Event::RobberMoved { seat, hex: a.arg() }),
        K_MARITIME_TRADE => {
            let (rate, give, get) = a.trade_triple();
            sink.emit(Event::MaritimeTraded {
                seat,
                rate,
                give,
                get,
            });
        }
        K_ROLL => {
            if let Some(roll) = roll {
                sink.emit(Event::DiceRolled { seat, roll });
            }
            for q in 0..N_PLAYERS {
                let cards = gained(s, q);
                if cards != [0; N_RESOURCES] {
                    sink.emit(Event::Produced {
                        seat: q as u8,
                        cards,
                    });
                }
            }
        }
        K_BUY_DEV => {
            let kind = (0..N_DEV_KINDS).find(|&k| s.players[p].devs[k] > before.players[p].devs[k]);
            sink.emit(Event::DevBought {
                seat,
                kind: kind.map(|k| k as u8),
            });
        }
        K_PLAY_KNIGHT | K_PLAY_ROAD_BUILDING | K_PLAY_YEAR_OF_PLENTY | K_PLAY_MONOPOLY => {
            let played = (0..N_DEV_KINDS)
                .find(|&k| s.players[p].devs_played[k] > before.players[p].devs_played[k]);
            if let Some(k) = played {
                sink.emit(Event::DevPlayed {
                    seat,
                    kind: k as u8,
                });
            }
        }
        K_DISCARD => sink.emit(Event::Discarded {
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
                sink.emit(Event::Monopolized {
                    seat,
                    resource,
                    taken,
                });
            } else {
                sink.emit(Event::TookResource { seat, resource });
            }
        }
        K_STEAL_FROM => {
            let stolen = gained(s, p).iter().position(|&n| n > 0);
            sink.emit(Event::Stole {
                thief: seat,
                victim: a.arg(),
                resource: stolen.map(|r| r as u8),
            });
        }
        _ => {}
    }

    if s.turn != before.turn {
        sink.emit(Event::TurnEnded {
            seat: before.owner(),
        });
    }
}

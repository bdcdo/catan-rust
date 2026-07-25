# The M3 decision model

Closes [#4]. Nine decisions about where this engine's action model may differ
from Catanatron's and where it may not, with the reasoning rather than the
verdict alone. Everything downstream at M3 and M4 depends on these: the
differential replay (#5) can only compare what the model says is comparable, and
the M4 identity gate (#9) can only pass if the tree shapes line up.

## The criterion

**Not parity.** This engine is free to differ from Catanatron in *granularity* —
how a choice is split across positions — and is not free to differ in *what is
legal*. Where their model and ours disagree about how many positions a play
takes, ours wins if it is cheaper. Where the two disagree about whether a play
exists at all, the rules of Catan decide, and neither engine gets a vote.

That split is what the rest of this document applies. It is worth stating why
the obvious alternative was rejected: full parity measured at **+3.3% of actions
and +16.2% of decisions**, which is affordable, but it would have bought
agreement with a specific version of one Python implementation rather than
agreement with the game. Two of the nine items below are places where
Catanatron is the one that deviates.

## Which Catanatron

Everything here was checked against **`bcollazo/catanatron` at `d3f4ad05`**
(15 July 2026), not against recollection. Pin it when reading: their discard
model already changed once, and #4 was written against the older one. File and
line references below are to that commit.

An adapter written against a moving target fails silently, which is the worst
way for a differential harness to fail. #5 should record the commit it exported
from and refuse to run against a different one.

---

## Part 1 — granularity: ours differs, and stays

Each of these is a lossless, deterministic mapping in both directions, so the
replay harness at #5 translates rather than approximates.

### 1. `Phase::Roll` stays a position. No auto-roll.

**Verdict: keep the roll as an action. Do not fold it into the preceding
`apply`.**

The roll is 30.8% of all actions and forced 94.0% of the time, which makes
removing it look like the largest win available. It is not:

- The elision already landed (#16). A forced position is not shown to the
  policy and not counted as a decision, and that measured at **zero** on
  throughput.
- What is left to win by folding the roll into the previous `apply` is one
  `generate`, one `counts` and one `select_with` on the cheapest position in the
  game. The dice still have to be thrown and `production::distribute` still has
  to run — those are the expensive halves and they do not go away.
- Against that, it costs the ply correspondence in item 9. The roll is a third
  of all positions, so it is the worst possible place to break it.

Measuring it properly rather than arguing about it is still worth an afternoon,
and is filed as its own follow-up. It is not on the M3 critical path.

**Not in #4, and already fixed:** #4 says auto-roll must be conditional on "no
playable knight". That was the state of the engine when #4 was written and it
was a rules bug — the rules let you play *any* one development card at any point
in your own turn, and Catanatron agrees (`models/actions.py:61-73`, with the
comment "Allow playing dev cards before and after rolling"). #16 fixed it;
`rules::dev_card_flags` now offers all four before the dice. Had auto-roll been
adopted on the knight-only condition, it would have skipped past ~9.5 positions
per game where the player has a real choice.

### 2. Robber and steal stay two positions.

**Verdict: keep `Phase::MoveRobber` and `Phase::Steal` separate.**

Catanatron fuses them: `MOVE_ROBBER` carries `(coordinate, victim)`
(`models/enums.py`), enumerated one action per victim, with no
move-here-and-decline option (`models/actions.py:222-249`). Ours is a hex, then
a victim.

The reason #4 gives — 19 × 4 = 76 does not fit the 32-bit `robber_hex` — is real
but no longer decisive, since `LegalActions` has just been widened for maritime
trade anyway and is not part of `GameState`. The reason it stays split is that
the legal *sets* are identical either way: the victims we offer in `Phase::Steal`
are exactly the ones they attach to the coordinate, and a hex with no victim
skips the phase entirely. Nothing is added or removed, only regrouped. Fusing
would cost 16 more bytes of `LegalActions` and buy nothing this side of M4,
where item 9 handles it for free.

Replay maps `MOVE_ROBBER(coord, None)` to one `K_MOVE_ROBBER`, and
`MOVE_ROBBER(coord, victim)` to `K_MOVE_ROBBER` followed by
`K_STEAL_FROM(victim)`. No ambiguity in either direction.

### 3. Monopoly and Year of Plenty keep their own positions.

**Verdict: keep `Phase::Monopoly`, `Phase::YearOfPlenty1` and
`Phase::YearOfPlenty2`.**

Catanatron fuses the pick into the card: `PLAY_MONOPOLY` carries the resource
and `PLAY_YEAR_OF_PLENTY` carries an unordered pair (`models/enums.py`). Ours
plays the card and then picks, which for Year of Plenty means two ordered picks
where they have one unordered choice.

Same argument as item 2: the reachable outcomes are identical, the grouping is
not, and the split costs 3.2 actions per game. Replay maps their pair to our two
picks in either order; the order is not observable in the resulting state.

### 4. Forced positions are not decisions.

**Verdict: keep the #16 elision.**

57.0% of positions in this engine offer exactly one action. They still cost
`generate` and `apply` — there is no way to know a position is forced without
generating it — so they are counted in `actions`, the engine-work denominator,
and not in `decisions`, the search-work denominator. Report both; hang
rules-bug detection on `actions/game`.

This is the item that conflicts with #9, and item 9 below is the resolution.

---

## Part 2 — the legal set was incomplete. Both are fixed.

These are not granularity. In both cases the engine was leaving a legal Catan
play out of the set, and in both cases it happened to be leaving it out in a way
that no test could see, because the reference filter in `proptest_rules` mirrored
the same choice.

### 5. Discard: the player picks the cards, not the engine.

**Verdict: one action per card. Implemented.**

`rules::robber::choose_discard` took `floor(n / 2)` cards off the largest stacks
and `K_DISCARD` carried no payload, so the player never made the choice the
rules give them. `K_DISCARD` now carries the resource, `generate` offers one
action per resource still held, and `GameState::discard_owed` counts the debt
down.

#4 frames this as "either we match their policy exactly, or replay diverges".
That framing no longer applies: at `d3f4ad05` Catanatron has no discard policy
to match. `DISCARD_RESOURCE` carries a resource and is chosen by the player
(`models/actions.py:281-289`, `apply_action.py:306-341`), with `discard_counts`
tracking the debt exactly as `discard_owed` now does. The comment in
`rules/robber.rs` claiming "Catanatron's own DISCARD action carries no payload
either" described a version that no longer exists.

Costs, measured over 20 000 games at seed 1:

| | before | after |
|---|---:|---:|
| actions/game | 960.7 | 1149.8 |
| decisions/game | 384.5 | 503.9 |
| turns/game | 313.3 | 348.2 |
| discard share of decisions | 5.2% | 19.1% |

**`turns/game` moving 11% is the number to explain, and it is not a rules bug.**
`choose_discard` was the engine playing a little competently on every policy's
behalf: draining the largest stack preserves hand diversity, and a random bot
needs one of each to build a settlement. Removing it makes a random bot actually
random, therefore worse, therefore slower to ten points. The engine should not
have been making that play.

It costs one byte of state. `GameState` had exactly one byte of tail padding, so
`size_of::<GameState>()` is still 304 and the M0 gate does not move. One byte
rather than the four Catanatron uses, because only one seat discards at a time
and nothing moves another seat's hand between the roll and their turn — so each
seat's count is exact when it is taken on entry.

**Known divergence, deliberately kept:** we scan seats from the turn owner, they
scan from seat index 0 (`apply_action.py:272`, `:326`). The set of cards that
leave is the same; the order the seats are asked in is not. #5 must sort by seat
before comparing, or compare only at the end of the discard phase.

### 6. Maritime trade: every rate the player holds, not just the best.

**Verdict: emit all rates. Implemented.**

Emitting only the best rate looked like dropping a dominated move. It is not
dominated, and the reason is mechanical: a trade moves the hand by
`-(rate - 1)`, so the **worse** rate is the one that sheds more cards, and the
hand limit is the only thing in the game that pays for shedding.

The smallest position where it decides something is nine cards with a 2:1 wood
port. Trading at 2:1 leaves eight, which is over the limit and owes four on the
next seven; trading at 4:1 leaves six, which owes nothing. Two cards worse on the
exchange, one whole discard better on the seven.
`golden_positions::the_worse_rate_is_not_dominated` is that position.

Nine and not eight: from eight, the 2:1 leaves seven and the 4:1 leaves five, and
seven is *at* the limit rather than over it (`owes_discard` is `> HAND_LIMIT`), so
both branches survive and the position proves nothing. The same shape with a
generic port needs ten: 3:1 leaves eight and owes four, 4:1 leaves seven and owes
nothing.

Note also that the rates a player holds are **not an interval**: a 2:1 wood port
with no generic port allows 2 and 4 and not 3.

`bank_trades` widens to `u128` (75 bits), taking `LegalActions` from 48 to 64
bytes — on the stack for one action, never inside `GameState`.
`ACTION_SPACE` goes 242 → 296, which #11 calls frozen for the M5 one-hot;
nothing is built on it yet, so this is the moment.

**This is the one place where the change moves us away from Catanatron.** They
compute the lowest rate per resource and emit only that
(`models/actions.py:319-330`), which is exactly what we used to do. Two
consequences, both for later issues to handle rather than to rediscover:

- **#9** must run its corpus with our trade set restricted to the best rate, or
  the two searches see different action sets at the same position. Their own
  pruned variant already does something similar (`tree_search_utils.py:143-157`).
- **#6** is the more subtle one. A uniform random policy over a larger trade set
  trades more often and at worse rates, so our random bot is no longer their
  random bot. Measured: the widening alone moves `turns/game` from 348.2 to
  360.2. The KS comparison must either restrict our random policy to the best
  rate or accept that it is comparing two different agents.

---

## Part 3 — where Catanatron is the one that deviates

Recorded so that a divergence found at #5 is diagnosed rather than "fixed" in
the wrong direction.

### 7. Only the turn owner can win.

Ours ends the game when the **turn owner** reaches ten
(`rules/victory.rs::check_owner_won`). Catanatron's loop checks every colour
after every action (`game.py:147`, `:201-208`), so a player pushed to ten by a
longest-road transfer on somebody else's turn wins immediately.

The official rule is that you claim victory on your turn. Ours is right. Keep
it, and expect this to show up in replay on any game where the road card moves
late.

### 8. Year of Plenty with a short bank, and Road Building with nowhere to go.

Two smaller ones in the same direction:

- Their `year_of_plenty_possibilities` (`models/actions.py:124-144`) offers
  taking a *single* card whenever a same-resource pair is undrawable — even when
  a mixed pair is available. Ours takes what the bank has, two cards when there
  are two. Ours is right.
- They only offer `PLAY_ROAD_BUILDING` when at least one edge is buildable
  (`models/actions.py:67-71`), pruning a legal but wasteful play. We offer the
  card and let the player decline it, which is the more literal reading. This is
  the one item on this list where their behaviour is arguably the better
  *engineering* and ours the better rules reading; ours stays because a search
  is entitled to evaluate a bad move.

---

## Part 4 — the convention that makes all of Part 1 safe

### 9. A Catanatron ply is one of our **actions**, not one of our decisions.

This is the item #4 does not contain, and it is the one that decides whether #9
can pass at all.

Their alpha-beta decrements `depth` once per playable-actions node, forced or
not (`players/minimax.py:121`), and chance outcomes are resolved at `depth - 1`
inside the same step. So one ply of theirs is one *action* of ours. Ours elides
forced positions from `decisions` (item 4) and splits three plays across two
positions each (items 2 and 3). Left alone, our depth-2 search would explore
strictly deeper than theirs and #9 would fail on positions where no rule
disagrees at all.

**The parity is bought in the search, not in the engine.** When #7 and #8 are
built:

- a forced position consumes depth without branching — one child, no fan-out, so
  it costs nothing;
- `(MoveRobber, Steal)`, `(PlayMonopoly, choose)` and `(YearOfPlenty1,
  YearOfPlenty2)` are single edges, with the chance node in the same place they
  put it (`players/tree_search_utils.py:84` for the stolen card);
- the identity corpus restricts maritime trades to the best rate, per item 6.

None of that touches `LegalActions` or `GameState`. It is a property of how the
search walks the engine, which is where it belongs.

**What item 5 costs item 9, and it is not free.** The three bullets above all
concern positions that are forced or that regroup into a single edge. A per-card
discard is neither. It is one ply per card under this convention, and it
branches: 2.7% of discard positions are forced, so the other 97.3% fan out over
up to five resources. A hand of fifteen therefore spends **seven branching
plies** resolving one seven — and by the measurements in
[PERF.md](../PERF.md#where-the-positions-are-now) discard is now 19.1% of all
decisions, second only to `Main`.

The consequence is concrete: a depth-2 alpha-beta that enters a discard sees
nothing but discards. The search never reaches the play the seven was about.

This is not a parity problem — Catanatron's `DISCARD_RESOURCE` is one action per
card too, so both searches drown in the same place, and #9's identity check is
unaffected. It is a *strength* problem, and it lands on #7 and #8 rather than
here. Two ways out, neither costing anything in the engine:

- treat a whole discard as one search edge, choosing the cards with a heuristic
  inside the edge (which is `choose_discard` again, but living in the search where
  a policy belongs rather than in `apply` where it does not);
- or charge the discard one ply for the whole debt rather than one per card,
  accepting that the depth accounting is then approximate for exactly this phase.

Either way it must be a decision taken deliberately at #7, not discovered when a
depth-2 search plays badly.

---

## Summary

| # | item | verdict |
|---|---|---|
| 1 | `Phase::Roll` | stays a position; no auto-roll |
| 2 | robber + steal | stays split |
| 3 | monopoly, year of plenty | stays split |
| 4 | forced positions | not decisions; `actions` is the engine denominator |
| 5 | discard | one action per card — **the engine was choosing** |
| 6 | maritime rates | all rates the player holds — **not dominated** |
| 7 | victory timing | ours; only the turn owner wins |
| 8 | year of plenty, road building | ours |
| 9 | search depth | one of their plies is one of our actions |

Items 5 and 6 are implemented. Items 1 through 4, 7 and 8 are decisions to leave
things as they are. Item 9 is a constraint on #7, #8 and #9 rather than on the
engine.

[#4]: https://github.com/bdcdo/Catan-rust/issues/4

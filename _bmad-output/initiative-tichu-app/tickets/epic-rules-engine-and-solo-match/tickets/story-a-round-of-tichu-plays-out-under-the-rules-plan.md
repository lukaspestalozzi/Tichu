---
title: 'A round of Tichu plays out under the rules'
type: feature
ticket: '1'
created: '2026-12-22'
status: built
baseline_revision: '708aee6fce4db395792e22316033659f79ec5a9b'
route: full
route_source: auto
risk: medium
review: quick
review_source: pinned
lenses_ran: [quick]
review_loop_iteration: 0
context:
  - _bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md
  - _bmad-output/initiative-tichu-app/tickets/epic-rules-engine-and-solo-match/rules-tichu.md
---

<frozen-after-approval reason="human-owned intent — do not modify unless human renegotiates">

## Intent

**Traces:** E01-REQ-01 to E01-REQ-17, INV-1, INV-5

**Problem:** No rules engine exists. Every other story and epic needs one that plays a round of Tichu correctly and rejects illegal moves.

**Approach:** A pure Dart package `tichu_engine` with an immutable game state and one function `apply(state, seat, move)`. The package also lists legal moves, gives a fallback move and builds the seat view. Rule tests and random-round property tests prove it.

## Boundaries & Constraints

**Always:** INV-1 (legal moves only), INV-5 (headless engine). AD-2: no Flutter import, no plugin, `apply` never changes a state object. AD-3: all randomness from the seed, no clock, no global state. The rules are those of `rules-tichu.md`, including its edge cases.

**Never:** Match end and the next round (ticket 1.2). Bots, table loop, simulation runner (1.2). Screens (1.3). JSON form (1.4). Text for users: the engine returns reason codes only.

## I/O & Edge-Case Matrix

| ID | Scenario | Input / State | Expected Output / Behavior | Error Handling |
|----|----------|--------------|---------------------------|----------------|
| E01-REQ-01 | Deal | New game, seed 1 | 8 cards per seat, then 14; 56 distinct cards | none |
| E01-REQ-02 | Grand Tichu late | Call after 14 cards | Rejection | reason `wrongPhase` |
| E01-REQ-03 | Exchange | Each seat names 3 cards | Each card is in the hand of its target seat | 2 equal cards: rejection |
| E01-REQ-04 | Tichu late | Call after the seat's first card | Rejection | reason `tichuTooLate` |
| E01-REQ-05 | First lead | Mah Jong moves to seat 2 in the exchange | Seat 2 is at turn | none |
| E01-REQ-06 | Combinations | Each type, with and without Phoenix | Accepted as lead | other card sets: `invalidCombination` |
| E01-REQ-07 | Too low, wrong type | Pair 9 on pair 10; straight of 6 on straight of 5 | Rejection | `tooLow`, `wrongType` |
| E01-REQ-08 | Bomb out of turn | Four of a kind from a seat not at turn, trick open | Accepted; turn goes to the seat after the bomb | non-bomb: `notYourTurn` |
| E01-REQ-09 | Wish | Wish 8; seat at turn can play an 8 and passes | Rejection | `mustFulfilWish`; no playable 8: pass accepted |
| E01-REQ-10 | Dog | Dog led; partner has cards / has finished | Partner leads / next seat with cards leads | Dog on a trick: `dogOnlyAsLead` |
| E01-REQ-11 | Phoenix | On an Ace; on the Dragon; in a bomb | Rank 14.5; rejection; rejection | `tooLow`, `invalidCombination` |
| E01-REQ-12 | Dragon trick | Dragon wins; winner names own team / other team | Rejection / that seat gets the trick | `invalidGiftTarget` |
| E01-REQ-13 | Round end | Third seat finishes; one team finishes first and second | Phase `roundEnd` | none |
| E01-REQ-14 | Score | Normal end, double victory, failed Grand Tichu | Hand-computed scores; card points sum to 100 | none |
| E01-REQ-15, INV-1 | Illegal move | 1,000 random rounds, one illegal proposal before each move | Rejection; state object unchanged | reason code |
| E01-REQ-16 | Legal moves | 1,000 random rounds that play listed moves only | Every listed move accepted; every round reaches `roundEnd` | none |
| E01-REQ-17 | Seat view | Seat 0, middle of a round | Own hand, card counts of others, no other hand card | none |

</frozen-after-approval>

## Code Map

Greenfield. No Dart code exists outside `prototypes/ble_link/` (not touched).

- `pubspec.yaml` -- new workspace root (Dart pub workspace, checked on Dart 3.14.3)
- `analysis_options.yaml` -- new, `package:lints/recommended.yaml`
- `.gitignore` -- add `.dart_tool/`
- `packages/tichu_engine/` -- new package
- `.github/workflows/ci.yml` -- new: analyze and test the packages (ticket 1.2 adds the simulation step)

## Tasks & Acceptance

**Execution:**
- [x] `pubspec.yaml`, `analysis_options.yaml`, `.gitignore`, `packages/tichu_engine/pubspec.yaml` -- workspace and package scaffold -- tests can run
- [x] `packages/tichu_engine/lib/src/card.dart` -- `Card` (id 0 to 55), suits, ranks, points, `parse` and `toString`, `fullDeck` -- base type
- [x] `packages/tichu_engine/lib/src/rng.dart` -- xorshift32 generator from a seed -- the same deal on every platform and SDK version
- [x] `packages/tichu_engine/lib/src/combination.dart` -- `classify`, `beats`, `combinationsIn(hand)` -- with `test/combination_test.dart` (REQ-06, 07, 11)
- [x] `packages/tichu_engine/lib/src/move.dart`, `game_state.dart` -- sealed `Move`, `RejectReason`, `ApplyResult`, immutable `GameState` with `copyWith` -- data types
- [x] `packages/tichu_engine/lib/src/engine.dart` -- `newGame`, `apply`, `legalMoves`, `seatsToAct`, `fallbackMove` -- with `test/round_test.dart` (matrix rows REQ-01 to 05, 08 to 10, 12 to 14)
- [x] `packages/tichu_engine/lib/src/seat_view.dart` -- `SeatView`, `viewFor` -- with `test/seat_view_test.dart` (REQ-17)
- [x] `packages/tichu_engine/test/random_rounds_test.dart` -- 1,000 random rounds, illegal proposals, state unchanged -- REQ-15, REQ-16
- [x] `.github/workflows/ci.yml` -- `dart analyze` and `dart test` on push -- INV-5 proof on Linux
- [x] `_bmad-output/.../rules-tichu.md` -- add the engine's Phoenix-in-straight choice to the edge cases -- one source for rules

**Acceptance Criteria:**
- INV-5: The package `tichu_engine` shall have no dependency on Flutter or on a plugin.
- INV-1: The function `apply` shall return a rejection and no state for every move that `legalMoves` does not list, in the random-round test.
- E01-REQ-16: WHEN `fallbackMove` is called for a seat that must act, the engine shall return a move that `apply` accepts.

## Implementation Notes

- `apply` accepts a move exactly when `legalMoves` lists it. So each reading of a card set has one form: `phoenixAs` is null for the higher reading and for a card set with one reading, and it names the Phoenix rank of the lower reading. Any other value gives `invalidCombination`. (Changed on 2026-12-22 after the check against the publisher's FAQ; before, the full house of two pairs needed `phoenixAs` for both readings.)
- `CombinationType` has the value `dog`. The Dog is not a `single`: it beats nothing and nothing beats it. The Dog card goes to the won tricks of the seat that led it (0 points).
- A wish starts after the play that holds the Mah Jong. A card of the wished rank in that same play does not end the wish.
- The state holds no undealt cards. When the fourth seat answers "Grand Tichu?", the engine deals again from (seed, round index) and takes all 14 cards.
- At `roundEnd` the field `totals` already includes the score of the round. The hand of the last seat stays in `hands`; `result` holds the points.
- `SeatView` holds no seed, because the seed gives the deal away. It also holds `seatsToAct`, `passes`, `grandTichuDecided` and `exchanged`, which every seat may see.
- `fallbackMove` throws an `ArgumentError` for a seat that is not in `seatsToAct`.
- More reason codes than the matrix names: `invalidSeat`, `alreadyDecided`, `alreadyExchanged`, `invalidExchange`, `cardNotInHand`, `tichuAlreadyCalled`, `invalidWish`, `cannotPassOnLead`.
- Card text form for tests and logs: rank `2` to `9`, `T`, `J`, `Q`, `K`, `A` and suit `j`, `s`, `p`, `r` (star); `Mah`, `Dog`, `Phx`, `Dra`.
- `Rng` mixes the seed with the MurmurHash3 finaliser before xorshift32, so the seeds 1, 2, 3 give unrelated deals. `test/rng_test.dart` and `test/round_test.dart` pin the numbers and the deal of seed 1. The same tests pass when compiled to JavaScript (`dart test -p node`).
- `.github/workflows/ci.yml` installs Flutter 3.50.4 by `git clone`, as the prototype workflow does, and uses its Dart SDK. The workflow has not run on GitHub yet.
- `test/random_rounds_test.dart`: every 20th round applies every listed move of every seat in every state; the other rounds apply a sample. The whole suite takes about 30 s.

## Plan Change Log

## Review Triage Log

Pass 1 (quick lens, 2026-12-22): 0 high, 2 medium, 3 low, 2 false, 0 maybe-false. Three forward notes carry no verdict.

| Finding | Verdict | Route | Evidence and action |
|---------|---------|-------|---------------------|
| Random-round test applies every listed move in only 50 of 1,000 rounds (E01-REQ-16) | medium | patch | True at `test/random_rounds_test.dart:40`. All 1,000 rounds are now exhaustive; the test takes 1 min 43 s and passes. |
| `SeatView.given` holds cards that are in other hands; the test leaves them out (E01-REQ-17) | medium | intent wording | A player knows the 3 cards it gave away, and OKR-3 gives bots the same knowledge as a human in the seat. One reading only. E01-REQ-17 and its check were reworded in the epic and the story; code unchanged. |
| Phoenix in a straight cannot count as the low card (edge case 10) | low | rejected | A documented engine choice that waits for Q in the rule reference. No code change until Q answers. |
| Wish in the Mah Jong play and Tichu with 8 cards are not in the rule reference | low | patch | True. Both are now in `rules-tichu.md` (section Mah Jong, section Tichu calls, edge case 8). |
| Public constructor and `copyWith` let code build a state without `apply` (AD-2) | false | rejected | Deliberate and in the Design Notes: tests build positions, and ticket 1.4 decodes a state from JSON. AD-2 binds callers by rule, not by visibility. |
| CI guard for Flutter is a grep on pubspec files; workflow has not run | low | patch | The guard stays (the package has no dependency). The first CI run is checked after the push. |
| Root `pubspec.lock` is untracked | low | patch | It is committed, so CI resolves the same versions. |
| No agent instruction file | false | rejected | Not a defect of this change. |
| Forward: a bot cannot list legal moves from a seat view | note | ticket 1.2 | Note added to entry 2 with `tickets.py note`. |
| Forward: `Card` clashes with the Material widget | note | ticket 1.3 | Note added to entry 3. |

## Design Notes

- Card id: suit cards `(rank - 2) * 4 + suit` (0 to 51); 52 Mah Jong, 53 Dog, 54 Phoenix, 55 Dragon.
- A combination stores `rank2`, twice the rank, so the Phoenix single (half a rank above the card under it) stays an integer.
- Moves: `GrandTichuDecision(call)`, `CallTichu`, `ExchangeCards([next, partner, previous])`, `PlayCards(cards, phoenixAs?, wish?)`, `Pass`, `GiveDragonTrick(toSeat)`. The wish is a parameter of the play that holds the Mah Jong, so no extra phase exists.
- Phases: `grandTichu`, `exchange`, `playing`, `dragonGift`, `roundEnd`. `roundEnd` is terminal in this ticket; 1.2 extends `apply` to deal the next round or end the match. The state already carries target points, round index and totals.
- `legalMoves` lists plays by card identity (two 7s give two straights). The wish filter uses the same list: when a listed play holds the wished rank, only such plays are legal.
- Two card sets have two readings: the full house of two pairs and the Phoenix, and the straight with no gap, a top card below the Ace and a bottom card above the 2. The higher reading is the default; `phoenixAs` selects the lower one. (Changed on 2026-12-22: before, the straight had one reading.)
- The deal uses a fresh generator from (seed, round index), so the state holds no generator.
- Public functions, all top level and exported from `lib/tichu_engine.dart`: `newGame(MatchSetup)`, `apply(state, seat, move)`, `legalMoves(state, seat)`, `seatsToAct(state)` (seats that must act: undecided seats, seats with no exchange, the seat at turn, the seat that gives the Dragon trick), `fallbackMove(state, seat)`, `viewFor(state, seat)`. `GameState` has a public const constructor and `copyWith`, so tests build positions directly.
- Optional moves (a Tichu call, a bomb out of turn) are in `legalMoves` of a seat that is not in `seatsToAct`.
- Trick end: a trick ends when every seat that holds cards, except the seat of the top play, has passed since that play. A bomb out of turn becomes the top play and resets the count.
- A Tichu call is legal for a seat with 14 cards and no call, in the phases `exchange`, `playing` and `dragonGift`. In the phase `exchange` it is legal only while no seat has given its cards; after that the reason is `tichuDuringExchange`. (Changed on 2026-12-22.)
- Fallback move: decline Grand Tichu; give the 3 lowest cards; pass when a pass is legal, else the listed play with the fewest cards and then the lowest rank, with no wish; give the Dragon trick to the next seat in play order.
- When the last trick of a round is won with the Dragon, the phase is `dragonGift` first and the round is scored after the gift. A double victory is scored at once with no gift.
- The seat view holds: own hand, own exchange cards given and received, card count of each seat, the open trick, the cards in each seat's won tricks, calls, the open wish, the seat at turn, phase, finish order, totals and the result of the round.

## Verification

Environment: run `export PATH=/opt/flutter-sdk/flutter/bin:$PATH` in every shell call; `dart pub get` at the repository root reaches pub.dev. Do not commit and do not push.

**Commands:**
- `cd packages/tichu_engine && dart analyze` -- expected: no issues
- `cd packages/tichu_engine && dart test` -- expected: all tests pass, including "1,000 random rounds"

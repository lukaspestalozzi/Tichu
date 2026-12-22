---
id: 1
type: story
title: "A round of Tichu plays out under the rules"
parent: epic-rules-engine-and-solo-match
covers: [E01-REQ-01, E01-REQ-02, E01-REQ-03, E01-REQ-04, E01-REQ-05, E01-REQ-06, E01-REQ-07, E01-REQ-08, E01-REQ-09, E01-REQ-10, E01-REQ-11, E01-REQ-12, E01-REQ-13, E01-REQ-14, E01-REQ-15, E01-REQ-16, E01-REQ-17]
okrs: []
invariants: [INV-1, INV-5]
context:
  - _bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md
  - _bmad-output/initiative-tichu-app/tickets/epic-rules-engine-and-solo-match/rules-tichu.md
after: []
refined: true
hitl: false
risk: medium
---

# A round of Tichu plays out under the rules

## Description

The rules engine runs one complete round: deal, Grand Tichu, card exchange, tricks with every combination and special card, and scoring. It rejects every illegal move and runs with no user interface.

## Requirements

- **E01-REQ-01 — Deal:** WHEN a round starts, the rules engine shall deal 8 cards and then 6 more cards to each seat from the 56 cards.
- **E01-REQ-02 — Grand Tichu:** WHEN a seat holds its first 8 cards, the rules engine shall accept one Grand Tichu call or one decline from that seat.
- **E01-REQ-03 — Card exchange:** WHEN every seat holds 14 cards, the rules engine shall move one card from each seat to each other seat.
- **E01-REQ-04 — Tichu call:** WHILE a seat has played no card in the round, the rules engine shall accept one Tichu call at the times in the rule reference.
- **E01-REQ-05 — First lead:** WHEN the card exchange ends, the rules engine shall give the first lead to the seat that holds the Mah Jong.
- **E01-REQ-06 — Combinations:** The rules engine shall accept as a lead each combination type of the rule reference.
- **E01-REQ-07 — Higher combination:** WHILE a trick is open, the rules engine shall accept from the seat at turn a pass, a higher combination or a bomb.
- **E01-REQ-08 — Bomb out of turn:** WHILE a trick is open, the rules engine shall accept a higher bomb from every seat that holds cards.
- **E01-REQ-09 — Wish:** WHILE a wish is open, the rules engine shall reject each move of the seat at turn that breaks the wish rule.
- **E01-REQ-10 — Dog:** WHEN a seat leads the Dog, the rules engine shall give the lead to the partner or to the next seat that holds cards.
- **E01-REQ-11 — Phoenix:** The rules engine shall rank and score the Phoenix as the rule reference states.
- **E01-REQ-12 — Dragon trick:** WHEN a seat wins a trick with the Dragon, the rules engine shall give the trick to the opposing seat that the winner names.
- **E01-REQ-13 — Round end:** WHEN only one seat holds cards or one team finishes first and second, the rules engine shall end the round.
- **E01-REQ-14 — Round score:** WHEN a round ends, the rules engine shall score card points, the double victory and each Tichu call as the rule reference states.
- **E01-REQ-15 — Illegal move:** IF a seat proposes an illegal move, THEN the rules engine shall return a rejection with a reason code and no new game state.
- **E01-REQ-16 — Legal moves:** The rules engine shall list the legal moves of each seat in each game state.
- **E01-REQ-17 — Seat view:** The rules engine shall build for each seat a seat view with no hand card of another seat, except its own 3 exchange cards.

## Invariants & Boundaries

- Binding invariants: `INV-1` (Legal moves only), `INV-5` (Headless engine)
- Must not change: nothing exists yet. The package imports no Flutter package and no plugin (AD-2).

## Verification

| Case / ID | Input / Condition | Expected Observable Output | Check Method |
| --- | --- | --- | --- |
| E01-REQ-01 | New round with seed 1 | Each seat holds 8 cards, then 14; the 56 cards are distinct | Unit test |
| E01-REQ-02 | Seat 1 calls Grand Tichu after 14 cards | Rejection, state unchanged | Negative test |
| E01-REQ-03 | Each seat names 3 cards | Each seat holds 14 cards; each named card is in the hand of its target seat | Unit test |
| E01-REQ-04 | Seat calls Tichu after its first card | Rejection | Negative test |
| E01-REQ-05 | Exchange moves the Mah Jong to seat 2 | Seat 2 leads | Unit test |
| E01-REQ-06 | One lead of each combination type, with and without the Phoenix | Accepted | Table-driven test |
| E01-REQ-07 | Pair of 9 on a pair of 10; straight of 6 on a straight of 5 | Rejection with reason code | Negative test |
| E01-REQ-08 | Four of a kind from a seat that is not at turn, on an open trick | Accepted; the turn goes to the seat after the bomb | Unit test |
| E01-REQ-09 | Wish for 8; the seat at turn holds an 8 that beats the trick and passes | Rejection; the same seat with no playable 8 may pass | Unit test |
| E01-REQ-10 | Dog led; partner has cards. Dog led; partner has finished | Partner leads. The next seat with cards leads | Unit test |
| E01-REQ-11 | Phoenix on an Ace; Phoenix on the Dragon; Phoenix in a bomb | Accepted with rank 14.5; rejection; rejection | Unit test |
| E01-REQ-12 | Dragon wins a trick; winner names a seat of its own team | Rejection; a seat of the other team gets the trick | Unit test |
| E01-REQ-13 | Third seat finishes; team finishes first and second | Round state is scored in both cases | Unit test |
| E01-REQ-14 | Scripted rounds: normal end, double victory, failed Grand Tichu | Scores match the hand-computed values; card points sum to 100 | Unit test |
| E01-REQ-15 | 1,000 random rounds; one illegal proposal before each move | Rejection each time; the game state object is unchanged | Property test |
| E01-REQ-16 | 1,000 random rounds that play only listed legal moves | Every listed move is accepted; every round reaches the scored state | Property test |
| E01-REQ-17 | Seat view of seat 0 in the middle of a round | Hand of seat 0, card counts of the other seats, the 3 cards that seat 0 gave away, no other hand card | Unit test |
| INV-5 | Package dependencies | `tichu_engine` has no Flutter dependency; the tests run with `dart test` on Linux | CI |

Verify: `dart test` in `packages/tichu_engine` passes, including the test that plays 1,000 random rounds to the end with 100 card points in each round.

## References

- parent — _bmad-output/initiative-tichu-app/tickets/epic-rules-engine-and-solo-match/epic-rules-engine-and-solo-match.md, section Requirements
- architecture — _bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md (AD-1, AD-2, AD-3, AD-8)
- rules — _bmad-output/initiative-tichu-app/tickets/epic-rules-engine-and-solo-match/rules-tichu.md

## Notes

- Assumption: the fallback move is a pass when a pass is legal, else the legal play with the fewest cards and the lowest rank. For a decision that is not a play, the fallback declines the call, gives the 3 lowest cards, makes no wish and gives the Dragon trick to the next seat of the other team.
- Decision: 2026-12-22. Q confirmed the 4 rules in the section "Not stated by the publisher" of the rule reference as the engine implements them.
- Decision: 2026-12-22. One check beyond the criteria: Q reads the section "Edge cases" of the rule reference.
- Decision: 2026-12-22. After the check against the publisher's rules and FAQ the engine changed in 2 points: the player may name the lower reading of a Phoenix with 2 readings, and no Tichu call is legal while the exchange is in part done.

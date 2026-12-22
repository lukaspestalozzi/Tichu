---
id: 3
type: story
title: "The search bot beats the heuristic bot in simulation"
parent: epic-bot-ladder
covers: [E02-REQ-12, E02-REQ-13, E02-REQ-14, E02-REQ-18]
okrs: [OKR-2]
invariants: [INV-1, INV-2, INV-5]
context: [_bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md, _bmad-output/initiative-tichu-app/tickets/epic-rules-engine-and-solo-match/rules-tichu.md]
after: [1]
refined: true
hitl: false
risk: high
---

# The search bot beats the heuristic bot in simulation

## Description

A bot plays out card distributions that fit its seat view, with the heuristic bot as the player in each playout, and gives the same move for the same seed and playout count. A ladder run that a person starts reports the win rate of each level against the level below.

## Requirements

- **E02-REQ-12 — Search bot:** The search bot shall choose each move by playing out card distributions that fit the seat view of its seat.
- **E02-REQ-13 — Repeatable search:** WHILE its bot specification holds a playout count, the search bot shall choose the same move for the same seat view and seed.
- **E02-REQ-14 (OKR-2) — Ladder run:** WHEN a person starts the ladder run, the CI workflow shall report the win rate of each bot level against the level below.
- **E02-REQ-18 — Search crash gate:** WHEN a commit changes a package, the CI workflow shall run simulated matches with the search bot and fail on a failed match.

## Invariants & Boundaries

- Binding invariants: `INV-1` (Legal moves only), `INV-2` (Declared bot information), `INV-5` (Headless engine)
- Must not change: the rules engine, the heuristic bot's choices, and the app. The search bot gets the id `search` and level 2; the level choice on the phone, the time budget and the second search level are stories 2 and 4.
- Must not change: a saved match of today stays readable. The bot specification gets one optional field for the playout count.
- The search bot gets the seat view of its seat and no other game data (AD-7). The cards of the other seats in a playout are dealt by the bot itself from the cards that it has not seen.
- With a playout count the bot reads no clock (AD-3). The time budget is story 4.

## Verification

| Case / ID | Input / Condition | Expected Observable Output | Check Method |
| --- | --- | --- | --- |
| E02-REQ-12 | A seat view in the phase `playing` with more than one legal move | The bot deals the unseen cards to the other seats so that each seat has its card count, and plays each candidate move to the end of the round | Unit test |
| E02-REQ-12 | A dealt distribution | Each seat holds the cards that the view shows for it: the own hand, and the cards that the seat gave in the exchange and that were not played | Unit test |
| E02-REQ-12, INV-1 | Requests in each phase and situation | A move of `legalMovesInView`; null only when the seat need not act | Unit test over recorded matches |
| E02-REQ-13 | 2 search bots with the same seed and playout count, the same seat view | The same move | Unit test |
| E02-REQ-13 | `simulate --matches 4 --team-a search:10 --team-b heuristic` twice | The same text line for line | CLI test |
| E02-REQ-18 | A push that changes a package | A CI step runs matches of the search bot against the heuristic bot and fails on a failed match | GitHub Actions |
| E02-REQ-14, OKR-2 | A person starts the ladder run | The run reports, for each pair of levels, the matches, the wins of each side and the win rate, and fails below 55 % | GitHub Actions, one real run |

Verify: The ladder run reports a win rate of at least 55 % for the search bot against the heuristic bot over 1,000 matches, and 2 runs with the same seed print the same text.

## References

- parent — _bmad-output/initiative-tichu-app/tickets/epic-bot-ladder/epic-bot-ladder.md, section Requirements
- architecture — _bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md (AD-3, AD-7)
- rules — _bmad-output/initiative-tichu-app/tickets/epic-rules-engine-and-solo-match/rules-tichu.md

## Notes

- Decision: 2026-12-22 (epic Notes). The bot specification of the search bot can hold a playout count; the simulation uses counts, the phone uses the time budget.
- Assumption: the ladder of this story has 2 pairs: heuristic against random, and search against heuristic. The pair of the 2 search levels joins the ladder in story 4, when both levels exist.
- Assumption: 1,000 matches with the search bot take hours of computing time, so the ladder run splits each pair into parts that run side by side and adds the parts up.
- Assumption: before the first card of a round is played (Grand Tichu, exchange) the search bot may answer as the heuristic bot does. A search over these choices can come later if the bot misses its band.
- Fact from story 1: the heuristic bot draws no random number. With the same bot in both teams the 2 matches of a seed are the same match.

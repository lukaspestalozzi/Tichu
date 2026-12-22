---
id: 1
type: story
title: "The heuristic bot beats the random bot in simulation"
parent: epic-bot-ladder
covers: [E02-REQ-01, E02-REQ-02, E02-REQ-03, E02-REQ-04, E02-REQ-05, E02-REQ-06]
okrs: [OKR-2]
invariants: [INV-1, INV-2, INV-5, INV-6]
context: [_bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md, _bmad-output/initiative-tichu-app/tickets/epic-rules-engine-and-solo-match/rules-tichu.md]
after: ['1.2']
refined: true
hitl: false
risk: medium
---

# The heuristic bot beats the random bot in simulation

## Description

A bot with hand-written rules plays every phase of a match, and the simulation runner compares 2 bot teams on the same deals with swapped seats. CI fails when the heuristic bot wins fewer than 55 % of 1,000 matches against the random bot.

## Requirements

- **E02-REQ-01 — Line-up:** The simulation runner shall accept one bot specification for each of the 2 teams of a run.
- **E02-REQ-02 — Seat swap:** The simulation runner shall play each match seed 2 times, with the teams in swapped seats.
- **E02-REQ-03 (OKR-2) — Win rate:** WHEN a simulation run ends, the simulation runner shall print the number of matches that each team won.
- **E02-REQ-04 — Heuristic bot:** The heuristic bot shall choose each move with hand-written rules from the seat view of its seat.
- **E02-REQ-05 — Early Tichu call:** WHILE a bot seat holds 14 cards and has played no card, the table shall accept a Tichu call from that bot.
- **E02-REQ-06 (OKR-2) — Gate for the heuristic bot:** IF the heuristic bot wins fewer than 55 % of 1,000 matches against the random bot, THEN the CI workflow shall fail.

## Invariants & Boundaries

- Binding invariants: `INV-1` (Legal moves only), `INV-2` (Declared bot information), `INV-5` (Headless engine), `INV-6` (Bot time limit)
- Must not change: the format of a run of the simulation runner with no team option (E01-REQ-25, E01-REQ-26), and the CI step of OKR-1. The matches of a seed can differ from the ones before this story, because the table asks the bots for a call before the exchange.
- Must not change: the rules engine. The heuristic bot gets the seat view of its seat and no other game data (AD-7).
- Must not change: the app. The bot gets the id `heuristic` and level 1; the level choice is story 2.

## Verification

| Case / ID | Input / Condition | Expected Observable Output | Check Method |
| --- | --- | --- | --- |
| E02-REQ-01 | `simulate --matches 20 --seed 7 --team-a heuristic --team-b random` | 20 matches run; in each match both seats of a team have the bot of that team | CLI test |
| E02-REQ-01 | `--team-a nobody` | The usage text and exit code 64 | CLI test |
| E02-REQ-02 | `--matches 20` with 2 different teams | 10 match seeds; each seed is played once with team A in seats 0 and 2 and once in seats 1 and 3 | CLI test |
| E02-REQ-02 | `--matches 21` with 2 different teams | A message that the number must be even, and exit code 64 | CLI test |
| E02-REQ-03 | The end of a run with 2 teams | One line with the wins of each team and the win rate of team A in percent | CLI test |
| E02-REQ-03 | The same command twice | The same text line for line (AD-3) | CLI test |
| E02-REQ-04 | Two heuristic bots with the same seed and the same seat views | The same moves | Unit test |
| E02-REQ-04 | Seat views of each phase: Grand Tichu, exchange, lead, answer to each combination type, open wish, Dragon gift, optional Tichu call, optional bomb | A legal move of `legalMovesInView` in each case | Unit test |
| E02-REQ-04 | 200 matches of 4 heuristic bots | 0 failed matches and 0 bot faults | Simulation test |
| E02-REQ-05 | A table with one human seat that has not given its cards; a test bot that calls Tichu at its first request with 14 cards | The call is accepted before the exchange ends | Table test |
| E02-REQ-05 | A table of 4 bots at the start of the exchange | Each bot seat gets one request for a call before any seat gives cards | Table test |
| E02-REQ-06 | `simulate --matches 1000 --seed 1 --team-a heuristic --team-b random --min-win-rate 55` | Exit code 0 at 55 % or more; exit code 1 and a message below 55 % | CLI test with a low and a high bound; GitHub Actions |

Verify: `dart run tichu_table:simulate --matches 1000 --seed 1 --team-a heuristic --team-b random` prints 0 failed matches and a win rate of the heuristic bot of at least 55 %; the CI run of the commit shows the same step as passed.

## References

- parent — _bmad-output/initiative-tichu-app/tickets/epic-bot-ladder/epic-bot-ladder.md, section Requirements
- architecture — _bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md (AD-3, AD-4, AD-7)
- rules — _bmad-output/initiative-tichu-app/tickets/epic-rules-engine-and-solo-match/rules-tichu.md, sections Tichu calls and Scoring of a round

## Notes

- Assumption: the option names `--team-a`, `--team-b` and `--min-win-rate` are a proposal. The build may choose other names and then changes the `verify` line.
- Assumption: a win rate of 55 % against random play is far below what hand-written rules reach. The build reports the measured rate; it is the baseline for the search bot of story 3.
- Assumption: the heuristic bot is the player in every playout of the search bot (story 3). So one move must cost little: aim for well under 1 ms on the build machine and report the number.
- What the rules must cover, as a floor and not as a design: decline or call Grand Tichu and Tichu from the strength of the hand; give the weakest card to each opponent and a good card to the partner; lead low and keep bombs and the Dragon; answer with the lowest play that wins, and pass when the partner holds the trick; make a wish that fits the hand; give a Dragon trick to the opponent with more cards.
- From the E01 retrospective: at a table with a human, the table asks the bots only when every human seat has given its cards (`packages/tichu_table/lib/src/table.dart`, `holdBots`). E02-REQ-05 changes this for the Tichu call.

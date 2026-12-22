---
id: 2
type: story
title: "Four random bots finish 1,000 matches with no crash"
parent: epic-rules-engine-and-solo-match
covers: [E01-REQ-18, E01-REQ-19, E01-REQ-20, E01-REQ-21, E01-REQ-22, E01-REQ-23, E01-REQ-24, E01-REQ-25, E01-REQ-26, E01-REQ-27]
okrs: [OKR-1]
invariants: [INV-1, INV-2, INV-5, INV-6]
context:
  - _bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md
  - _bmad-output/initiative-tichu-app/tickets/epic-rules-engine-and-solo-match/rules-tichu.md
after: [1]
refined: true
hitl: false
risk: low
---

# Four random bots finish 1,000 matches with no crash

## Description

The table loop runs complete matches to the target points with a random bot in each seat, and the simulation runner counts them. CI runs 1,000 matches on each change to a package.

## Requirements

- **E01-REQ-18 — Match end:** WHEN a round is scored, the rules engine shall end the match if a team has reached the target points and the totals differ.
- **E01-REQ-19 — Random bot:** The random bot shall choose one legal move of its seat with a random number generator that starts from its seed.
- **E01-REQ-20 — Declared seat view:** The table shall give the random bot the seat view of its seat and no other game data.
- **E01-REQ-21 — Bot time limit:** IF a bot gives no move within 10 s, THEN the table shall play the fallback move of the rules engine for that seat.
- **E01-REQ-22 — Illegal bot move:** IF the rules engine rejects the move of a bot, THEN the table shall play the fallback move and record a bot fault.
- **E01-REQ-23 — Simulation run:** WHEN started with a match count and a seed, the simulation runner shall run that count of bot-only matches with no user interface.
- **E01-REQ-24 (OKR-1) — Crash report:** IF a simulated match ends with an error or a bot fault, THEN the simulation runner shall print its seed and exit with an error.
- **E01-REQ-25 (OKR-1) — Match count:** WHEN a simulation run ends, the simulation runner shall print the number of finished matches and the number of failed matches.
- **E01-REQ-26 — Repeatable match:** The simulation runner shall produce the same match results for the same seed and the same bot specifications.
- **E01-REQ-27 (OKR-1) — CI gate:** WHEN a commit that changes a package reaches GitHub, the CI workflow shall run 1,000 simulated matches and fail on a failed match.

## Invariants & Boundaries

- Binding invariants: `INV-1` (Legal moves only), `INV-2` (Declared bot information), `INV-5` (Headless engine), `INV-6` (Bot time limit)
- Must not change: the public functions of the rules engine from story 1, except by an addition.

## Verification

| Case / ID | Input / Condition | Expected Observable Output | Check Method |
| --- | --- | --- | --- |
| E01-REQ-18 | Target 300; totals 310 to 250 after a round. Totals 300 to 300 | Match ends with the first team as winner. Another round starts | Unit test |
| E01-REQ-19 | Two random bots with the same seed and the same seat views | The same moves | Unit test |
| E01-REQ-20 | A bot that records its input | The input is the seat view of its seat only | Unit test |
| E01-REQ-21 | A test bot that never answers; time limit set to 50 ms in the test | The table plays the fallback move; the match goes on | Unit test with a fake clock or a short limit |
| E01-REQ-22 | A test bot that proposes an illegal move | The table plays the fallback move and records a bot fault | Unit test |
| E01-REQ-23 | `simulate --matches 20 --seed 7` | 20 matches run; no window opens; exit code 0 | CLI |
| E01-REQ-24 | A test bot that throws an error in match 3 | The runner prints the seed of match 3 and exits with a code other than 0 | CLI test |
| E01-REQ-25 | `simulate --matches 1000 --seed 1` | Prints 1,000 finished and 0 failed matches | CLI |
| E01-REQ-26 | The same command twice | The same results line for line | CLI test |
| E01-REQ-27 | A push that changes a file under `packages/` | The CI run shows the simulation step with 1,000 matches as passed | GitHub Actions |

Verify: `dart run tichu_table:simulate --matches 1000 --seed 1` prints 1,000 finished and 0 failed matches and exits with code 0; the CI run of the commit shows the same step as passed.

## References

- parent — _bmad-output/initiative-tichu-app/tickets/epic-rules-engine-and-solo-match/epic-rules-engine-and-solo-match.md, section Requirements
- architecture — _bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md (AD-3, AD-4, AD-7)
- rules — _bmad-output/initiative-tichu-app/tickets/epic-rules-engine-and-solo-match/rules-tichu.md, section End of a match

## Notes

- Assumption: 1,000 matches finish within 5 minutes in CI. If not, the build moves the gate to a nightly run and records a `Decision:` line in the epic.
- From the build of 1.1: legalMoves takes a full GameState. A bot gets only its seat view (AD-7), so 1.2 must give the bot its legal moves, either as a list from the table or through a function on the seat view. The exchange phase lists 2,184 moves per seat; do not copy that list per bot call.

---
type: initiative
title: Tichu mobile app
okrs: [OKR-1, OKR-2, OKR-3, OKR-4, OKR-5, OKR-6]
sources:
  - _bmad-output/initiative-tichu-app/prd-tichu-app/prd-tichu-app.md
companions:
  - _bmad-output/initiative-tichu-app/prd-tichu-app/prd-tichu-app.md
  - _bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md
risk: medium
---

# Tichu mobile app

## Description

A new app for Android phones and iPhones. A person plays Tichu with and against bots. Players at the same place play one match over Bluetooth with no central server. The users are Q and friends. The [PRD](prd-tichu-app/prd-tichu-app.md) holds the full text.

## Outcome

Q and friends play complete Tichu matches on their phones, alone against bots or together at a Bluetooth table.

## OKRs

| ID | Measure | Baseline | Passable | Good | Excellent | How Measured | Owning Children |
| --- | --- | --- | --- | --- | --- | --- | --- |
| OKR-1 | Simulated bot-only matches in a row with no crash | none | 1,000 | 10,000 | 100,000 | Headless simulation run in CI, read at each release | E01 |
| OKR-2 | Match win rate of each difficulty level against the level below, over 1,000 simulated matches | none | 55 % | 65 % | 75 % | Headless simulation, read when a bot changes | E02 |
| OKR-3 | Matches the strongest bot pair wins against Q and a human partner | none | 4 of 10 | 6 of 10 | 8 of 10 | Q counts 10 matches by hand | E02 |
| OKR-4 | Longest time a bot takes for one move on a phone | none | 10 s | 5 s | 2 s | Bot report in the app, in the release build | E02 |
| OKR-5 | Matches with 4 phones (iPhone and Android mixed) that finish with no unrecovered drop | none | 3 of 5 | 5 of 5 | 10 of 10 | Q counts test matches with friends | E03 |
| OKR-6 | Time from "create game" until 4 players are seated | none | 60 s | 30 s | 15 s | Stopwatch during the same test matches | E03 |

## Capabilities

| ID | Capability / Workstream | Owning Children | OKRs Moved |
| --- | --- | --- | --- |
| CAP-1 | Rule-correct match: run a complete Tichu match under the standard rules to the target points | E01 | OKR-1 |
| CAP-2 | Solo play: play a match on one phone with bots in the other 3 seats; save and resume | E01, E05 | OKR-1 |
| CAP-3 | Simulation: run bot-only matches with no user interface and report the results | E01, E02 | OKR-1, OKR-2 |
| CAP-4 | Graded bots: bots of different strength that state what they can see | E01, E02 | OKR-2, OKR-3, OKR-4 |
| CAP-5 | Bluetooth table: create a table, join it, seat humans and bots, play a match | E03 | OKR-5, OKR-6 |
| CAP-6 | Drop and rejoin: a bot holds the seat of a dropped player until the player rejoins | E03 | OKR-5 |
| CAP-7 | Settings and languages: target points, bot choice, English and German | E04, E05 | none |

## Invariants

- **INV-1 — Legal moves only:** The rules engine shall reject every move that violates the Tichu rules, from a human or from a bot.
- **INV-2 — Declared bot information:** The app shall show to the players which information each bot can access.
- **INV-3 — No server:** The app shall run a complete match with no internet connection.
- **INV-4 — One game state:** All phones at a Bluetooth table shall show the same game state after each move.
- **INV-5 — Headless engine:** The rules engine and the bots shall run with no user interface.
- **INV-6 — Bot time limit:** IF a bot exceeds the Passable band of bot move time (OKR-4), THEN the app shall play a legal fallback move for the bot.
- **INV-7 — Two languages:** The app shall show every user-visible text in English and in German.

## Done when

- A player finishes a solo match against 3 bots on an Android phone and on an iPhone.
- The simulation runs 1,000 bot-only matches in a row with no crash (OKR-1 Passable).
- Each bot level beats the level below in at least 55 % of 1,000 simulated matches (OKR-2 Passable).
- 4 phones, iPhone and Android mixed, finish 3 of 5 Bluetooth matches with no unrecovered drop (OKR-5 Passable).
- A dropped player rejoins a Bluetooth match and takes the seat back from the bot.
- A player changes the language and the target points, and the next match uses them.

## Boundaries

- Non-goal: a central server.
- Non-goal: protection against a tampered app.
- Non-goal in v1: unfair bots, a match that survives the loss of the host, a phone as stand-in in a game with real cards, statistics, tutorial, public store release.

## References

- prd — _bmad-output/initiative-tichu-app/prd-tichu-app/prd-tichu-app.md, sections OKRs, Invariants, Capabilities Matrix, Epic map
- architecture — _bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md, section Invariants and decisions (AD-1 to AD-9)

## Notes

- Decision: 2026-12-22. The four epics come verbatim from the Epic map of the PRD, which Q agreed on 2026-12-12.
- Decision: 2026-12-23. A fifth epic, E05 (UI and UX overhaul), from Q's feedback of that day. It takes the look of the app from E04.
- Decision: 2026-12-22. Q said to assume that the BLE prototype works and to continue. The device tests have not run.
- Parked: the tech evaluation (`tech-evaluation-stack-and-link/`) keeps `status: draft` until the device tests of the BLE prototype have run. It is not a companion.
- Assumption: the architecture spine was written without Q's review. Q can change AD-4, AD-5 and the convention on app state.

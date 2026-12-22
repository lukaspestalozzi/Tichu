---
type: epic
title: "E02: Bot ladder"
parent: initiative-tichu-app
covers: [CAP-3, CAP-4]
okrs: [OKR-2, OKR-3, OKR-4]
invariants: [INV-1, INV-2, INV-5, INV-6]
sources:
  - _bmad-output/initiative-tichu-app/initiative-tichu-app.md
companions:
  - _bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md
after: []
refined: false
risk: medium
---

# E02: Bot ladder

## Description

Stronger bots, the difficulty levels and the simulation runs that compare them. The epic builds on the bot interface, the random bot and the simulation runner of E01. Bot strength is a goal of its own: Q wants to find out how strong a Tichu bot the project can create.

## Outcome

A player chooses between bots of different strength, and the strongest bot pair is a real opponent for Q and a human partner.

## OKRs

| ID | Measure | Baseline | Passable | Good | Excellent | How Measured | Owning Stories |
| --- | --- | --- | --- | --- | --- | --- | --- |
| OKR-2 | Match win rate of each difficulty level against the level below (lowest level against random legal play), over 1,000 simulated matches | none | 55 % | 65 % | 75 % | Headless simulation, read when a bot changes | not sliced |
| OKR-3 | Matches the strongest bot pair wins against Q and a human partner; the bots see only what a human in the same seat sees | none | 4 of 10 | 6 of 10 | 8 of 10 | Q counts 10 matches by hand | not sliced |
| OKR-4 | Longest time a bot takes for one move on a phone | none | 10 s | 5 s | 2 s | Timing log in a debug build | not sliced |

## Invariants

- **INV-1 — Legal moves only:** The rules engine shall reject every move that violates the Tichu rules, from a human or from a bot.
- **INV-2 — Declared bot information:** The app shall show to the players which information each bot can access.
- **INV-5 — Headless engine:** The rules engine and the bots shall run with no user interface.
- **INV-6 — Bot time limit:** IF a bot exceeds the Passable band of bot move time (OKR-4), THEN the app shall play a legal fallback move for the bot.

## Done when

- Each bot level beats the level below in at least 55 % of 1,000 simulated matches (OKR-2 Passable).
- The strongest bot pair wins at least 4 of 10 matches against Q and a human partner (OKR-3 Passable).
- No bot move on a phone takes longer than 10 s (OKR-4 Passable).
- The app shows the declared information of each bot level.

## Boundaries

- Non-goal: unfair bots (PRD scope "Later").
- Touch point: rules engine, table loop and simulation runner — used and extended; owner: epic-rules-engine-and-solo-match.
- Touch point: bot choice in the settings — owner: epic-app-shell.

## References

- parent — _bmad-output/initiative-tichu-app/initiative-tichu-app.md, section Capabilities
- prd — _bmad-output/initiative-tichu-app/prd-tichu-app/prd-tichu-app.md, section Epic map (E02)
- architecture — _bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md (AD-3, AD-4, AD-7)

## Notes

- Open question: the number of difficulty levels (PRD OQ-3). Owner: Q, before E02 ends.
- Open question: bot algorithms, time budget, and whether a trained model is used. Owner: the E02 design.

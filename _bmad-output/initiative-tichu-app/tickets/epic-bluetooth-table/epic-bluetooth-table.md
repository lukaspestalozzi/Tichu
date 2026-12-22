---
type: epic
title: "E03: Bluetooth table"
parent: initiative-tichu-app
covers: [CAP-5, CAP-6]
okrs: [OKR-5, OKR-6]
invariants: [INV-1, INV-2, INV-3, INV-4, INV-6, INV-7]
sources:
  - _bmad-output/initiative-tichu-app/initiative-tichu-app.md
companions:
  - _bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md
after: []
refined: false
risk: high
---

# E03: Bluetooth table

## Description

One match on 4 phones, iPhone and Android mixed, with bots in empty seats. The host creates a table, players nearby join over Bluetooth, and the host assigns seats and teams. A bot takes the seat of a player who drops, and the player can rejoin. In v1 the match ends when the host drops.

## Outcome

Q and friends play one Tichu match together on their own phones with no server and no Wi-Fi.

## OKRs

| ID | Measure | Baseline | Passable | Good | Excellent | How Measured | Owning Stories |
| --- | --- | --- | --- | --- | --- | --- | --- |
| OKR-5 | Matches with 4 phones (iPhone and Android mixed) that finish with no unrecovered drop | none | 3 of 5 | 5 of 5 | 10 of 10 | Q counts test matches with friends | not sliced |
| OKR-6 | Time from "create game" until 4 players are seated | none | 60 s | 30 s | 15 s | Stopwatch during the same test matches | not sliced |

## Invariants

- **INV-1 — Legal moves only:** The rules engine shall reject every move that violates the Tichu rules, from a human or from a bot.
- **INV-2 — Declared bot information:** The app shall show to the players which information each bot can access.
- **INV-3 — No server:** The app shall run a complete match with no internet connection.
- **INV-4 — One game state:** All phones at a Bluetooth table shall show the same game state after each move.
- **INV-6 — Bot time limit:** IF a bot exceeds the Passable band of bot move time (OKR-4), THEN the app shall play a legal fallback move for the bot.
- **INV-7 — Two languages:** The app shall show every user-visible text in English and in German.

## Done when

- 4 phones, iPhone and Android mixed, finish 3 of 5 matches with no unrecovered drop (OKR-5 Passable).
- 4 players are seated within 60 s after "create game" (OKR-6 Passable).
- A dropped player rejoins and takes the seat back from the bot.
- All multi-phone logic except the BLE transport passes in CI with the in-memory link.

## Boundaries

- Non-goal in v1: a match that survives the loss of the host.
- Touch point: rules engine, table loop, game session and game screen — used; owner: epic-rules-engine-and-solo-match.

## References

- parent — _bmad-output/initiative-tichu-app/initiative-tichu-app.md, section Capabilities
- prd — _bmad-output/initiative-tichu-app/prd-tichu-app/prd-tichu-app.md, section Epic map (E03)
- architecture — _bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md (AD-4, AD-5, AD-6, AD-8, AD-9)
- prototype — prototypes/ble_link/README.md, section tests T1 to T6

## Notes

- Assumption: the BLE star works between iPhone and Android. The device tests H1 to H6 of the prototype have not run. They run before this epic is refined.
- Open question: paid Apple Developer Program (PRD OQ-5). Owner: Q, before friends with iPhones test this epic.

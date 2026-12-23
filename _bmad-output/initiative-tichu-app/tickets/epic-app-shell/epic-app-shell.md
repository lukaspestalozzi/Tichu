---
type: epic
title: "E04: App shell"
parent: initiative-tichu-app
covers: [CAP-7]
okrs: []
invariants: [INV-2, INV-7]
sources:
  - _bmad-output/initiative-tichu-app/initiative-tichu-app.md
companions:
  - _bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md
after: []
refined: false
risk: low
---

# E04: App shell

## Description

The settings and the two languages. The epic builds on the screens of E01 and E03, in the look of E05.

## Outcome

A player sets target points, bot choice and language in one place.

## Invariants

- **INV-2 — Declared bot information:** The app shall show to the players which information each bot can access.
- **INV-7 — Two languages:** The app shall show every user-visible text in English and in German.

## Done when

- A player changes the language and the target points, and the next match uses them.
- A player chooses the bot level for a solo match.
- No screen shows a text that exists in only one language.

## Boundaries

- Non-goal: statistics, match history, tutorial, hints.
- Touch point: solo screens and match setup — owner: epic-rules-engine-and-solo-match.
- Touch point: table screens — owner: epic-bluetooth-table.
- Touch point: the look of the app and the card faces — used; owner: epic-ui-overhaul.

## References

- parent — _bmad-output/initiative-tichu-app/initiative-tichu-app.md, section Capabilities
- prd — _bmad-output/initiative-tichu-app/prd-tichu-app/prd-tichu-app.md, section Epic map (E04)
- architecture — _bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md, section Consistency conventions

## Notes

- Decision: 2026-12-23. The look of the app and the card faces moved to epic-ui-overhaul (E05), which Q asked for on that day.
- Decision: 2026-12-22. Q: the settings screen of this epic gets the switch for the memory helper of the match screen (finished tricks and played cards, E01-REQ-43). Until the settings screen exists, the memory helper is always on.

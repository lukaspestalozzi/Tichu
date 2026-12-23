---
id: 7
type: story
title: "The player sorts the hand"
parent: epic-ui-overhaul
covers: [E05-REQ-45]
okrs: []
invariants: [INV-1]
context: [_bmad-output/initiative-tichu-app/tickets/epic-ui-overhaul/design/DESIGN.md, _bmad-output/initiative-tichu-app/tickets/epic-ui-overhaul/design/EXPERIENCE.md]
after: [2]
refined: true
hitl: true
risk: low
---

# The player sorts the hand

## Description

The player draws a hand card along the row to another place, and it stays there until the round ends. A hand that the player does not touch is sorted as before.

## Requirements

- **E05-REQ-45 — Own order of the hand:** WHEN the player moves a hand card to another place, the app shall keep it there until the round ends.

## Invariants & Boundaries

- Binding invariants: `INV-1` (the order is only on the screen; the engine does not know it)
- Must not change: a tap selects a card, the dimmed cards, the selection of the other cards of a play, the names of the givers.
- Out of scope: the order in a saved match. After "Continue" the hand is sorted again.

## Verification

| Case / ID | Input / Condition | Expected Observable Output | Check Method |
| --- | --- | --- | --- |
| E05-REQ-45 | A card moved, then a play | The other cards close up, the order stays | Widget test |
| E05-REQ-45 | A card under the finger | It lies on the others, and they make room | Widget test, rendered image |
| E05-REQ-45 | New cards from the deal or the exchange | Each one goes behind the next weaker card | Widget test |
| E05-REQ-45 | The next round | A sorted hand | Widget test |

Verify: Q moves a card on the phone and finds it at the same place after a few tricks.

## References

- parent — _bmad-output/initiative-tichu-app/tickets/epic-ui-overhaul/epic-ui-overhaul.md, sections Requirements and Notes
- design — design/EXPERIENCE.md in the epic folder, section The hand

---
id: 4
type: story
title: "Cards move and the phone vibrates at the player's turn"
parent: epic-ui-overhaul
covers: [E05-REQ-35, E05-REQ-36, E05-REQ-37, E05-REQ-38]
okrs: []
invariants: [INV-1]
context: [_bmad-output/initiative-tichu-app/tickets/epic-ui-overhaul/design/DESIGN.md, _bmad-output/initiative-tichu-app/tickets/epic-ui-overhaul/design/EXPERIENCE.md]
after: [2]
refined: true
hitl: true
risk: medium
---

# Cards move and the phone vibrates at the player's turn

## Description

Cards move from the seat to the middle and from there to the seat that takes the trick. A finished trick lies still for a moment. The phone vibrates when the turn comes to the player.

## Requirements

- **E05-REQ-35 — Plays that move:** WHEN a seat plays, the app shall move the cards from the seat to the middle and the beaten play back to its player.
- **E05-REQ-36 — Trick that stays:** WHEN a trick ends, the app shall keep its cards on the table for 1 s or until the next play and then move them to the seat that takes the trick.
- **E05-REQ-37 — Less motion:** WHILE the phone asks for less motion, the app shall change the place of the cards with no movement.
- **E05-REQ-38 — Vibration:** WHEN the turn comes to the player, the app shall let the phone vibrate one time.

## Invariants & Boundaries

- Binding invariants: `INV-1` (Rules stay in the engine)
- Must not change: the engine, the bots, the pace of the bots, the permissions of the app.
- The movement never holds the match back: the player can play while cards move. No sound, no new package.

## Verification

| Case / ID | Input / Condition | Expected Observable Output | Check Method |
| --- | --- | --- | --- |
| E05-REQ-35 | A seat plays; the player plays | The cards start at the seat, or in the hand, and lie in the middle after 250 ms; the beaten play goes toward its player | Widget test, film |
| E05-REQ-36 | A trick ends | It lies still for 1 s, is at the seat 300 ms later, and only then counts there as won | Widget test, film |
| E05-REQ-36 | The next play comes earlier | The old trick leaves at once, the new play is on the table | Widget test |
| E05-REQ-36 | The trick ends the round | The result shows after the trick has gone | Widget test |
| E05-REQ-37 | The phone asks for less motion | No card between two places; the trick still lies there for 1 s | Widget test |
| E05-REQ-38 | The turn comes to the player; a second view in the same turn | One vibration | Widget test |

Verify: Q plays a match on the phone and sees who played and who took each trick from the movement alone.

## References

- parent — _bmad-output/initiative-tichu-app/tickets/epic-ui-overhaul/epic-ui-overhaul.md, sections Requirements and Notes
- design — design/EXPERIENCE.md in the epic folder, section Motion

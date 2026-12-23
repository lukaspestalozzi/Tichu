---
id: 2
type: story
title: "The match screen shows the whole trick"
parent: epic-ui-overhaul
covers: [E05-REQ-25, E05-REQ-26, E05-REQ-27, E05-REQ-28, E05-REQ-29, E05-REQ-30]
okrs: []
invariants: [INV-1, INV-2, INV-7]
context: [_bmad-output/initiative-tichu-app/tickets/epic-ui-overhaul/design/DESIGN.md, _bmad-output/initiative-tichu-app/tickets/epic-ui-overhaul/design/EXPERIENCE.md]
after: [1]
refined: true
hitl: true
risk: medium
---

# The match screen shows the whole trick

## Description

Every play of the open trick lies in one pile, the beaten ones on the side of their player and the play to beat on top. Seats, points and buttons have fixed places on the wood, and the exchange cards lie in front of their receivers.

## Requirements

- **E05-REQ-25 — Whole trick:** WHILE a trick is open, the app shall show every play of the trick on the side of its player, with the highest play on top in the middle.
- **E05-REQ-26 — Seats:** The app shall show for each other seat its name, its number of cards, its call, its state in the trick and its won tricks.
- **E05-REQ-27 — Fixed places:** The app shall show each button of the match screen at one fixed place.
- **E05-REQ-28 — Points in the trick:** WHILE a trick is open, the app shall show the card points in the trick.
- **E05-REQ-29 — Bot information on a tap:** WHEN the player taps the name of a bot seat, the app shall show the level of the bot and the information that the bot can access.
- **E05-REQ-30 — Exchange on the table:** WHILE the player chooses the exchange cards, the app shall show each chosen card in front of the seat that gets it.

## Invariants & Boundaries

- Binding invariants: `INV-1` (Rules stay in the engine), `INV-2` (Bots say what they see), `INV-7` (Two languages)
- Must not change: the engine, the bots, the table; which cards are dark; the automatic selection; when a move is offered.
- No movement yet (story 4). The questions for the wish and the Phoenix, and the calls, get their sheets and moments in story 3. The tricks and the results stay as they are until story 5, and "Leave" stands where the menu comes in story 6.

## Verification

| Case / ID | Input / Condition | Expected Observable Output | Check Method |
| --- | --- | --- | --- |
| E05-REQ-25 | Thousands of random tricks of every size on 5 screen sizes | Each play on the side of its player, no rank hidden, nothing outside the room for the pile | Test of the layout |
| E05-REQ-25 | Seat 1 plays twice in a trick | Both plays show, the last one on top | Widget test |
| E05-REQ-26 | Calls, passes, finished seats, won tricks | Each fact stands at its seat | Widget test, rendered image |
| E05-REQ-27 | The fullest table, both languages, 3 phone sizes | No text, button or card lies on another | Widget test |
| E05-REQ-28 | A trick with a pair of 5 and a pair of kings | "30 points" | Widget test |
| E05-REQ-29 | A tap on a bot seat | Its level and what it may know; a tap anywhere closes the sheet | Widget test |
| E05-REQ-30 | Two cards chosen for the exchange | Each lies in front of its receiver; a tap takes it back | Widget test, rendered image |

Verify: Q plays a match on the phone and can name each play of the current trick from the screen.

## References

- parent — _bmad-output/initiative-tichu-app/tickets/epic-ui-overhaul/epic-ui-overhaul.md, sections Requirements and Notes
- design — design/EXPERIENCE.md in the epic folder, sections The table, The trick and The hand

## Notes

- Decision: 2026-12-23. E05-REQ-30 moved here from story 3: the new table has no room for the old panel of the exchange.

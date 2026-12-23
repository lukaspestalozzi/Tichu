---
id: 3
type: story
title: "Questions and big moments happen on the table"
parent: epic-ui-overhaul
covers: [E05-REQ-31, E05-REQ-32, E05-REQ-33, E05-REQ-34]
okrs: []
invariants: [INV-1, INV-7]
context: [_bmad-output/initiative-tichu-app/tickets/epic-ui-overhaul/design/DESIGN.md, _bmad-output/initiative-tichu-app/tickets/epic-ui-overhaul/design/EXPERIENCE.md]
after: [2]
refined: true
hitl: true
risk: low
---

# Questions and big moments happen on the table

## Description

The questions are paper sheets, a Tichu call asks first, the first turn says who leads and why, and a call or a bomb is a big moment.

## Requirements

- **E05-REQ-31 — Confirmed Tichu call:** WHEN the player taps "Tichu" or "Grand Tichu", the app shall ask for a confirmation before it sends the call.
- **E05-REQ-32 — Tichu moment:** WHEN a seat calls Tichu or Grand Tichu, the app shall show the call in large letters with the name of the seat.
- **E05-REQ-33 — Bomb moment:** WHEN a seat plays a bomb, the app shall show the word "Bomb" in large letters close to the seat that plays it.
- **E05-REQ-34 — Questions on paper:** The app shall show the wish, the Phoenix question and the Tichu question on a paper sheet of the approved design.

## Invariants & Boundaries

- Binding invariants: `INV-1` (Rules stay in the engine), `INV-7` (Two languages)
- Must not change: the engine, the bots, the table; which moves are offered.
- A moment waits for no tap and blocks none. Nothing moves yet (story 4). No sound.

## Verification

| Case / ID | Input / Condition | Expected Observable Output | Check Method |
| --- | --- | --- | --- |
| E05-REQ-31 | A tap on "Tichu" and on "Grand Tichu" | A sheet with the points to win or lose; only the yes sends the call | Widget test |
| E05-REQ-32 | Two seats call at once | One word after the other, 1.5 s each, with the name of the seat | Widget test |
| E05-REQ-32 | A match resumes with a call | No moment | Widget test |
| E05-REQ-33 | A bomb of each seat | "Bomb" is nearer to that player than to any other, and covers no card of the bomb | Widget test, rendered image |
| E05-REQ-34 | Wish, Phoenix, Tichu | White sheets with the title in Reggae One | Rendered image |
| First turn | The first card is not on the table yet | "You hold the 1, so you lead" or the name of the seat | Widget test |

Verify: Q plays a round on the phone, calls Tichu, and sees the word "Bomb" next to the player who plays a bomb.

## References

- parent — _bmad-output/initiative-tichu-app/tickets/epic-ui-overhaul/epic-ui-overhaul.md, sections Requirements and Notes
- design — design/EXPERIENCE.md in the epic folder, sections Screens and Moments

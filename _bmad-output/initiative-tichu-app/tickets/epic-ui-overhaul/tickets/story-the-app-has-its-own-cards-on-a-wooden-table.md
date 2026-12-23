---
id: 1
type: story
title: "The app has its own cards on a wooden table"
parent: epic-ui-overhaul
covers: [E05-REQ-21, E05-REQ-22, E05-REQ-23, E05-REQ-24]
okrs: []
invariants: [INV-3, INV-7]
context: [_bmad-output/initiative-tichu-app/tickets/epic-ui-overhaul/design/DESIGN.md, _bmad-output/initiative-tichu-app/tickets/epic-ui-overhaul/design/EXPERIENCE.md]
after: []
refined: true
hitl: true
risk: low
---

# The app has its own cards on a wooden table

## Description

Each card has its own picture in the approved design, and every screen lies on the walnut table with the colours and the fonts of the design. The places of things on the screens stay as they are; the next stories move them.

## Requirements

- **E05-REQ-21 — Card pictures:** The app shall draw each of the 56 cards and the card back with its own art in the approved design.
- **E05-REQ-22 — One look:** The app shall use only the colours and the fonts of the approved design on every screen.
- **E05-REQ-23 — Fonts in the app:** The app shall contain its fonts and their licence texts and load no font from the internet.
- **E05-REQ-24 — Landscape:** The app shall show its screens in landscape only.

## Invariants & Boundaries

- Binding invariants: `INV-3` (No server), `INV-7` (Two languages)
- Must not change: the controller, the table and the engine; what a tap does; the dark cards, the giver names and the automatic selection.
- The trick, the seats and the buttons get their new places in story 2, the home screen and the choice of the bots in story 6.

## Verification

| Case / ID | Input / Condition | Expected Observable Output | Check Method |
| --- | --- | --- | --- |
| E05-REQ-21 | Each of the 56 cards and the back | A face of its own; jack, queen and king have a figure, the 4 special cards a picture; the letters are J, Q, K, A in English and B, D, K, A in German | Widget test, rendered image |
| E05-REQ-21 | A 10 under the next card in a full hand | Both digits are in view | Widget test |
| E05-REQ-22 | Home, choice of the bots, match, result, in English and German, 800 x 360 and 568 x 320 | The wooden table behind each screen, text on it readable, no colour from outside the design | Rendered images |
| E05-REQ-23 | The licence page data of the app | The licences of both fonts are in it | Test |
| E05-REQ-24 | The start of the app | Both landscape directions, no upright one | Test of the platform projects |

Verify: Q looks at rendered images of all 56 cards and of each screen, in English and in German.

## References

- parent — _bmad-output/initiative-tichu-app/tickets/epic-ui-overhaul/epic-ui-overhaul.md, sections Requirements and Notes
- design — design/DESIGN.md in the epic folder, sections Colours, Type and Cards

## Notes

- Decision: 2026-12-23. The card art is data in Dart, written by a script from the drawings of the design round, and drawn by a small painter. An SVG package would load each card a moment late and add a dependency for the few path commands that the drawings use.

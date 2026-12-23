---
id: 6
type: story
title: "Home, the choice of the bots and the reports have the new look"
parent: epic-ui-overhaul
covers: [E05-REQ-44]
okrs: []
invariants: [INV-2, INV-7]
context: [_bmad-output/initiative-tichu-app/tickets/epic-ui-overhaul/design/DESIGN.md, _bmad-output/initiative-tichu-app/tickets/epic-ui-overhaul/design/EXPERIENCE.md]
after: [1]
refined: true
hitl: true
risk: low
---

# Home, the choice of the bots and the reports have the new look

## Description

The home screen shows the special cards and says where the saved match stands. The bots are chosen in one table on paper: the levels are rows, the seats are columns. The bot report is a paper sheet with a cross.

## Requirements

- **E05-REQ-44 — Home and new match:** The app shall show the home screen and the choice of the bots in the approved design.

## Invariants & Boundaries

- Binding invariants: `INV-2` (the screen still says what the bots may see), `INV-7` (two languages)
- Must not change: what the app starts and remembers, the choices for limits and target points, the numbers of the bot report.
- The menu of the match came with story 5.

## Verification

| Case / ID | Input / Condition | Expected Observable Output | Check Method |
| --- | --- | --- | --- |
| E05-REQ-44 | No saved match, a saved match, one that the app cannot read | One main button; round and points under "Continue"; the message | Widget test, rendered image |
| E05-REQ-44 | 2 and 4 levels, 568 x 320 and 800 x 360, English and German | The whole table with no scrolling, each choice in reach | Widget test, rendered image |
| E05-REQ-44 | A menu of the target points or of a limit | The present value has a tick | Widget test |
| E05-REQ-44 | The bot report after "Continue" | All values with no scrolling, the cross closes it | Widget test, rendered image |

Verify: Q looks at rendered images of these screens in English and in German, on a small and on a large phone.

## References

- parent — _bmad-output/initiative-tichu-app/tickets/epic-ui-overhaul/epic-ui-overhaul.md, sections Requirements and Notes
- design — design/EXPERIENCE.md in the epic folder, section Screens; pictures 1-start and 6-results

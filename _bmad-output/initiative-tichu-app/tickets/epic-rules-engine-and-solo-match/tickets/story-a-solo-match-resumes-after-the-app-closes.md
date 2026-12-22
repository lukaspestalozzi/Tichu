---
id: 4
type: story
title: "A solo match resumes after the app closes"
parent: epic-rules-engine-and-solo-match
covers: [E01-REQ-37, E01-REQ-38, E01-REQ-39, E01-REQ-40]
okrs: []
invariants: [INV-3, INV-7]
context:
  - _bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md
  - _bmad-output/initiative-tichu-app/tickets/epic-rules-engine-and-solo-match/rules-tichu.md
after: [3]
refined: true
hitl: true
risk: low
---

# A solo match resumes after the app closes

## Description

The app saves a solo match after each accepted move and offers to continue the match at the next start. Q closes the app in the middle of a round and continues the same round.

## Requirements

- **E01-REQ-37 — Save:** WHEN the rules engine accepts a move in a solo match, the app shall save the table snapshot on the phone.
- **E01-REQ-38 — Resume:** WHEN the app starts and a saved match exists, the app shall let the player continue the saved match.
- **E01-REQ-39 — Unreadable save:** IF the app cannot read the saved match, THEN the app shall delete the saved match and tell the player.
- **E01-REQ-40 — Finished match:** WHEN a solo match ends, the app shall delete the saved match.

## Invariants & Boundaries

- Binding invariants: `INV-3` (No server), `INV-7` (Two languages)
- Must not change: the JSON form is the only encoding of game data (AD-8).

## Verification

| Case / ID | Input / Condition | Expected Observable Output | Check Method |
| --- | --- | --- | --- |
| E01-REQ-37 | A move is accepted in a solo match | The storage holds a table snapshot with the new state version | Widget test with fake storage |
| E01-REQ-38 | App start with a saved match | The start screen offers "Continue"; the match shows the saved hand, trick and score | Widget test |
| E01-REQ-39 | App start with a saved match of an unknown schema version | The app deletes the saved match and shows a message | Widget test |
| E01-REQ-40 | A solo match ends | The storage holds no saved match; the start screen offers no "Continue" | Widget test |
| AD-8 | A table snapshot from 100 random game states | Decoding the JSON form gives an equal table snapshot | Property test |

Verify: Q force-closes the app in the middle of a trick, opens it again, chooses to continue, and sees the same hand, trick and score.

## References

- parent — _bmad-output/initiative-tichu-app/tickets/epic-rules-engine-and-solo-match/epic-rules-engine-and-solo-match.md, section Requirements
- architecture — _bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md (AD-5, AD-8), section Consistency conventions

## Notes

- From the review of 1.2: MatchSetup holds only seed and target points. The saved match also needs the holder of each seat (human name or bot specification), which is in the table snapshot today. Decide here where the specifications live; the spine convention puts them in the match setup.

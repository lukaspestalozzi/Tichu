---
id: 5
type: story
title: "The player looks up tricks and scores and plays again"
parent: epic-ui-overhaul
covers: [E05-REQ-39, E05-REQ-40, E05-REQ-41, E05-REQ-42, E05-REQ-43]
okrs: []
invariants: [INV-3, INV-7]
context: [_bmad-output/initiative-tichu-app/tickets/epic-ui-overhaul/design/DESIGN.md, _bmad-output/initiative-tichu-app/tickets/epic-ui-overhaul/design/EXPERIENCE.md]
after: [2]
refined: true
hitl: true
risk: medium
---

# The player looks up tricks and scores and plays again

## Description

A sheet shows the last trick and what is still out, another one the scores of each round. The results show no cards, and the match result offers a new match with the same bots.

## Requirements

- **E05-REQ-39 — Tricks sheet:** WHEN the player opens "Tricks", the app shall show the last finished trick, a way back to each earlier trick of the round, and the cards that are still out.
- **E05-REQ-40 — Scores of each round:** WHEN the player opens "Scores", the app shall show the points and the calls of each finished round and the totals.
- **E05-REQ-41 — Scores in a saved match:** The table snapshot shall hold the points and the calls of each finished round.
- **E05-REQ-42 — Results with no cards:** WHEN a round or a match ends, the app shall show its result with no played card.
- **E05-REQ-43 — Play again:** WHEN a match ends, the app shall offer a new match with the same bots and the same target points.

## Invariants & Boundaries

- Binding invariants: `INV-3` (No server), `INV-7` (Two languages); `AD-8` (a new field means a new schema version, and no decoder reads the version before)
- Must not change: the rules, the moves of the bots, what a bot may know.
- The menu of the match (a part of E05-REQ-44) comes with this story, because Tricks, Scores and "Leave" have no room side by side on a small phone.

## Verification

| Case / ID | Input / Condition | Expected Observable Output | Check Method |
| --- | --- | --- | --- |
| E05-REQ-39 | 3 finished tricks, one with the Dog, one Dragon trick | The last one first; back and forward; seats, cards, taker and points of each | Widget test, rendered image |
| E05-REQ-39 | 23 tricks, one with 6 plays of 14 cards, 3 phones | All 56 cards of the overview and the buttons in reach | Widget test |
| E05-REQ-40 | 2 and 25 finished rounds | Points, calls, totals, target; the newest round in sight | Widget test, rendered image |
| E05-REQ-41 | 5 simulated matches | In every state the totals are the sum of the finished rounds, and the JSON form comes back equal | Engine and table test |
| E05-REQ-42 | End of a round and of a match, also after "Continue" | No card on the result | Widget test |
| E05-REQ-43 | End of a match with 3 different bots and changed limits | A new match with the same bots, limits and target points | Widget test |

Verify: Q opens both sheets during a match, closes the app, continues, and finds the scores of the earlier rounds.

## References

- parent — _bmad-output/initiative-tichu-app/tickets/epic-ui-overhaul/epic-ui-overhaul.md, sections Requirements and Notes
- design — design/EXPERIENCE.md in the epic folder, section Screens

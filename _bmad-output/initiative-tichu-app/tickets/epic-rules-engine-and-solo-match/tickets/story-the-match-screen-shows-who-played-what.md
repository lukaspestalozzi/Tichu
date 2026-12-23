---
id: 5
type: story
title: "The match screen shows who played what"
parent: epic-rules-engine-and-solo-match
covers: [E01-REQ-41, E01-REQ-42, E01-REQ-43, E01-REQ-44, E01-REQ-45, E01-REQ-46, E01-REQ-47, E01-REQ-48]
okrs: []
invariants: [INV-1, INV-2, INV-7]
context:
  - _bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md
  - _bmad-output/initiative-tichu-app/tickets/epic-rules-engine-and-solo-match/rules-tichu.md
after: [4]
refined: true
hitl: true
risk: medium
---

# The match screen shows who played what

## Description

The match screen draws each play in front of the seat that made it, opens the finished tricks of the round as a memory helper, dims the hand cards that cannot be played, and marks the cards from the exchange only until the first play. Q plays a match with the new APK.

The story comes from Q's feedback after the first match on a phone (2026-12-22).

## Requirements

- **E01-REQ-41 — Finished tricks:** The rules engine shall show each finished trick of the current round, with its plays and the seat that took it, in every seat view.
- **E01-REQ-42 — Plays at the seats:** WHILE a trick is open, the app shall show the last play of each seat in front of that seat and mark the highest play.
- **E01-REQ-43 — Memory helper:** WHEN the player opens the memory helper, the app shall show the finished tricks of the round and mark the played cards among all 56.
- **E01-REQ-44 — Playable cards:** WHILE the player may play cards or pass, the app shall dim each hand card that fits no legal play with the selected cards.
- **E01-REQ-45 — Exchange mark:** The app shall mark the 3 cards that the player received in the exchange until any seat plays the first card of the round.
- **E01-REQ-46 — Pass button:** WHILE the player may pass and no play of cards is legal, the app shall show "Pass" as the marked button.
- **E01-REQ-47 — Exchange giver:** WHILE the first trick of the round runs and the player has not played a card, the app shall show on each of the 3 cards from the exchange the seat that gave it. A led Dog does not count as the first trick.
- **E01-REQ-48 — Automatic selection:** WHEN the player selects a card and exactly one legal play holds the selected cards, the app shall select the remaining cards of that play. WHEN the player takes a card back, the app shall change no other card.

## Invariants & Boundaries

- Binding invariants: `INV-1` (One rule authority), `INV-2` (Declared bot information), `INV-7` (Two languages)
- Must not change: the rules of a round and the results of the simulation for a seed.

## Verification

| Case / ID | Input / Condition | Expected Observable Output | Check Method |
| --- | --- | --- | --- |
| E01-REQ-41 | 1,000 random rounds | The cards of the finished tricks that a seat took equal the won cards of that seat; a new round starts with no finished trick | Property test |
| E01-REQ-42 | An open trick with plays of 3 seats and a pass | Each play lies in front of its seat; the highest play is marked; the pass shows at its seat | Widget test |
| E01-REQ-43 | 2 finished tricks, tap on the memory helper | Both tricks in order with seat and cards of each play and the seat that took the trick; all 56 cards with the played ones marked | Widget test |
| E01-REQ-44 | A pair is led, the hand holds one pair and single cards | The single cards are dim; after a tap on one card of the pair only its partner stays bright | Widget test |
| E01-REQ-45 | After the exchange, another seat plays the first card | The mark on the 3 received cards is gone | Widget test |
| E01-REQ-46 | 2 Aces are led and no card of the hand beats them | Every hand card is dim; "Pass" is the filled button and "Play" the outlined one | Widget test |
| E01-REQ-47 | After the exchange, a bot leads; then the player plays a card | The 3 received cards name their giver until the player's play | Widget test |
| E01-REQ-48 | A pair is led and the player selects one King of the only pair of Kings | Both Kings are selected; a King that the player takes back stays out | Widget test |

Verify: Q installs the APK from the CI run, plays a round and sees each play in front of its seat, opens the memory helper after 2 tricks and finds both tricks and their cards marked as played, and sees dimmed cards when a pair is led.

## References

- parent — _bmad-output/initiative-tichu-app/tickets/epic-rules-engine-and-solo-match/epic-rules-engine-and-solo-match.md, section Requirements
- architecture — _bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md (AD-1, AD-5, AD-6, AD-8), section Consistency conventions

## Notes

- Decision: 2026-12-22. Q: the switch for the memory helper goes to the settings screen of E04, and the helper is always on until then. The helper shows the finished tricks of the round and all 56 cards with the played ones marked. The dimming follows the selected cards.
- From the review of 1.4 (`deferred-work.md`): a resumed match loses the "last play" row and the line for a led Dog. With the finished tricks in the game state the screen can read both from the state.

---
title: "The player sorts the hand"
type: feature
ticket: '7'
created: '2026-12-23'
status: built
baseline_revision: 'claude/tichu-e05-story-6'
route: full
route_source: auto
risk: low
review: quick
review_source: pinned
lenses_ran: [quick]
review_loop_iteration: 0
context:
  - _bmad-output/initiative-tichu-app/tickets/epic-ui-overhaul/design/EXPERIENCE.md
  - _bmad-output/initiative-tichu-app/tickets/epic-ui-overhaul/tickets/story-the-player-sorts-the-hand.md
---

<frozen-after-approval reason="human-owned intent — do not modify unless human renegotiates">

## Intent

**Traces:** E05-REQ-45, INV-1

**Problem:** The hand has one order, and the player can't put cards together as with real cards.

**Approach:** A horizontal move of the finger draws a card along the row. The controller of the screen keeps the order. The approval is Q's "build now" of 2026-12-23.

## Boundaries & Constraints

**Always:** With no card moved, the hand is sorted from low to high.

**Never:** No change to the game session or to the saved match.

## I/O & Edge-Case Matrix

| ID | Scenario | Input / State | Expected Output / Behavior |
|----|----------|--------------|---------------------------|
| E05-REQ-45 | The card under the finger leaves the hand | A new view of the session | The row works on |
| E05-REQ-45 | A second finger draws another card | One card is under the first finger | Nothing happens |
| E05-REQ-45 | The turn comes to the player during a move | "Pass" and "Play" appear | The card stays under the finger |
| E05-REQ-45 | The finger goes past the end of the row | | The card stops at the edge |

</frozen-after-approval>

## Code Map

- `app/lib/match/match_controller.dart` -- `hand`, `moveCard`, `_orderOf`
- `app/lib/match/hand_row.dart` -- the gesture and the places of the cards
- `app/test/hand_order_test.dart`

## Tasks & Acceptance

- [x] The order in the controller, the gesture in the row
- [x] Tests for each case of the story

## Design Notes

- There is no button that sorts the hand again. The next round starts sorted.
- The other cards make room in 120 ms, or at once when the phone asks for less motion.

## Review triage

Quick review, 6 findings. All fixed, with tests:

- A move ended when the buttons above the hand changed, for example at the turn of the player. The row now has a key.
- After the finger went past the end of the row, the card was no longer under it.
- A hand that got smaller during a move could give a range error.
- A second finger that was already moving took over with an offset.
- Each card offered scroll actions to a screen reader. The moves are now hidden from it.

## Verification

- `flutter analyze`, all app tests; rendered images before, during and after a move

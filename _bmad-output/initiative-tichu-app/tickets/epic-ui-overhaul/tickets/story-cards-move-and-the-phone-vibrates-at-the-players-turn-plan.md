---
title: "Cards move and the phone vibrates at the player's turn"
type: feature
ticket: '4'
created: '2026-12-23'
status: built
baseline_revision: '87a538f'
route: full
route_source: auto
risk: medium
review: quick
review_source: pinned
lenses_ran: [quick]
review_loop_iteration: 0
context:
  - _bmad-output/initiative-tichu-app/tickets/epic-ui-overhaul/design/EXPERIENCE.md
  - _bmad-output/initiative-tichu-app/tickets/epic-ui-overhaul/tickets/story-cards-move-and-the-phone-vibrates-at-the-players-turn.md
---

<frozen-after-approval reason="human-owned intent — do not modify unless human renegotiates">

## Intent

**Traces:** E05-REQ-35 to E05-REQ-38, INV-1

**Problem:** Plays appear and vanish. A trick is gone in the moment it ends, and a bomb that ends the round is never seen.

**Approach:** One small class, `TrickOnTable`, keeps the plays that lie on the table: the open trick, and a finished one for 1 s more. The pile gives each play a place; a play that gets a new place moves there. The approval is Q's "build now" of 2026-12-23.

## Boundaries & Constraints

**Always:** The match is never held back. All timers end with the screen.

**Never:** No sound, no new package, no new Android permission, no change to the engine or the table.

## I/O & Edge-Case Matrix

| ID | Scenario | Input / State | Expected Output / Behavior |
|----|----------|--------------|---------------------------|
| E05-REQ-35 | A match resumes with an open trick | First view | The trick lies there, nothing moves |
| E05-REQ-36 | The Dragon trick is given away | Trick finished, another seat takes it | The cards go to the seat that gets them |
| E05-REQ-36 | A new round starts early | Finished trick on the table | The table is clear at once |
| E05-REQ-33 | A bomb ends the round | Trick lies for 1 s | "Bomb" shows as long as the trick, then the result |

</frozen-after-approval>

## Code Map

- `app/lib/match/trick_on_table.dart` (new) -- `TrickOnTable`: which plays lie on the table, which trick leaves
- `app/lib/match/trick_pile.dart` -- the movement: `_MovingPlay`, the place at a seat
- `app/lib/match/moments.dart` -- the bomb follows the trick on the table, not the view
- `app/lib/match/seat_panel.dart` -- a won trick counts when it has arrived
- `app/lib/match/match_screen.dart` -- vibration, the result waits for the last trick

## Tasks & Acceptance

- [x] The trick on the table with its pause
- [x] The movement, and none with less motion
- [x] The vibration
- [x] A film of one trick looked at

## Notes

- The line after a trick ("Left: took the trick") shows only when the table is free. When a bot leads after 1 s it does not show: the movement tells who took the trick.
- `HapticFeedback.vibrate` needs no permission on Android. It follows the phone's own setting for touch feedback: when that is off, the phone does not vibrate.

## Review triage

Quick review, 9 findings.

- Fixed: no vibration for the first turn after "Continue"; a led Dog made the trick before it vanish with no movement; moving cards took the tap on a seat; a screen reader found the cards of a trick that leaves. New tests: the led Dog, the Dragon trick that goes to another seat, a trick that lies there when the screen opens.
- Left: the totals at the top already hold the points of the round while the last trick lies on the table (1.3 s); story 5 changes this place. A play that ends the trick itself, such as the Dog, lies still for 0.75 s after its movement.

## Verification

- `flutter analyze`; `flutter test` in `app`

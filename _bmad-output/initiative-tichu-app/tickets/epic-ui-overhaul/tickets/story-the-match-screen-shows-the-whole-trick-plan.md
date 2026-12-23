---
title: 'The match screen shows the whole trick'
type: feature
ticket: '2'
created: '2026-12-23'
status: built
baseline_revision: '85768502096db3009642536a4448bc1aec267b97'
route: full
route_source: auto
risk: medium
review: quick
review_source: pinned
lenses_ran: [quick]
review_loop_iteration: 0
context:
  - _bmad-output/initiative-tichu-app/tickets/epic-ui-overhaul/design/DESIGN.md
  - _bmad-output/initiative-tichu-app/tickets/epic-ui-overhaul/design/EXPERIENCE.md
  - _bmad-output/initiative-tichu-app/tickets/epic-ui-overhaul/tickets/story-the-match-screen-shows-the-whole-trick.md
---

<frozen-after-approval reason="human-owned intent — do not modify unless human renegotiates">

## Intent

**Traces:** E05-REQ-25 to E05-REQ-30, INV-1, INV-2, INV-7

**Problem:** The match screen shows only the last play of each seat, in panels, and the buttons move with the content.

**Approach:** One class holds the places on the table for a screen size. A pure function lays out the pile from the plays, and the screen is one stack of things at fixed places. The approval is Q's "build now" of 2026-12-23 on the round-5 screens.

## Boundaries & Constraints

**Always:** The screen reads the trick from the view and offers only what the legal moves offer (INV-1). Every play of the trick shows, and the rank of each card stays in view. A button is at its place or not there.

**Never:** No movement (story 4). No new sheets for wish, Phoenix, tricks or scores (stories 3 and 5). No change to the engine, the bots or the table.

## I/O & Edge-Case Matrix

| ID | Scenario | Input / State | Expected Output / Behavior |
|----|----------|--------------|---------------------------|
| E05-REQ-25 | Many long plays | Straights of 9 cards, 5 plays, 568 x 320 | The pile gets smaller; nothing hides a rank |
| E05-REQ-27 | Turn of another seat | No bomb in the hand | No Pass, no Play |
| E05-REQ-27 | Bomb out of turn | A legal play while another seat is at turn | Play at its place, no Pass |
| E05-REQ-27 | Tichu still possible | 14 cards, also after a pass | "Tichu" at the bottom left in place of the own state |
| E05-REQ-30 | Card in the wrong place | Tap on the card on the table | It goes back to the hand |

</frozen-after-approval>

## Code Map

- `app/lib/match/table_layout.dart` (new) -- the places for a screen size
- `app/lib/match/trick_pile.dart` (new) -- `layoutTrick` (pure), `TrickPile`, `PilePlay`
- `app/lib/match/match_screen.dart` -- the stack; top line, buttons, exchange, messages
- `app/lib/match/seat_panel.dart` -- `SeatPlate`, won tricks, the sheet of a seat
- `app/lib/match/hand_row.dart` -- card width from the layout
- `app/lib/match/table_plays.dart` (removed) -- replaced by the pile

## Tasks & Acceptance

- [x] Layout of the pile with a test over random tricks
- [x] Seats, fixed buttons, points, exchange and Dragon question on the table
- [x] Sheet with the information of a bot
- [x] Tests of the old places replaced by tests of the new ones
- [x] Rendered images looked at, EN and DE, large and small phone

## Design Notes

- The target points stay in small letters under the score until the scores of the rounds show them (story 5).
- On a small phone the points of the trick stand above "Tichu": there is no room between the pile and "Pass".
- The state of a seat ("passes", the place) stands beside the number of cards, so that a seat with a call has room above the points on a small phone.
- `layoutTrick` tries smaller scales until everything fits. Below a scale of 0.3 it gives up and draws the pile as it is; that needs four straights of 11 cards and a bomb in one trick.

## Review triage

Quick review, 8 findings.

- Fixed: the points under the left seat and the Dragon text on the own cards on a small phone; the small texts of the partner there; texts of 13 and 15 raised to 14 and 16; the sheet of a seat over its own seat and its title font; a faint "Pass" on a lead (the place is empty now).
- Tests added: the free places at the largest text size with both calls, in the exchange and in the Dragon question. The last one also showed a covered rank in the Dragon question, fixed too.
- Moved to story 3: the line that says who leads the round and why.

## Verification

- `flutter analyze`; `flutter test` in `app`

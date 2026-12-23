---
title: 'Questions and big moments happen on the table'
type: feature
ticket: '3'
created: '2026-12-23'
status: built
baseline_revision: '24dc61e9b0d53024ff1ac02b39ef120082b3f4ff'
route: full
route_source: auto
risk: low
review: quick
review_source: pinned
lenses_ran: [quick]
review_loop_iteration: 0
context:
  - _bmad-output/initiative-tichu-app/tickets/epic-ui-overhaul/design/DESIGN.md
  - _bmad-output/initiative-tichu-app/tickets/epic-ui-overhaul/design/EXPERIENCE.md
  - _bmad-output/initiative-tichu-app/tickets/epic-ui-overhaul/tickets/story-questions-and-big-moments-happen-on-the-table.md
---

<frozen-after-approval reason="human-owned intent — do not modify unless human renegotiates">

## Intent

**Traces:** E05-REQ-31 to E05-REQ-34, INV-1, INV-7

**Problem:** One wrong tap calls Tichu. A call or a bomb of another player is easy to miss.

**Approach:** A sheet asks before a call. A small class compares each new view with the one before and keeps the calls and the bomb that are on the screen now. The approval is Q's "I like. only: put the "Bomb" words close to the playing player. build now" of 2026-12-23.

## Boundaries & Constraints

**Always:** The moments come from the views of the session, not from rules in the screen. A moment ends by itself.

**Never:** No movement (story 4), no sound, no new package, no change to the engine or the table.

## I/O & Edge-Case Matrix

| ID | Scenario | Input / State | Expected Output / Behavior |
|----|----------|--------------|---------------------------|
| E05-REQ-31 | Tap beside the sheet | Sheet open | Nothing is sent |
| E05-REQ-32 | Another seat calls Grand Tichu | The player still decides | The word waits for the answer |
| E05-REQ-33 | The trick ends within 1.5 s | Bomb on the screen | The word goes with the trick |
| E05-REQ-33 | The bomb ends the round | Result on the screen | No word (the pause of story 4 gives it time) |

</frozen-after-approval>

## Code Map

- `app/lib/match/moments.dart` (new) -- `Moments`, `CallMoment`, `BombMoment`, `bombCentre`
- `app/lib/match/match_screen.dart` -- the sheet before a call, the first lead, the moments on the table
- `app/lib/match/texts.dart` -- `firstLeadText`
- `app/lib/look.dart` -- text size on a sheet

## Tasks & Acceptance

- [x] Sheet before a call; wish sheet as approved
- [x] Moments of a call and of a bomb
- [x] The line of the first turn
- [x] Rendered images looked at, EN and DE

## Review triage

Quick review, 11 findings.

- Fixed: "Bomb" was nearer to the partner than to Left or Right on a small phone (now above the name; the test covers 4 phones, both languages and the largest text); a call lay over other lines in the middle; a call and a bomb could show at the same time; no test for a bomb that ends the round; the wording of E05-REQ-33.
- Left: a call covers the exchange cards for 1.5 s, and a bomb can cover a beaten play or, with a second bomb in the hand, "Play" for the same time. The moments block no tap and end by themselves. A moment can pass behind an open sheet; the call still stands at its seat and the bomb in the trick. The sheet before a call stays open when the call gets too late; the engine then says why.

## Verification

- `flutter analyze`; `flutter test` in `app`

---
title: "Home, the choice of the bots and the reports have the new look"
type: feature
ticket: '6'
created: '2026-12-23'
status: built
baseline_revision: 'claude/tichu-e05-story-5'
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
  - _bmad-output/initiative-tichu-app/tickets/epic-ui-overhaul/tickets/story-home-the-choice-of-the-bots-and-the-reports-have-the-new-look.md
---

<frozen-after-approval reason="human-owned intent — do not modify unless human renegotiates">

## Intent

**Traces:** E05-REQ-44, INV-2, INV-7

**Problem:** The home screen says nothing about the saved match, and the choice of the bots repeats the 3 seats in each of 4 cards.

**Approach:** Draw both screens as in the approved picture 1-start, and the bot report as in 6-results. The approval is Q's "build now" of 2026-12-23.

## Boundaries & Constraints

**Always:** Exactly one level for each seat. The keys of the widgets stay, so the tests of E02 still check the behaviour.

**Never:** No new choice and no new setting.

## I/O & Edge-Case Matrix

| ID | Scenario | Input / State | Expected Output / Behavior |
|----|----------|--------------|---------------------------|
| E05-REQ-44 | A saved match with negative points | Totals 240 and -160 | "Round 4, 240 : −160", the own team first |
| E05-REQ-44 | Large font of the phone | Text scale 2 | At most 1.15 times the size; everything still fits 568 x 320 |
| INV-2 | A level that sees more than its seat | Not in the app today | One line in each row in place of the line below the table |

</frozen-after-approval>

## Code Map

- `app/lib/home_screen.dart` -- the fan of the special cards, the buttons, the standing of the saved match
- `app/lib/level_screen.dart` -- `_LevelTable`, `_SeatChoice`, and one `_Choice` for the target points and the limits
- `app/lib/match/bot_report.dart` -- the report on a `ShowSheet`

## Tasks & Acceptance

- [x] Home screen, choice of the bots, bot report, texts in both languages
- [x] Tests: layout of both screens on 2 phones, the table, the standing, the tick, the report

## Design Notes

- The texts of the levels are those of the approved picture. "Like Search, with more time" is true for the limits at the start; the player can change them.
- The line "Solo match against 3 bots" is gone from the home screen, as in the picture.
- The chosen entry of a menu has a tick. The highlight of the framework was hardly visible on paper.

## Review triage

Quick review, 7 findings, none high.

- Fixed: "Back" and "Start match" are 44 high; the small texts of the table are 14 on a small phone and 16 on others; a limit says its level to a screen reader; tests for the size of a limit value, the tick in the menu of a limit, and large text; one comment.
- Left: the home screen limits the font to 1.15 times, as the other screens do. The text "Like Search, with more time" can become false when the player changes the limits.

## Verification

- `flutter analyze`, all app tests; rendered images in English at 800 x 360 and in German at 568 x 320

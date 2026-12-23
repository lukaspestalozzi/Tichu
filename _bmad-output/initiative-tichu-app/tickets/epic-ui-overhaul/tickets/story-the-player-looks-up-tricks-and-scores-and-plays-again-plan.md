---
title: "The player looks up tricks and scores and plays again"
type: feature
ticket: '5'
created: '2026-12-23'
status: built
baseline_revision: 'claude/tichu-e05-story-4'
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
  - _bmad-output/initiative-tichu-app/tickets/epic-ui-overhaul/tickets/story-the-player-looks-up-tricks-and-scores-and-plays-again.md
---

<frozen-after-approval reason="human-owned intent — do not modify unless human renegotiates">

## Intent

**Traces:** E05-REQ-39 to E05-REQ-43, INV-3, INV-7, AD-8

**Problem:** The tricks are a long list, nobody can see how the score came about, and a new match needs the whole way over the home screen.

**Approach:** The engine keeps one small record for each finished round. Two paper sheets read the view of the session: one trick at a time beside "What is still out?", and the scores. The results use the same table of points. The approval is Q's "build now" of 2026-12-23.

## Boundaries & Constraints

**Always:** The scores come from the game state, not from the screen: they are right after "Continue" too.

**Never:** No migration of saved matches (AD-8), no change to what a bot does.

## I/O & Edge-Case Matrix

| ID | Scenario | Input / State | Expected Output / Behavior |
|----|----------|--------------|---------------------------|
| E05-REQ-39 | A trick ends while the sheet is open | The player looks at the last trick | The new last trick shows |
| E05-REQ-39 | The same | The player went back | The trick on the sheet stays |
| E05-REQ-41 | A saved match of the build before | Schema version 2 of the game state | The home screen says that it cannot read it (E01-REQ-39) |
| E05-REQ-42 | The last trick of the round lies on the table | Phase `roundEnd` | The totals at the top left are those before the round |
| E05-REQ-43 | The match went on after "Continue" | Bots from the saved match | The new match has these bots |

</frozen-after-approval>

## Code Map

- `packages/tichu_engine/lib/src/game_state.dart` -- `FinishedRound`, `GameState.rounds`; `engine.dart` adds one at each score; `seat_view.dart`; schema version 3
- `app/lib/match/memory_helper.dart` -- the sheet "Tricks" with one trick
- `app/lib/match/scores_sheet.dart`, `points_table.dart`, `sheet.dart` (new) -- the scores, the table of points, the sheet with a cross
- `app/lib/match/result_view.dart` -- the results
- `app/lib/match/match_screen.dart` -- Tricks, Scores, Menu at the top right
- `app/lib/home_screen.dart`, `app/lib/bot_levels.dart` -- "Play again"

## Tasks & Acceptance

- [x] Finished rounds in the game state, the view and the JSON form
- [x] Tricks sheet, scores sheet, menu
- [x] Results with no card, "Play again"
- [x] Rendered images looked at, EN and DE

## Notes

- The picture of the round result has only "Next round". "Home" and "Tricks" are there too: without them a player cannot leave at the end of a round, or look at the last trick (E01-REQ-43).
- The line with the bot levels stays on the match result (E02-REQ-19).

## Review triage

Quick review, 8 findings, none high.

- Fixed: "forward" took the place of "back" at the first trick; the menu did not limit the text size of the phone (now all sheets do, in `showPaper`); a screen reader did not hear the team of a number; dead code. New tests: "Play again" after "Continue" with the saved match, a saved match of the build before, the scores in German with large text.
- Left: while the last trick of a round lies on the table (1.3 s), "Scores" already has the new round and the line at the top does not.

## Verification

- `flutter analyze`; `flutter test` in `app`; `dart test` in the 3 packages

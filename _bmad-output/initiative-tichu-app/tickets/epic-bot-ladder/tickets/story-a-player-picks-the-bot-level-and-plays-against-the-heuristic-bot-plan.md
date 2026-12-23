---
title: 'A player picks the bot level and plays against the heuristic bot'
type: feature
ticket: '2'
created: '2026-12-23'
status: built
baseline_revision: 'fd37bbf414bf2020fa768383d5795cba060c68ee'
route: full
route_source: auto
risk: low
review: quick
review_source: pinned
lenses_ran: [quick]
review_loop_iteration: 0
context:
  - _bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md
  - _bmad-output/initiative-tichu-app/tickets/epic-bot-ladder/epic-bot-ladder.md
  - _bmad-output/initiative-tichu-app/tickets/epic-bot-ladder/tickets/story-a-player-picks-the-bot-level-and-plays-against-the-heuristic-bot.md
---

<frozen-after-approval reason="human-owned intent — do not modify unless human renegotiates">

## Intent

**Traces:** E02-REQ-07, E02-REQ-08, E02-REQ-09, E02-REQ-10, E02-REQ-11, E02-REQ-19, OKR-3, OKR-4, INV-2, INV-6, AD-6, AD-7, AD-8

**Problem:** A solo match always seats 3 random bots. The heuristic bot exists but nobody can play against it on the phone. The app shows neither how long a bot thinks nor its faults, so OKR-4 cannot be read on a phone, and a saved match that names an unknown bot makes "Continue" throw.

**Approach:** After "New match" the app shows a level screen: one card for each level, and in each card the 3 bot seats, so that each seat gets its own level. The session of the solo match seats the chosen bots. The table measures the thinking time of each bot with no bot pace in it, and the game session offers a bot report (longest thinking time and fault count of each bot seat). At the end of a match the result names the level of each bot seat and has a button "Bot report" that opens the report. A saved match with an unknown bot id is unreadable.

Q approved the screens as mock-ups on 2026-12-23. The images are `/mnt/project-files/tichu/story-2-2/5-v2-each-seat-its-level-4-levels-de.png`, `6-v2-each-seat-its-level-story-2.png`, `7-v2-match-result.png` and `8-v2-bot-report.png` in the same folder. The built screens shall look like them.

## Boundaries & Constraints

**Always:** AD-6: a screen reads from the game session and sends moves to it; the bot report reaches the screen through the game session; a screen never reads the table. INV-2: the level screen says what the bots may see, from the declared information of the bot specifications. INV-6: the time limit and the fallback move of the table stay. AD-3: the packages take no time from a clock for a decision; the thinking time is a measurement only and never changes a move. Every text is in the English and the German ARB file (Swiss spelling, no "ß"; the German words follow the app: "Partie", "Weiterspielen"). The screens fit a phone in landscape from 568 x 320 logical pixels, in both languages. Each new control has a `Key` for the tests, in the style of the existing keys.

**Never:** No search level in the list of the app (story 4), but the level screen takes its levels from a list and fits 4 cards. No settings screen and no storage of the chosen levels (E04). No change to the JSON form of a table snapshot or a bot specification, and no new schema version: the thinking times are not saved. No change to the rules engine and to the choices of a bot. No new package dependency. No change to the simulation runner's output.

## I/O & Edge-Case Matrix

| ID | Scenario | Input / State | Expected Output / Behavior | Error Handling |
|----|----------|--------------|---------------------------|----------------|
| E02-REQ-07 | Level screen | A tap on "New match" with no saved match | The level screen: the title, one card for each level of the app ("Random", "Rules"), in each card the rows "Left", "Partner", "Right"; at the bottom "Back" and "Start match" | none |
| E02-REQ-07 | One level for each seat | A tap on the row of a seat in a card | That seat is chosen in this card and in no other card; each seat is chosen in exactly one card at every time; a card with a chosen seat is marked | none |
| E02-REQ-07 | Default | The first level screen after the start of the app | All 3 seats are chosen in "Rules" | none |
| E02-REQ-07 | Remembered | A second "New match" while the app runs | The seats are chosen as at the last "Start match" | none |
| E02-REQ-07 | Start | "Start match" with Left "Random", Partner "Rules", Right "Rules" | The match screen; the session has the random bot at the left seat (seat 3) and the heuristic bot at the partner seat (seat 2) and the right seat (seat 1); the bot of seat `s` has the seed `seed * 4 + s` | none |
| E02-REQ-07 | Back | "Back" on the level screen | The home screen; no session was made; a saved match is still there and "Continue" still works | none |
| E02-REQ-07 | With a saved match | "New match" while a saved match exists | The question of E01 comes first; after "replace" the level screen; the saved match is replaced only by the first snapshot of the new match | "Back" on the level screen after "replace": the saved match stays |
| E02-REQ-08, INV-2 | Level information | The level screen in English and in German | Each card: the name of the level and one sentence on how it plays; one line at the bottom says that all bots see only what a player in their seat sees | A level with another declared information than the seat view: its card says what it sees (no such level today; the texts come from the declared information, not from the bot id) |
| E02-REQ-08 | Fits | 2 levels and 4 levels, 568 x 320 and 800 x 360, English and German | No overflow, every text and every row is on the screen, each row is at least 28 logical pixels high | none |
| E02-REQ-09 | Unknown bot | The app starts with a saved match whose holders name a bot id that `createBot` does not know | The saved match is unreadable as in E01-REQ-39: the message on the home screen, the save is deleted, no "Continue" | none |
| E02-REQ-10, OKR-4 | Thinking time | A table with a bot pace of 1 s and bots that answer at once | The longest thinking time of each bot seat is the longest time between the request to the bot and its answer, with no bot pace in it: far below 1 s | A bot that does not answer in time: the fault is counted; the time limit counts as its thinking time |
| E02-REQ-10 | Report of a session | A local session at any time | The game session gives a bot report: for each bot seat the longest thinking time and the number of bot faults since the session started, and whether the session went on from a saved match | A session that cannot know it (a later remote session): no report, and the screen then shows no button |
| E02-REQ-11 | Button | The match result at the end of a match | A button "Bot report" beside "Back to the home screen" | At the end of a round that does not end the match: no button |
| E02-REQ-11 | Report | A tap on "Bot report" | A dialog with the columns "Left", "Partner", "Right" and the rows "Level", "Longest move", "Faults", and "Close" | none |
| E02-REQ-11 | Time text | Thinking times of 0.4 ms, 6 ms, 950 ms, 3.94 s | "< 1 ms", "6 ms", "950 ms", "3.9 s" | none |
| E02-REQ-11 | After "Continue" | The bot report of a session that went on from a saved match | One more line says that the report counts from "Continue" | none |
| E02-REQ-19, OKR-3 | Levels on the result | The match result at the end of a match | One line under the winning team: "Bots: Left <level> · Partner <level> · Right <level>" with the level names of the holders | At the end of a round that does not end the match: no such line. A bot level with no name in the app: its bot id |

</frozen-after-approval>

## Code Map

- `app/lib/home_screen.dart` -- "New match" (`_newMatch`: the replace question, then `widget.newSession(store.sink())`), "Continue". The level screen comes between the question and the session.
- `app/lib/app.dart` -- `SessionFactory`, `ResumeFactory`, `TichuApp(newSession:, resumeSession:, storage:, locale:)`. The factory of a new match needs the chosen bots.
- `app/lib/solo.dart` -- `newSoloSession`, `resumeSoloSession`, `soloTargetPoints`.
- `app/lib/saved_match.dart` -- `SavedMatchStore._decode` (throws `FormatException` for what the app cannot go on with; E01-REQ-39 handles it).
- `app/lib/match/result_view.dart` -- the result of a round and of the match (`winner`, the button `back-home`). `app/lib/match/match_controller.dart` -- `holders`, `positionOf(seat)`; `app/lib/match/texts.dart` -- `seatText` (position 1 right, 2 partner, 3 left), `informationText`; `app/lib/match/styles.dart` -- `smallText`, `strongText`.
- `app/lib/l10n/app_en.arb`, `app_de.arb` -- all texts; run `flutter gen-l10n` (or `flutter pub get`) after a change. `seatLeft`, `seatPartner`, `seatRight`, `informationSeatView` exist.
- `packages/tichu_table/lib/src/game_session.dart` -- `GameSession` (the interface of the screens), `SessionView`. `packages/tichu_table/lib/src/local_game_session.dart` -- `LocalGameSession.solo` (seats 3 random bots today), `LocalGameSession.resume`, `_PacedBotDriver` (waits for the bot pace after the answer of the bot). `packages/tichu_table/lib/src/table.dart` -- `faults` (each `BotFault` has its seat), `longestBotMove` (today with the bot pace in it at a local session: see `deferred-work.md`, the entry on OKR-4). `packages/tichu_table/lib/src/seat_driver.dart` -- `BotDriver`, `BotHolder(spec)`.
- `packages/tichu_bots/lib/src/create_bot.dart` -- `createBot`, `botLevels` (bot id to level: `random` 0, `heuristic` 1, `search` 2).
- `app/test/support.dart` -- `FakeGameSession implements GameSession`, `pumpMatch`, `seatView`, `sessionView`, `soloHolders`, `loadPhoneFont`, `phoneSize`, `smallPhoneSize`. Many tests start a match with a tap on "New match": they now pass the level screen.
- `app/test/saved_match_test.dart`, `solo_match_test.dart`, `layout_test.dart`, `match_screen_test.dart` -- the tests to extend.
- `/tmp/proto-2-2/zz_render_test_v2.dart` and `result_view_v2.patch` -- the throwaway code that drew the mock-ups (hard-coded texts, no logic). A reference for the look only; it may be gone.
- `_bmad-output/initiative-tichu-app/deferred-work.md` -- 2 open entries that this story closes: "the app cannot show the bot faults ... no measure for OKR-4" and "a saved match ... names a bot id that `createBot` does not know". Add a `resolved:` line to each.

## Tasks & Acceptance

**Execution:**
- [x] `packages/tichu_table` -- thinking time with no bot pace; bot report of the game session (longest thinking time and fault count of each bot seat, "went on from a saved match"); `LocalGameSession.solo` seats the bot of each bot seat that the caller names; tests -- E02-REQ-10, E02-REQ-07
- [x] `app/lib` -- the level screen, the levels of the app ("Random", "Rules"), the remembered choice, the new-match flow; texts in both ARB files -- E02-REQ-07, E02-REQ-08
- [x] `app/lib/saved_match.dart` -- unknown bot id is unreadable -- E02-REQ-09
- [x] `app/lib/match/result_view.dart` and beside it -- the line of the levels, the button, the bot report dialog -- E02-REQ-11, E02-REQ-19
- [x] `app/test` -- tests for every row of the matrix; layout tests with the phone font at 568 x 320 and 800 x 360 in both languages; the existing tests pass the level screen
- [x] `deferred-work.md` -- `resolved:` lines; this plan -- Implementation Notes

**Acceptance Criteria:**
- WHEN the player taps "New match", chooses a level for each bot seat and taps "Start match", the match shall start with these bots, and the player shall play it to its end against them.
- WHEN a match ends, the match result shall name the level of each bot seat and shall open the bot report with a tap.
- The level screen and the match result with the button shall fit 568 x 320 logical pixels in English and German with no overflow.
- `dart run tichu_table:simulate --matches 1000 --seed 1` and the gate run of the heuristic bot shall print the same lines as at the baseline revision.

## Implementation Notes

All commands of the Verification section ran on the build machine with the final code on 2026-12-23. Nothing is committed and nothing is pushed, so CI has not run on this code.

**Results (build machine)**

- `dart format --output=none --set-exit-if-changed packages app/lib app/test`: 76 files, 0 changed.
- `dart analyze --fatal-infos` in `packages/tichu_bots` and `packages/tichu_table`, and `flutter analyze` in `app`: no issues.
- `dart test` in `packages/tichu_table`: 136 tests pass after the review patches (127 before the story). `flutter test` in `app`: 237 tests pass (189 before the story). No file of `tichu_bots` or `tichu_engine` changed, so their tests did not run.
- `dart run tichu_table:simulate --matches 1000 --seed 1`: `finished 1000, failed 0`, exit code 0. The gate run `--team-a heuristic --team-b random --min-win-rate 55`: `finished 1000, failed 0`, `team A (heuristic) won 1000, team B (random) won 0, win rate of team A: 100.0 %`, exit code 0. `cmp` finds both outputs equal, byte for byte, to the outputs of the baseline revision.
- The built screens were rendered to images with the font of a phone (a temporary test, not in the repository) and compared with the mock-ups 5 to 8 by eye: the level screen with 2 and with 4 levels, the match result and the bot report, in English and German, at 568 x 320 and 640 x 360.

**Thinking time (E02-REQ-10)**

- The table stays the one place that measures. `Table._ask` starts a stopwatch with each request to a bot seat, as before. New: `MoveRequest.botAnswered`, an optional callback that the table sets in each request to a bot seat (null for a human seat). A driver that holds the answer of its bot back calls it in the moment when the bot answers. The table then takes the time up to that call as the thinking time of the request; with no call it takes the time up to the answer of the driver, as before. Only the first call of a request counts.
- `_PacedBotDriver` of the local session calls `botAnswered` right after the answer of the bot, before the wait of the bot pace. So the thinking time of a bot that answers has no bot pace in it, also when the table cancels the request in the wait of the pace (review). A bot that gives no answer counts up to the limit of the table, which in a local session is the time limit plus the pace; `LocalGameSession.botReport` caps it at the time limit. A plain `BotDriver` calls nothing: there the time of the request is the thinking time (simulation, unchanged).
- This differs from the Design Notes in one point: the stopwatch is not around `Bot.chooseMove` in `BotDriver`. The table already measured each request and counts a late bot up to its time limit; a second stopwatch in the driver would need a second way for the timeout case. The measured span is the same: from the request to the answer of the bot.
- The time is a measurement only (AD-3): no code reads it for a move. The time limit and the fallback move of the table did not change (INV-6).

**Bot report of the game session (E02-REQ-10)**

- `packages/tichu_table/lib/src/game_session.dart`: `BotSeatReport` (`longestThinkingTime`, `faults`) and `BotReport` (`seats`: one entry for each bot seat by seat number; `resumed`). `GameSession.botReport` is a nullable getter: null for a session that cannot know it.
- `LocalGameSession.botReport` builds the report from `Table.longestBotMove` and `Table.faults` at each call. It caps a thinking time at `botTimeLimit`: a bot that does not answer in time has a fault, and the time limit counts as its thinking time. `faults` counts every bot fault of the seat (timeout and illegal move). `resumed` is true for `LocalGameSession.resume`.
- Nothing of it is saved: the JSON form of the table snapshot and of the bot specification did not change.

**`LocalGameSession.solo` (E02-REQ-07)**

- New parameter `botIds`: seat (1, 2 or 3) to bot id. A seat with no entry gets the random bot, so the calls of the tests before this story mean the same. The bot of seat `s` gets the seed `seed * 4 + s` and the level of its bot id in `botLevels`. Another seat or an unknown bot id throws an `ArgumentError`.
- Story 4 seats one bot id at 2 levels with 2 time budgets. A bot id alone will not name such a level, so story 4 has to widen this parameter.

**App: levels and level screen (E02-REQ-07, E02-REQ-08)**

- `app/lib/bot_levels.dart`: `BotLevel` (level number, bot id, the sentence on how it plays, the declared information), `appBotLevels` ("Random", "Rules"), `defaultBotLevel` ("Rules"), `botSeatPlaces` (left, partner, right = the places and seats 3, 2, 1).
- `app/lib/level_screen.dart`: `LevelScreen(levels:, initial:)`, a route of its own. It ends with the chosen levels at "Start match" and with null at "Back" and at the back button of the phone. It makes no session. `HomeScreen._newMatch` asks the question of E01 first, opens the level screen, and makes the session only after "Start match": a saved match stays until the first snapshot of the new match.
- The remembered choice lives in the state of the home screen (`_HomeScreenState._chosenLevels`), which lives as long as the app runs. No static field.
- `SessionFactory` has a new first parameter: the `BotLevel` of each bot seat, by seat number. `TichuApp` and `HomeScreen` have a new optional parameter `botLevels` (default `appBotLevels`), so a test can show 4 cards.
- A card is a `Material` with the marked look when a seat is chosen in it. In a card the texts lie at the top and the 3 rows at the bottom (each row 30 logical pixels high). The card can scroll, so a low screen with a large font throws no overflow. The screen clamps the text scale at 1.15, as the match screen does.
- INV-2: the line at the bottom shows when every level of the list has the seat view. Else each card shows `informationText` of its level, and the line is gone. `InformationAccess` has one value today, so no test can reach the second branch.
- The button "Back" has less padding than the default (8 in place of 12 at each side), and the gap to "Start match" is 4. With that the German line on what the bots see fits in one line at 568 x 320, as on mock-up 5, also with "Partie starten" (the mock-up had the shorter "Spiel starten").
- Keys: `level-screen`, `level-title`, `level-<level>` (card), `level-<level>-name`, `level-<level>-plays`, `level-<level>-information`, `level-<level>-seat-<place>` (place 3 left, 2 partner, 1 right), `level-information`, `level-back`, `level-start`.

**App: unknown bot (E02-REQ-09)**

- `SavedMatchStore._decode` throws a `FormatException` for a bot holder whose bot id is no key of `botLevels` (the bot ids that `createBot` knows). The path of E01-REQ-39 does the rest.

**App: match result and bot report (E02-REQ-11, E02-REQ-19)**

- `app/lib/match/bot_report.dart`: `botLevelsText` (the line "Bots: ...") and `showBotReport` (the dialog). `app/lib/match/texts.dart`: `botLevelName` (level 0 to 3 to its name, else the bot id) and `thinkingTimeText`. `MatchController.botReport` passes the report of the session on (AD-6).
- The line and the button show only at the end of the match. The button shows only when the session has a report. The 2 buttons lie in a `Wrap`: side by side when they fit, else one under the other.
- The line and the report list the bot seats only. A seat that a human holds (E03) is left out.
- The dialog reads the report of the session at the tap. Its value cells have 8 logical pixels of room on the left, so 2 long level names do not run together ("Suche, stark" in 3 columns breaks into 2 lines).
- Time text: "–" for a bot that was not asked in the session; below 1 ms "< 1 ms"; below 1 s whole milliseconds, rounded down; else seconds with one decimal place and a point, rounded up, in both languages. Rounded up so that a text at a bound of OKR-4 (2 s, 5 s, 10 s) says that the time is not above the bound (review).
- Keys: `bot-levels`, `bot-report`, `bot-report-dialog`, `report-level-<seat>`, `report-longest-<seat>`, `report-faults-<seat>`, `bot-report-resumed`, `bot-report-close`.

**Texts**

- 21 new keys in `app_en.arb` and `app_de.arb`, with the texts of the Design Notes. The 3 time texts (`timeBelowMillisecond`, `timeMilliseconds`, `timeSeconds`) and `resultBots`, `resultBotSeat` are the same in both languages.

**Tests**

- `packages/tichu_table/test/table_test.dart`: the thinking time ends at `botAnswered`; the request to a human has none. `local_game_session_test.dart`: `solo` with named bots (a match to its end against them, with no fault), its argument checks, and the group "bot report": a real bot pace of 1 s with thinking times far below it, a silent and a late bot (fault 1, thinking time = time limit), an illegal move, a resumed session. The pace test fails when `_PacedBotDriver` does not call `botAnswered` (checked one time by hand).
- `app/test/level_screen_test.dart` (new): every row of the matrix for E02-REQ-07 and E02-REQ-08 with no saved match. `app/test/bot_report_test.dart` (new): E02-REQ-11 and E02-REQ-19. `app/test/saved_match_test.dart`: the unknown bot, a saved match with every known bot id, "Back" with a saved match and after "Yes", and one match on a real local session from "Continue" to the bot report. `app/test/layout_test.dart`: the level screen with 2 and 4 levels, the match result and the bot report at 568 x 320 and 800 x 360 in both languages, with the font of a phone.
- Existing tests: `pumpMatch` and each test that starts a match with "New match" now tap "Start match" on the level screen (`startMatch` in `support.dart`). The session factories of the tests take the new first parameter. No expectation of an existing test changed, apart from one added check in the "replace" test of `saved_match_test.dart` (the saved match stays until "Start match").

**Not done, and limits**

- Nothing ran on a phone. OKR-4 on the phone is Q's check (the last row of the story's table).
- No test plays a whole match through the screen with taps. A scripted player plays a whole match against the named bots on the game session (`local_game_session_test.dart`), and the app tests cover the start, the first moves and the end of a match.
- `GameSession` has a new member, so an implementation outside this repository would need `botReport`.

## Plan Change Log

- 2026-12-23, after the review and after PR 9 was open: Q asked for the target points on the screen of a new match ("add the possibility to set the target points when creating a new match"). New requirement E02-REQ-20 in the epic and the story. The frozen block above is as Q approved it and does not hold this requirement.
  - Built by the main session, test first, with no second reader: `app/lib/level_screen.dart` (a menu right of the title, keys `level-target`, `level-target-label`, `level-target-value`, `level-target-<points>`), `app/lib/solo.dart` (`targetPointsChoices` = 250, 500, 1000, 1500, 2000; `NewMatch`, the choice of the player, is the first parameter of the session factory in place of the map of the levels), `app/lib/home_screen.dart` (remembers the target points of the last started match while the app runs), one new text in both languages.
  - The route of the level screen ends with a `LevelChoice` (levels and target points).
  - Tests: `level_screen_test.dart` (the menu and its choices, the new match gets the chosen points, remembered, "Back" keeps nothing, a real local session has the chosen points), `layout_test.dart` (the choice and its menu fit 568 x 320 and 800 x 360 in both languages; the title is still whole).
  - No change outside `app`: the engine and the table took target points before.

## Review Triage Log

Quick review by one reader with no context, on the diff from the baseline revision, 2026-12-23. 9 findings and one remark.

| # | Finding | Verdict | Route | What was done |
|---|---|---|---|---|
| 1 | The epic still lists "different bot levels at one table in the app" as a non-goal, against the new E02-REQ-07. | high | patch | The line is removed from the epic. |
| 2 | E01-REQ-28 ("a random bot at each other seat") is replaced with no record; 2 tests still carry its text. | high | patch | A decision in the Notes of both epics says that E02-REQ-07 replaces the bot seats of E01-REQ-28. The title of the first test of `solo_match_test.dart` names both requirements; the comment in the second test says that its own session seats the random bots. |
| 3 | A thinking time is lost when the table cancels a request after the bot answered (a human calls Tichu or bombs in the wait of the bot pace). | high | patch | Test first (`table_test.dart`, red: time zero). `Table._ask` now takes the time in the moment of `botAnswered`, once for each request, and only while the request is open. |
| 4 | `Table.longestBotMove` holds the bot pace for a bot that never answers; the doc comment and the notes said otherwise. | medium | patch | The doc comment of `Table.longestBotMove` and the Implementation Notes now say what holds. The code stays: the session caps the time at the time limit, and a test demands it. |
| 5 | The time text blurs the bounds of OKR-4 (4.96 s and 5.04 s both "5.0 s"), and a bot that was never asked reads "< 1 ms". | high | patch | Test first. From 1 s the text is rounded up, so "5.0 s" means at most 5 s. A bot with no request reads "–". The fixture of the report tests is 3.9 s in place of 3.94 s. A time of 10.0 s with a fault is still told apart from one without by the fault count. |
| 6 | The bot report dialog does not clamp the text scale as the match screen and its other dialog do. | high | patch | Test first (red: scale 2.0). The dialog clamps at 1.15. |
| 7 | `newSoloSession` passes only the bot id, so the level number and the information access of a `BotLevel` are dropped; 2 levels of one bot id would be seated as one. | high | defer | Not reachable with the 2 levels of this story; a test demands that each offered level has the level number of its bot id. New entry in `deferred-work.md` for story 4. |
| 8 | `tickets.toml`: the verify line of story 4 still reads the thinking time "on each match result"; entry 2 lacks the mock-ups reference. | high | patch | Both lines corrected. |
| 9 | New timing tests have tight wall-clock bounds (30 ms). | medium | patch | Wider bounds in the 3 new tests: a hold of 400 ms with a bound of 200 ms; a time limit of 150 ms with a late answer at 250 ms; 500 ms against a pace of 1 s. The loop with no guard of its own stays: the test timeout ends it, as in the tests of E01. |
| 10 | No agent instruction file exists in the repository. | high | rejected | True, and no finding on this change. |

## Design Notes

A starting point; the implementer owns the design and says in the Implementation Notes where it differs.

- Texts (English / German). Title: "New match: which bot in which seat?" / "Neue Partie: welcher Bot an welchem Platz?". Levels: "Random" / "Zufall" with "Plays any move that the rules allow." / "Spielt irgendeinen erlaubten Zug."; "Rules" / "Regeln" with "Plays by fixed rules of thumb." / "Spielt nach festen Faustregeln."; names only for the later levels 2 and 3: "Search" / "Suche", "Search, strong" / "Suche, stark" (the result line needs a name for every level that `createBot` knows). Bottom line: "All bots see only what a player in their seat sees." / "Alle Bots sehen nur, was ein Spieler an ihrem Platz sieht.". Buttons: "Back" / "Zurück", "Start match" / "Partie starten". Result: "Bots: Left Rules · Partner Rules · Right Rules" / "Bots: Links Regeln · Partner Regeln · Rechts Regeln"; "Bot report" / "Bot-Bericht"; rows "Level" / "Stufe", "Longest move" / "Längster Zug", "Faults" / "Fehler"; "Close" / "Schliessen"; after "Continue": "Counted since \"Continue\"." / "Gezählt seit «Weiterspielen».".
- The level of a holder is `spec.level`; the name comes from the level, not from the bot id (story 4 seats one bot id at 2 levels).
- Level screen: a route of its own or a widget on the home route. It gets the list of levels as an argument, so a test can show 4 cards. The radio rows in a card are plain tappable rows with a radio icon, as in the mock-up; a card with a chosen seat has the marked look.
- Order of the seats everywhere: Left, Partner, Right (as the player sees them from left to right). Left is seat 3, Partner seat 2, Right seat 1 for the player at seat 0.
- Bot report through the session: one small value type in `tichu_table`, and a nullable getter on `GameSession`. The fake session of the app tests gets a settable report.
- Thinking time: measure around the call of the bot (`Bot.chooseMove`), not around the paced driver. A `Stopwatch` is fine: the value is shown and never read for a decision.
- The remembered choice lives in the state of the app (not in a static field that leaks between tests).

## Verification

Environment: run `export PATH=/opt/flutter-sdk/flutter/bin:$PATH` in every shell call; resolve with `flutter pub get` at the repository root (plain `dart pub get` fails). Do not commit and do not push. Stage nothing with `git add .` or `git add -A`. Never run `git fetch --depth`. Run one test file at a time while you work, and the whole suites at the end.

- `dart format --output=none --set-exit-if-changed packages app/lib app/test` -- 0 changed
- `dart analyze --fatal-infos` in `packages/tichu_bots` and `packages/tichu_table` -- no issues
- `dart test` in `packages/tichu_table` (and in `packages/tichu_bots` if a file of it changed) -- all pass
- `flutter analyze` and `flutter test` in `app` -- no issues, all pass
- In `packages/tichu_table`: `dart run tichu_table:simulate --matches 1000 --seed 1` -- `finished 1000, failed 0`; save the output at the baseline before the first change and compare with `cmp`
- In `packages/tichu_table`: `dart run tichu_table:simulate --matches 1000 --seed 1 --team-a heuristic --team-b random --min-win-rate 55` -- the same lines as at the baseline, exit code 0

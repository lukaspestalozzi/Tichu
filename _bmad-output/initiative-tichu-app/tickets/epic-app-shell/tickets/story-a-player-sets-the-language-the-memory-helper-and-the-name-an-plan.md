---
title: 'A player sets the language, the memory helper and the name, and reads the app log'
type: feature
ticket: '2'
created: '2026-12-24'
status: built
baseline_revision: '64f1ad331f7b0f6fe8fbeafefc59a7ec502cdc47'
route: full
route_source: auto
risk: medium
review: quick
review_source: pinned
lenses_ran: [quick]
review_loop_iteration: 0
context:
  - _bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md
  - _bmad-output/initiative-tichu-app/tickets/epic-ui-overhaul/design/DESIGN.md
  - _bmad-output/initiative-tichu-app/tickets/epic-ui-overhaul/design/EXPERIENCE.md
  - _bmad-output/initiative-tichu-app/deferred-work.md
  - _bmad-output/initiative-tichu-app/tickets/epic-app-shell/epic-app-shell.md
  - _bmad-output/initiative-tichu-app/tickets/epic-app-shell/tickets/story-a-player-sets-the-language-the-memory-helper-and-the-name-an.md
---

<frozen-after-approval reason="human-owned intent — do not modify unless human renegotiates">

## Intent

**Traces:** E04-REQ-09, E04-REQ-10, E04-REQ-11, E04-REQ-12, E04-REQ-13, E04-REQ-14, E04-REQ-15, E04-REQ-16, E04-REQ-17, E04-REQ-18, E04-REQ-19, E04-REQ-20, E04-REQ-26, E04-REQ-27, E04-REQ-28, INV-2, INV-7

**Problem:** The app has no settings screen. The language is always that of the phone, the memory helper is always on, the player name can be given one time only, and nobody can read the app log on a phone. The match result names a search bot without its limits, and the line of "Search, strong" says "with more time", which the player can make false.

**Approach:** A text button on the home screen opens a settings screen on paper with 4 lines: language, memory helper, player name, app log. A change is stored at once through the settings store of story 1, which now tells its listeners, so the app changes its language in the next frame. The match screen gets the switch of the memory helper as a value. A log screen shows the app log and copies it. The level texts get the limits.

Q said on 2026-12-24 "merge and continue. i will test everything at the end". The plan is approved by the main session under that word; the Notes of the story mark its choices as assumptions, and Q gets rendered images of the new screens with the pull request.

## Boundaries & Constraints

**Always:** INV-7: every text for the player is in `app_en.arb` and in `app_de.arb`, German with Swiss spelling (ss, never ß). INV-2: the line on what the bots see stays where it is. The look follows `DESIGN.md`: wood and white paper, at most one ochre button on a screen, no icon next to a word, text of 16 or larger at 360 high and 14 or larger at 320 high. Both new screens and every changed line fit 568 x 320 in German and 800 x 360 in English with no overflow. The storage and the clipboard are outside systems: a call that throws costs only that action, with one log line or one line on the screen. `lib/match/` imports neither the settings nor the storage (AD-6).

**Never:** No match choices (bot levels, limits, target points) on the settings screen. No change of when the match choices are stored. No change of the stored form of the settings or of the player record, and no new schema version. No change of the rules of a player name or of the name sheet at the first table. No change of the link test or of its log. No build number, signing key or app id (story 4.3). No translation of the log lines. No new package dependency. No way to the settings from a match or from a table.

## I/O & Edge-Case Matrix

| ID | Scenario | Input / State | Expected Output / Behavior | Error Handling |
|----|----------|--------------|---------------------------|----------------|
| E04-REQ-10 | Way to the settings | The home screen in each of its states (saved match or none, table entry, link test) | A text button "Settings" opens the settings screen; nothing on the home screen is cut or overlaps | A tap before the settings are read waits for them, as "New match" does |
| E04-REQ-11, E04-REQ-12 | Choose a language | English phone, the player chooses "Deutsch" | The settings screen is German in the next frame; "Back" shows a German home screen | No error expected |
| E04-REQ-09, E04-REQ-26 | Language after a restart | "Deutsch" chosen; a new app on the same storage, English phone | German home screen; "Deutsch" is the chosen line | A storage that fails at the read: phone language |
| E04-REQ-11, E04-REQ-13 | Phone language | The choice "Phone language" on a phone set to German, English, French; also chosen after "Deutsch" | German, English, English; the stored language is null | No error expected |
| E04-REQ-14, E04-REQ-09 | Switch | The player switches the memory helper off; a new app on the same storage | The switch is off | A write that throws: the choice holds for this run, one log line |
| E04-REQ-15 | Helper off, solo | Memory helper off, 2 finished tricks, tap on "Tricks" | The last finished trick only: no button to another trick, no "What is still out?" | No finished trick yet: the sheet says so as today |
| E04-REQ-15 | Helper off, table | Memory helper off, a match at a Bluetooth table, tap on "Tricks" | As in the solo match | No error expected |
| E04-REQ-15 | Helper on | Memory helper on | The sheet "Tricks" as before this story | No error expected |
| E04-REQ-16 | Name line | No stored name; a stored name | "No name yet" or the name; "Change" opens the name sheet with the stored name in the field | A name of 0 or 17 characters: the button of the sheet is off |
| E04-REQ-16, E04-REQ-17 | New name | "Anna" changed to "Berta" on the settings screen, then "Create a table" | The settings screen shows "Berta"; the host seat has "Berta"; the player id is unchanged | A write that throws: the screen keeps the old name, one log line |
| E04-REQ-18 | Log screen | An app log with 200 lines; an empty app log | The lines oldest first with the last line in view; or one line that says the log is empty, and "Copy log" is off | No error expected |
| E04-REQ-19 | Copy | Tap on "Copy log" | The clipboard holds every line, one per row, oldest first; the screen says that the log is copied | No error expected |
| E04-REQ-20 | Copy fails | The clipboard throws a `PlatformException` | The screen says that the log was not copied | One log line |
| E04-REQ-27 | Limits on the result | A match with "Search" at 80 deals and 2 s at one seat and "Rules" at another has ended | The line of the bot levels on the match result and the row "Level" of the bot report read "Search (80 deals, 2 s)" and "Rules"; both languages; both fit 568 x 320 | A search bot with no limits in its spec: the level name alone |
| E04-REQ-28 | True level text | "Who sits where?", any limits | The line of "Search, strong" reads "A second search level with its own limits" | No error expected |

</frozen-after-approval>

## Code Map

- `app/lib/settings.dart` -- `Settings` (immutable, `language`, `memoryHelper`, `withMatchChoices`) and `SettingsStore` (`ready`, `loaded`, `settings`, `save`, `written`). The store has no listeners yet.
- `app/lib/app.dart` -- `_TichuAppState` owns the 2 stores and builds `MaterialApp` with `locale: widget.locale` and the `localeListResolutionCallback` of E01-REQ-35. The builder of the tables screen is a closure here.
- `app/lib/home_screen.dart` -- the menu (`_menu`), `_openAfter` (waits for the stores), `_open` (pushes `MatchScreen`, line 206), `_newMatch`, `_continue`, `_playAgain`, `_openTables`.
- `app/lib/level_screen.dart` -- the look of a sheet of paper as a full screen with a title and "Back", and of a radio row: the model for the settings screen. `app/lib/look.dart` -- colours, themes, `showPaper`.
- `app/lib/table/name_sheet.dart` -- `showNameSheet(context)`; `app/lib/player.dart` -- `readPlayerName`, `storePlayerName`, `checkedPlayerName`.
- `app/lib/app_log.dart` -- `AppLog.lines`, `appLog`. `app/lib/link_test/link_test_screen.dart` (`_copy`, line 82) -- the pattern for the clipboard with `PlatformException`.
- `app/lib/match/match_screen.dart` -- `MatchScreen(session, onPlayAgain, table)`; line 938 opens `showMemoryHelper`. `app/lib/match/memory_helper.dart` -- `MemoryHelper` with `_TrickLook` (one finished trick, with buttons to go back and forward) on the left and `CardOverview` on the right. `app/lib/table/tables_screen.dart` line 134 builds the `MatchScreen` of a table.
- `app/lib/match/bot_report.dart` -- `botSeatsOf` (level name from `spec.level`), `botLevelsText`; `app/lib/match/texts.dart` -- `botLevelName`; `app/lib/bot_levels.dart` -- `budgetText`, `_searchStrongPlays`. A `BotSpec` holds `playouts` (the deal limit) and `budget`.
- `app/lib/l10n/app_en.arb`, `app_de.arb` -- `levelSearchStrongPlays` ("Like Search, with more time"), `resultBotSeat`, `linkTestCopyLog`. After a change run `flutter gen-l10n` in `app`.
- Tests: `app/test/support.dart` (`TestStorage` with gates, `settle`, `byKey`, `textOf`), `app/test/settings_app_test.dart` (a second app on the same storage), `app/test/layout_test.dart` (sizes 800 x 360 and 568 x 320, `loadPhoneFont`), `app/test/l10n_test.dart`, `app/test/bot_report_test.dart`, `app/test/level_screen_test.dart`, `app/test/table/table_support.dart` (fake radio).
- `/mnt/project-files/tichu/e03/story-4/render_test.dart.txt` -- a widget test that writes screens as PNG files.

## Tasks & Acceptance

**Execution:**
- [x] `app/lib/settings.dart`, `app/test/settings_test.dart` -- `Settings` gets a way to a copy with another language and another switch; `SettingsStore` becomes a `ChangeNotifier` that tells its listeners after the read at the start and after each `save` -- E04-REQ-09, E04-REQ-12.
- [x] `app/lib/app.dart`, `app/test/settings_app_test.dart` -- the app listens to the store and gives `MaterialApp` the stored language; with no stored language it passes `widget.locale` as today -- E04-REQ-12, E04-REQ-13, E04-REQ-26.
- [x] `app/lib/l10n/app_en.arb`, `app_de.arb` -- the new texts, and the new text of `levelSearchStrongPlays` -- INV-7, E04-REQ-28.
- [x] `app/lib/settings_screen.dart` (new), `app/lib/home_screen.dart`, `app/test/settings_screen_test.dart` (new) -- the button "Settings" on the home screen and the settings screen with the language and the switch -- E04-REQ-10, E04-REQ-11, E04-REQ-14.
- [x] `app/lib/settings_screen.dart`, `app/lib/table/name_sheet.dart`, the test file -- the line of the player name and "Change" -- E04-REQ-16, E04-REQ-17.
- [x] `app/lib/log_screen.dart` (new), `app/test/log_screen_test.dart` (new) -- the log screen with "Copy log" -- E04-REQ-18, E04-REQ-19, E04-REQ-20.
- [x] `app/lib/match/match_screen.dart`, `app/lib/match/memory_helper.dart`, `app/lib/home_screen.dart`, `app/lib/app.dart`, `app/lib/table/tables_screen.dart`, tests in `app/test/match_screen_test.dart` and `app/test/table/` -- the switch reaches the match screen as a value, and "Tricks" shows the last trick only when it is off -- E04-REQ-15.
- [x] `app/lib/match/bot_report.dart`, `app/lib/match/texts.dart`, `app/test/bot_report_test.dart` -- the limits beside the level -- E04-REQ-27.
- [x] `app/test/layout_test.dart` -- the 2 new screens, the home screen with the new button, the match result and the bot report with limits, at both sizes in both languages.
- [x] `_bmad-output/initiative-tichu-app/deferred-work.md` -- add one line to the entry on the app log with no screen: the screen exists since this story; what stays open.
- [x] Rendered images for Q: copy the render script to `app/test/`, write PNG files of the home screen, the settings screen (first start; "Deutsch" chosen with a name and the switch off), the name sheet from the settings, the log screen (with lines, after "Copy log"), "Tricks" with the helper off, and the match result with limits, each in English at 800 x 360 and in German at 568 x 320, to `/mnt/project-files/tichu/e04/story-2/`. Delete the copy of the script: it is not committed.

**Acceptance Criteria:**
- E04-REQ-12: WHEN the player chooses a language, every text on the screen shall be in that language after one pump of the test.
- E04-REQ-26: WHEN a new app starts on a storage with a stored language and switch, the app shall use both once the store has read them.
- E04-REQ-15: WHILE the memory helper is off, the sheet "Tricks" shall hold neither `CardOverview` nor a button to another trick.
- E04-REQ-19: WHEN the player taps "Copy log", the clipboard shall hold `appLog.lines` joined with new lines.
- Older tests: every test of the app that exists before this story shall pass with no change of an expectation, apart from the text of `levelSearchStrongPlays` and the level texts of E04-REQ-27 for a search bot.
- AD-6: `lib/match/` shall import neither `settings.dart` nor `storage.dart`.
- INV-7: `app_en.arb` and `app_de.arb` shall hold the same keys, and no Dart file shall hold a text for the player.

## Implementation Notes

Decisions:

- "Settings" on the home screen has 2 places. From 800 wide (inside the safe area) it is in the top right corner. On a narrower phone the full menu reaches the top and leaves no room there, so the button is at the top, directly left of the menu. A phone always has one of the two. Tested at 568, 640, 800 and 915 wide, with a large font too.
- The new line of "Search, strong" did not fit "Who sits where?" on one line, and the older layout tests demand one line and no scrolling. 3 changes in `level_screen.dart` and the German text: the column of the level is 222 wide in place of 214 on a narrow phone; the line gets smaller only with a large font of the phone (14.3 or larger at 568 wide, by calculation from the measured width); the German text is "Zweite Suchstufe mit eigenen Grenzen", without "Eine" of the story's assumption. The English text is the one of the frozen matrix.
- The line of the bot levels on the match result was 13 high. It is now 16, or 14 on a phone lower than 360 (`smallestText` in `match/styles.dart`, also used by the 2 new screens), with and without limits.
- The space between the number and "s" in "Search (80 deals, 2 s)" is a no-break space: "2" and "s" stood on 2 lines before.
- "Continue" waits for the settings too, as "New match" does: else a fast tap would open the match with the memory helper on (E04-REQ-26).
- The round result has a button "Tricks" of its own (`result_view.dart`, not in the Code Map). It gets the switch as well.
- "Change" waits for the read of the name, so the field always holds the stored name. The line is empty until then.
- The limits stand beside the level only on the match result and on the bot report, as the story says. The seat sheet and the lines of a table are as before.
- The room for the build number (story 4.3) is at the left of "Back".

Files: `app/lib/` `settings_screen.dart` (new), `log_screen.dart` (new), `settings.dart`, `app.dart`, `home_screen.dart`, `level_screen.dart`, `table/name_sheet.dart`, `table/tables_screen.dart`, `match/` `match_screen.dart`, `memory_helper.dart`, `result_view.dart`, `bot_report.dart`, `texts.dart`, `styles.dart`, `l10n/app_en.arb`, `l10n/app_de.arb`; `app/test/` `settings_screen_test.dart` (new), `log_screen_test.dart` (new), `settings_test.dart`, `settings_app_test.dart`, `bot_report_test.dart`, `who_played_what_test.dart` (the tests of "Tricks", in place of `match_screen_test.dart`), `layout_test.dart`, `l10n_test.dart`, `support.dart`, `table/table_match_test.dart`, and changed expectations in `level_screen_test.dart`, `saved_match_test.dart`, `table/tables_screen_test.dart`; `deferred-work.md`.

Expectations of older tests that changed: the text of `levelSearchStrongPlays` (2 in `level_screen_test.dart`, 1 in `tables_screen_test.dart`) and the levels of search bots with limits on the match result and the bot report (`bot_report_test.dart` "E02-REQ-16", `saved_match_test.dart` "E02-REQ-16, AD-8"). No other.

Tests that I did not see fail first, or not one at a time:

- `settings_test.dart`: 3 tests written together; they failed only because the code did not compile.
- `settings_screen_test.dart`, `log_screen_test.dart`: written together before the screens, first run after them. Afterwards I broke the code in 12 places (11 in the code that these 2 files cover, 1 in `tables_screen.dart`); 11 made a test fail. The 12th was a guard against 2 taps on "Change", which another check already covers: the guard is removed. Not seen failing: the way to the settings in each state of the home screen, the storage that fails at the read, the 2 tests of the memory helper switch, the screen reader, "no stored name", "Anna" to "Berta" and "App log".
- `layout_test.dart`: the tests of the result with limits and of "Tricks" passed at once. The tests of the home screen, the settings screen and the log screen each failed at first and found a real fault: 0.1 of overlap at 800 wide in German, a cut "Phone language" with a large font at 568 wide, and a paper that moved by 1 after "Copy log".
- `l10n_test.dart`: the new test passed at once.
- Seen failing for the right reason: the tests of E04-REQ-15 and E04-REQ-27 and the changed level texts. The table test of E04-REQ-15 failed at first because of its own set-up; it was seen failing for the right reason with the switch taken out of `tables_screen.dart`.

Images, in `/mnt/project-files/tichu/e04/story-2/`, each as `en-800x360-<name>.png` and `de-568x320-<name>.png`: `1-home`, `1b-home-saved-match`, `2-settings-first-start`, `3-settings-deutsch-helper-off`, `4-name-sheet`, `5-log`, `6-log-copied`, `7-who-sits-where`, `8-tricks-helper-off`, `9-match-result`, `10-bot-report`. The render script is deleted.

Verified: `flutter analyze` and `dart analyze --fatal-infos` of `tichu_table` with no issue, format clean, full `flutter test` 955 passed. No run on a phone.

## Plan Change Log

- 2026-12-24, after the review (row 2): the Design Notes and the story put "Settings" at the top right of the home screen. With a saved match, the table entry and the link test the menu fills the height of a phone narrower than 800, and the corner then lies over the title. The button is in the corner from 800 wide on and at the top, directly left of the menu, on a narrower phone. Kept: the button costs no line of the menu, and E04-REQ-10 holds on every phone. Q sees both places on the images of the pull request.
- 2026-12-24, by the builder: the German line of "Search, strong" is "Zweite Suchstufe mit eigenen Grenzen" (no "Eine"), so that it fits one line; the English text is the one of the frozen matrix.

## Review Triage Log

Pass 1, 2026-12-24, lens `quick`: 5 findings. high 0, medium 0, low 5, false 0. Routes: 3 patch, 2 reject.

| # | Finding | Verdict | Route | Evidence |
|---|---------|---------|-------|----------|
| 1 | The line of "Search, strong" on "Who sits where?" is drawn smaller with a large phone font, and no test measures how small | low | patch | True: the test with a large font checked only that nothing scrolls. It now measures the drawn size of the line of each level at 568 x 320 in both languages and wants 14 or more. Measured: 14.29 for the English line of "Search, strong", 16.1 for the other levels. The check was seen to fail with a limit of 16.05. No code change. |
| 2 | "Settings" is not at the top right on a phone narrower than 800: it stands at the top, left of the menu | low | patch | True, and disclosed by the builder. The corner has no room there when the menu has its most lines (layout test at 568 wide). E04-REQ-10 holds. The record is corrected: Plan Change Log entry 1 and the assumption in the story. No loopback: no other place meets the story's reason (no line of the menu). |
| 3 | The rule "one test at a time, seen to fail first" was not kept for a large part of the new tests | low | reject | True as a fault of the process, and the builder's notes list it. No defect in the code follows: the builder broke the code in 12 places afterwards and 11 breaks failed a test (the 12th was a guard that is removed), and the reviewer found no test that cannot fail. |
| 4 | A second entry of `deferred-work.md` still ends "The log itself still has no screen; that is E04." | low | patch | True. The entry on the times of OKR-6 has one more sentence: the app log has a screen since this story. |
| 5 | "Change" on the settings screen waits for the read of the name with no time limit | low | reject | True only for a storage that never answers, which also leaves the saved match unread (deferred entry of story 1). `readPlayerName` catches a storage that throws. A limit would need a timer and a rule for a late answer; the plan's boundary names a call that throws. |

Checks by the main session, 2026-12-24: full `flutter test` in `app` 955 pass before the review patches; after them `flutter analyze` no issues and `test/layout_test.dart` (the one test file that changed) 194 pass; format check on the 27 touched Dart files clean; `dart analyze --fatal-infos` in `packages/tichu_table` no issues; `tickets.py trace epic-app-shell` clean; each row of the matrix has a test that ran. No phone has run the story.

## Design Notes

- The home screen: a `TextButton` "Settings" at the top right of the wood, outside the menu column, so the menu keeps its height on a small phone. It opens the screen through `_openAfter` with the settings store.
- The settings screen is a full screen like "Who sits where?": the title "Settings" in Reggae One, "Back" as the one button of the kind "other", no ochre button. Lines, top to bottom: "Language" with 3 choices in one row ("Phone language", "English", "Deutsch"; the 2 names of languages are the same in both arb files); "Memory helper" with a switch and one line of text that says what "Tricks" shows in the state of the switch; "Player name" with the name or "No name yet" and a button "Change"; a button "App log". Leave room for one more line of text at the bottom (the build number of story 4.3). Use the radio look of the level screen and the colours of `look.dart`; a switch that is on is `ochreDark`, as a chosen radio.
- The screen reads and writes through the store: `store.save(store.settings.with…)`. It is a `ListenableBuilder` on the store, so it also shows a late read.
- The language: `MaterialApp.locale` is `Locale(language)` for a stored language, else `widget.locale`. In a test `widget.locale` or the test value of the platform dispatcher stands for the phone.
- Until the store has read the settings the app shows the phone language (assumption of the story). Do not hold back the first frame.
- The name: `showNameSheet(context, initial: name)`; the sheet without `initial` is unchanged. The settings screen reads the name with `readPlayerName` when it opens and stores with `storePlayerName`, both with `log: appLog.add`. It needs the `AppStorage` of the app. The tables read the name at each `open`, so E04-REQ-17 needs no change in `table/`.
- The log screen is a full screen on paper: title "App log", the lines in a scroll view that starts at its end, "Copy log" (main button when the log has lines, off when it is empty), "Back", and under them one line with the result of the copy. The lines are not translated. Copy as the link test does it: `Clipboard.setData`, `on PlatformException`.
- The memory helper: `MatchScreen` gets `memoryHelper` (default true); the home screen passes `settings.memoryHelper` for a new match, a continued match and "Play again"; the tables screen gets the value from the closure in `app.dart`. `MemoryHelper` with the helper off shows the trick look alone, at the last finished trick, with no step buttons and a narrower sheet. The button "Tricks" stays in both states.
- The limits: one arb text with the level name, the deals and the time ("{level} ({deals} deals, {time})"; German "{level} ({deals} Verteilungen, {time})"), the time with `budgetText`. It is used where `botSeatsOf` builds the level text, for a spec with both limits. The line of the result may wrap to 2 lines on a narrow phone; it must not shrink below the smallest text size.

## Verification

**Commands:**
- `cd app && flutter gen-l10n && flutter analyze && flutter test` -- expected: no issues, all pass
- `dart format --output=none --set-exit-if-changed <touched files>` -- expected: exit 0
- `cd packages/tichu_table && dart analyze --fatal-infos` -- expected: no issues (no package file changes)

**Environment:**
- Flutter is at `/opt/flutter-sdk/flutter`: start every shell command with `export PATH=/opt/flutter-sdk/flutter/bin:$PATH`. `flutter pub get` runs at the repo root (a plain `dart pub get` fails). The machine has 4 cores and no Android SDK or Xcode: no device build.
- Import `package:material_ui/material_ui.dart`, as the other screens do.
- A widget test never awaits a future of a controller or of a store: use the helpers of `app/test/support.dart` and `app/test/table/table_support.dart` (`settle`). Use `tester.getRect`, not `getSize`, for a size on the screen.
- Format only the files you touched; never `dart format .` at the repo root.
- One test at a time: write it, see it fail for the right reason, make it pass. Never skip, weaken or delete a test to get green. Do not commit, do not push, do not run `git add`.
- The full `flutter test` takes about 6 minutes: while you work, run the files you touched; run the full suite one time at the end.
- `/mnt/project-files/` is a network mount: put a trailing slash on its path, never search the whole folder, and read a file again about 10 seconds after you wrote it.
- Append to `## Implementation Notes` of this plan: decisions, files touched, surprises, each test you did not see fail first, and the list of the images you wrote.

**Manual checks (if no CLI):**
- On a phone, by Q at the end: the line "Verify" of the story.

---
title: 'The app remembers the match choices and the player after a restart'
type: feature
ticket: '1'
created: '2026-12-24'
status: built
baseline_revision: '53546d0d761b5a0047bb4240ee1f8ae63ef98ffc'
route: full
route_source: auto
risk: low
review: quick
review_source: pinned
lenses_ran: [quick]
review_loop_iteration: 0
context:
  - _bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md
  - _bmad-output/initiative-tichu-app/tickets/epic-app-shell/epic-app-shell.md
  - _bmad-output/initiative-tichu-app/tickets/epic-app-shell/tickets/story-the-app-remembers-the-match-choices-and-the-player-after-a-restart.md
  - _bmad-output/initiative-tichu-app/deferred-work.md
---

<frozen-after-approval reason="human-owned intent — do not modify unless human renegotiates">

## Intent

**Traces:** E04-REQ-01, E04-REQ-02, E04-REQ-03, E04-REQ-04, E04-REQ-05, E04-REQ-06, E04-REQ-07, E04-REQ-08, INV-7

**Problem:** The home screen keeps the bot level of each seat, the limits of the search levels and the target points only while the app runs, so every start of the app shows "Rules", the preset limits and 1,000 points again. The player id and the player name are stored as bare text with no schema version, against the storage rule of the spine.

**Approach:** One stored value holds the settings as JSON with a schema version: the match choices, and the first-start values of the language and of the memory helper for story 2. A settings store reads it at the start of the app and writes it at "Start match". The player id and the player name move into one stored player record with a schema version.

Q said on 2026-12-24 "merge and continue. i will test everything at the end". The plan is approved by the main session under that word; the Notes of the story mark its choices as assumptions.

## Boundaries & Constraints

**Always:** INV-7: the story adds no text for the player. A stored value is input from outside the program: every read checks it, and a value that is unreadable is deleted with one log line (AD-8, spine Storage). The storage is an outside system: a read or a write that throws costs only the memory of the choice, with one log line, and no screen waits for it for ever. Log lines go to the callback that the caller passes in.

**Never:** No settings screen, no way to change the language or the memory helper, no use of the stored language (story 4.2). No change of what "Who sits where?" offers or how it looks. No change of the saved solo match, the rejoin record, the table protocol or a schema of a package. No read of the old bare values `player_id` and `player_name`. No store at "Play again", at "Back" or at a tap on "Who sits where?". No target points of a Bluetooth table from the settings. No signing key, app id or build number (story 4.3). No new package dependency.

## I/O & Edge-Case Matrix

| ID | Scenario | Input / State | Expected Output / Behavior | Error Handling |
|----|----------|--------------|---------------------------|----------------|
| E04-REQ-01, E04-REQ-02 | Start, restart | "Search" left, "Random" partner, "Search" with 80 deals and 2 s, 500 points, "Start match"; then a new app on the same storage | "Who sits where?" shows these levels, limits and points | No error expected |
| E04-REQ-01 | No start | Changed choices, then "Back"; a new app | The choices of the last started match | No error expected |
| E04-REQ-01 | "Play again" | Stored "Search" left; a continued match with "Random" left ends, "Play again"; a new app | "Search" left | No error expected |
| E04-REQ-02, E04-REQ-04 | Early tap | "New match", "Play with friends" or "Back to the table" before the storage has answered | The screen opens with the stored values, never with first-start values in their place | A read that throws: first-start values, one log line |
| E04-REQ-03 | First start | Empty storage | "Rules" at each bot seat, preset limits, 1,000 points; phone language; memory helper on | No error expected |
| E04-REQ-04 | Limits at a table | Stored 80 deals and 2 s for "Search"; a new app creates a table | The level "Search" of the table has 80 deals and 2 s | No error expected |
| E04-REQ-05 | Stored form | A started match; a name given at a table | The settings and the player record are JSON with a schema version each; this build writes no `player_id` and no `player_name` | No error expected |
| E04-REQ-06 | Unreadable settings | No JSON; another shape; schema 2; target points, a deal limit or a time limit that the menus do not offer; a language or a switch of a wrong type | Deleted, one log line, first-start values; the next "Start match" stores settings again | A delete that throws: one more log line |
| E04-REQ-07 | Unknown level | A level number at one seat that the app does not offer | "Rules" at that seat; every other value as stored; nothing deleted | No error expected |
| E04-REQ-08 | Unreadable player record | No JSON; schema 2; an id that is no player id | Deleted; a new player id; the next table asks for the name | No error expected |
| E04-REQ-08 | Name that is no name | A good id, a name of 0 or 17 characters | The id stays; the name counts as none | No error expected |
| E04-REQ-05 | Player after a restart | A name given at the first table; a new app on the same storage creates a table | No name sheet; the same player id and name | No error expected |

</frozen-after-approval>

## Code Map

- `app/lib/storage.dart` -- the keys and `AppStorage`, `MemoryStorage`. Add the keys of the settings and of the player record; the keys `playerIdKey` and `playerNameKey` go.
- `app/lib/saved_match.dart` -- `SavedMatchStore`: the pattern to follow for a store (`ready`, `loaded`, a write queue, `_log`, `dispose`, a late read that does not replace a newer value).
- `app/lib/table/rejoin.dart` -- the pattern for a small JSON record with `schema`, `_decode`, delete of an unreadable value with a log line.
- `app/lib/home_screen.dart` -- `_chosenLevels`, `_levels`, `_targetPoints` (lines 87 to 100) are what the app forgets; `_newMatch` reads and sets them and already waits for `savedMatch.ready`; `_openTables` passes `_levels` to the tables; `_playAgain` must stay as it is. `_offerRejoin` opens the tables too.
- `app/lib/app.dart` -- `_TichuAppState` owns `SavedMatchStore` (made in `initState`, replaced in `didUpdateWidget`, disposed); the settings store lives the same way and goes to `HomeScreen`. `TichuApp.botLevels` are the levels that the app offers.
- `app/lib/bot_levels.dart` -- `BotLevel` (`level`, `hasLimits`, `withLimits`), `appBotLevels`, `defaultBotLevel`, `botSeatPlaces`, `searchDealsChoices`, `searchBudgetChoices`. `app/lib/solo.dart` -- `targetPointsChoices`, `soloTargetPoints`.
- `app/lib/level_screen.dart` -- `LevelScreen(levels, initial, targetPoints)` and `LevelChoice` (`levels`, `targetPoints`, `offered`). Not changed.
- `app/lib/player.dart` -- `playerId`, `readPlayerName`, `storePlayerName`, `checkedPlayerName`. Callers: `table/table_controller.dart` (lines 309, 310, 328), `link_test/link_test_controller.dart` (line 635).
- `app/lib/app_log.dart` -- `appLog.add`, the log callback of the app.
- Tests that seed or read the 2 old keys: `app/test/player_test.dart`, `test/table/table_support.dart` (line 48), `table_controller_test.dart`, `tables_screen_test.dart`, `table_match_test.dart`, `rejoin_test.dart`, `link_test/link_test_controller_test.dart`, `link_test/link_test_screen_test.dart`. `app/test/saved_match_test.dart` has `SlowStorage` and `FailingStorage`.

## Tasks & Acceptance

**Execution:**
- [x] `app/lib/storage.dart` -- add the 2 new keys with a comment each, remove the 2 old ones -- one place for the keys.
- [x] `app/lib/settings.dart` (new), `app/test/settings_test.dart` (new) -- the settings as a value with its first-start values, its JSON form with `schema` 1 and a strict decode; the rule for an unknown level; the levels of the app with the stored limits -- E04-REQ-03, 05, 06, 07. Tests first, one row of the matrix at a time.
- [x] `app/lib/settings.dart`, `app/test/settings_test.dart` -- the settings store: reads at its start, `ready` and `loaded`, the current settings, one call that takes new settings and writes them in order, delete of an unreadable value, log lines, a storage that throws -- E04-REQ-06 and the row "Early tap".
- [x] `app/lib/app.dart`, `app/lib/home_screen.dart` -- the app owns one settings store; the home screen reads the match choices from it, waits for its read before "Who sits where?" and before the tables open, and stores at "Start match" -- E04-REQ-01, 02, 04.
- [x] `app/test/home_screen_test.dart` or `app/test/settings_app_test.dart` (new) -- widget tests of the rows "Start, restart", "No start", "Play again", "Early tap", "Limits at a table" (fake radio) -- proof on the screens.
- [x] `app/lib/player.dart`, `app/test/player_test.dart` -- the player record as JSON with `schema` 1 behind the 3 functions that exist; tests first -- E04-REQ-05, 08.
- [x] the tests of the Code Map that seed or read the old keys -- seed and read the record through one helper; no other expectation changes -- the old keys are gone.
- [x] `_bmad-output/initiative-tichu-app/deferred-work.md` -- mark the entry on the player id and name with no schema version as resolved -- the debt is paid.

**Acceptance Criteria:**
- E04-REQ-01: WHEN the player taps "Start match", the storage shall hold the settings with the match choices of the screen before the next start of the app.
- E04-REQ-02: WHEN a new app on the same storage opens "Who sits where?", the screen shall show the stored match choices.
- E04-REQ-06: IF the stored settings are unreadable, THEN the app shall delete them and write one log line.
- Solo match and tables: The tests of the app that exist before this story shall pass with no change of an expectation, apart from the seeding and reading of the 2 old keys.
- AD-6: `lib/match/` shall import neither the settings nor the storage.

## Implementation Notes

Decisions:

- `Settings` holds level numbers. A stored number that the app does not offer stays in the value and in the storage; `Settings.seatsFrom` shows "Rules" for it (E04-REQ-07).
- `limits` holds every search level at each "Start match", not only the changed ones. A search level with no entry has its preset limits, as the sketch in the Design Notes shows it.
- A stored language is null, "en" or "de" (the languages of the app). Another one makes the settings unreadable.
- The settings store waits 5 s for the read (`SettingsStore.readLimit`). No answer counts as a read that throws: first-start values, one log line. "No screen waits for it for ever" asks for it. "New match" also waits for the saved match, whose read has no such limit (older than this story).
- A failure of the settings storage goes to the log only, not to `FlutterError` as in `SavedMatchStore`: the frozen part says one log line.
- A tap on the home screen that waits for the storage blocks a second tap, and the offer of a table does not come up over it (the player was faster, as before). A player who goes to another screen in the meantime stays there.
- The 3 functions of `player.dart` take an optional `log`. The 2 controllers pass theirs, one argument at each of 4 calls: the frozen part demands a log line for a deleted record, against "the 2 controllers do not change" in the Design Notes.
- `playerId` and `readPlayerName` do not throw when the storage fails: the player gets an id until the next call, no name, and a log line. After a read that throws nothing is written, so a stored record is not lost.
- A name of a wrong type in the player record counts as a name that is no name: the id stays.

Files: `app/lib/` `settings.dart` (new), `storage.dart`, `player.dart`, `app.dart`, `home_screen.dart`, `table/table_controller.dart`, `link_test/link_test_controller.dart`; `app/test/` `settings_test.dart` (new), `settings_app_test.dart` (new), `player_test.dart`, `saved_match_test.dart`, `support.dart` (`playerText`, `storedPlayer`, `TestStorage`), and the seeding and reading of the old keys in `table/` and `link_test/`; `deferred-work.md`.

Surprises:

- One expectation outside the 2 old keys had to change. `saved_match_test.dart`, "the app as it starts on a phone reads and writes the saved match with shared_preferences", demanded that the storage holds only the saved match after "Start match". E04-REQ-01 stores the settings there, so it now demands exactly these 2 keys.
- `RecordingStorage` in `saved_match_test.dart` refuses every key but the saved match with an `expect` inside `write`. The settings store catches that failure and logs it, so these tests pass, and their storage never holds settings. The builder left it as it was. The main session changed it after the build: the helper now passes the settings key through to the storage inside it and checks every other key as before (see row 4 of the Review Triage Log).

Tests that I did not see fail first, or not one at a time:

- `settings_test.dart`: the cases of E04-REQ-06 were written together and seen failing together, before the strict decode. "A write that throws" and "the writes go to the storage one after the other" were written after the code and seen failing with the queue taken out.
- `player_test.dart`: the tests of the record were written together; those of unreadable values and of a failing storage were seen failing. "The id and the name are one JSON value" and "a name with no record before it" passed at once; with a new id at each stored name the file had 9 failures, but I did not check these 2 by name.
- `settings_app_test.dart`: written together. Seen failing on the old home screen, except the 2 tests of the player record and the AD-6 test, which passed at once. "Back stores nothing" failed at first for other reasons (no read of the settings, then a row off the screen with the test font), not for a store at "Back". "Play again" was seen failing with a store in `_playAgain`; the 2 taps on "New match" and the offer of a table with the guard taken out.

Verified: `flutter analyze` and `dart analyze --fatal-infos` of `tichu_table` with no issue, format clean, full `flutter test` 892 passed. No run on a phone.

## Plan Change Log

- 2026-12-24, after the review (row 1): the Design Notes said that limits of a level number that the app does not offer make the settings unreadable. Every "Start match" stores limits for each search level, so a later build with one search level less would have deleted the stored settings of every player and never reached E04-REQ-07. The decode now passes such limits over. Kept: the strict decode of every other value, and the limits of a level that the app offers.
- 2026-12-24, after the review (row 4): the acceptance line "no change of an expectation, apart from the seeding and reading of the 2 old keys" was too narrow. "Start match" now stores the settings (E04-REQ-01), so 2 places in `saved_match_test.dart` changed: the expected keys of the storage after a started match, and the helper `RecordingStorage`. No expectation on the saved match changed.

## Review Triage Log

Pass 1, 2026-12-24, lens `quick`: 8 findings. high 0, medium 1, low 7, false 0. Routes: 5 patch, 1 defer, 2 reject. Patches by the main session; rows 1 and 2 with a test that was written first and seen to fail.

| # | Finding | Verdict | Route | Evidence |
|---|---------|---------|-------|----------|
| 1 | E04-REQ-07 cannot hold when the level that a build no longer offers is a search level: its stored limits make the whole value unreadable | low | patch | True: `_limitsFrom` threw for a key that is no offered level with limits, and `withMatchChoices` stores a key for each search level. No build of today is hit. New test "limits of a level that the app does not offer, or that has no limits, are passed over" failed first; `_limitsFrom` now goes on to the next entry. 3 cases left the list of unreadable values. Plan Change Log entry 1. |
| 2 | A stored `"language": ""` throws an `AssertionError` in debug builds, `ready` completes with an error and the home screen stays blocked | medium | patch | Reproduced with a new case in the list of unreadable values (`Failed assertion: line 2912` of `Locale`). The decode now compares language codes and builds no `Locale`. A release build was not hit. With this, `ready` has no path to an error again, so `_openAfter` needs no `finally`. |
| 3 | "New match" waits for ever when the storage never answers, because the read of the saved match has no limit; while it waits the rejoin offer and a tap on "Play with friends" are dropped. Also: `loaded` is true after a failed read, against its doc | low | defer | The wait for `SavedMatchStore.ready` with no limit is at the baseline (`home_screen.dart` line 217 of 53546d0). A storage that never answers also gives no rejoin record and no table. Entry in `deferred-work.md`. The doc of `loaded` is corrected. That a "Start match" after a failed read replaces settings that are still stored is the rule of the plan: a storage that fails costs the memory of the choice. |
| 4 | The acceptance line "no change of an expectation" is broken twice in `saved_match_test.dart`, and the Implementation Notes say the opposite about `RecordingStorage` | low | patch | True. Both changes follow from E04-REQ-01: a started match stores the settings. Before the change of the helper its `expect` failed inside the write queue of the settings store, which caught it, so about 17 tests ran with a hidden failed check and a log line. The helper still checks every key but the settings key. Notes corrected, Plan Change Log entry 2. No loopback: the code is as the intent wants it, only the acceptance line was too narrow. |
| 5 | After a storage fault the player id of the running table can differ from the stored one | low | reject | True as a chain: `playerId` returns an id that is not stored when the read or the write throws, and a later `storePlayerName` stores another one. It needs a read or write of `shared_preferences` that throws one time and works the next, which the plugin does not do in normal use (it reads from its cache). The fix needs the id as a new parameter of `storePlayerName`. At the baseline the same fault threw out of `TableController.open`. |
| 6 | The "Rules" fallback of `seatsFrom` returns the global `defaultBotLevel`, not an entry of the levels it got | low | reject | True only for a list of levels that does not hold the const `rulesBotLevel`. The app offers `appBotLevels`, where "Rules" has no limits, so `levelsFrom` returns that same object. Other lists exist in tests only. |
| 7 | The app can write settings that it then rejects, if a preset of a level is not on the menus | low | reject | Not reachable: the presets (40 deals, 1 s, 200 deals, 4 s) are on the menus. The tests of the restart read stored presets back (`storedForm` holds 200 deals and 4 s for level 3), so a preset that leaves a menu fails them. |
| 8 | The open entry on the phone backup in `deferred-work.md` still names `playerIdKey`, which this change removes | low | patch | True. The entry now names `playerRecordKey`. |

Checks after the review patches, 2026-12-24, by the main session: `flutter analyze` in `app` no issues; `flutter test` in `app` 891 pass (892 before the review: 3 cases left the list of unreadable values, 1 case and 1 test are new); format check on the 19 touched Dart files clean; `dart analyze --fatal-infos` in `packages/tichu_table` no issues; `tickets.py trace epic-app-shell` clean. No phone has run the story.

## Design Notes

- The settings are one immutable value. A sketch of the stored text, not a contract for names:
  ```json
  {"schema":1,"language":null,"memoryHelper":true,
   "seatLevels":[2,1,1],"limits":{"2":{"deals":80,"budgetMs":2000}},
   "targetPoints":500}
  ```
  `seatLevels` follows `botSeatPlaces`. A level is stored by its level number, limits by the level number of their search level. `language` is null for the phone language.
- The decode is strict: a missing key, a wrong type or a value outside the choices of the menus makes the whole value unreadable. The one soft rule is the unknown level number at a seat (E04-REQ-07). Limits of a level number that the app does not offer, or of a level with no limits, are passed over (changed after the review, see the Plan Change Log).
- The store follows `SavedMatchStore`: a read at the start, a queue for the writes, never an error out of `ready`. It needs no listeners in this story; story 4.2 adds them when the language can change.
- The home screen keeps no copy of the match choices: it reads them from the store when it opens a screen.
- The player record keeps the 3 functions of `player.dart`, so the 2 controllers do not change. A read and a write of the record are not atomic; the controllers call them one after the other.

## Verification

**Commands:**
- `cd app && flutter analyze && flutter test` -- expected: no issues, all pass
- `dart format --output=none --set-exit-if-changed <touched files>` -- expected: exit 0
- `cd packages/tichu_table && dart analyze --fatal-infos` -- expected: no issues (no package file changes; a check that nothing leaked)

**Environment:**
- Flutter is at `/opt/flutter-sdk/flutter`: start every shell command with `export PATH=/opt/flutter-sdk/flutter/bin:$PATH`. `flutter pub get` runs at the repo root (a plain `dart pub get` fails). The machine has 4 cores and no Android SDK or Xcode: no device build.
- Import `package:material_ui/material_ui.dart`, as the other screens do. No arb file changes in this story.
- A widget test never awaits a future of a controller or of a store: use the helpers of `app/test/support.dart` and `app/test/table/table_support.dart` (`settle`).
- Format only the files you touched; never `dart format .` at the repo root.
- One test at a time: write it, see it fail for the right reason, make it pass. Never skip or weaken a test. Do not commit, do not push, do not run `git add`.
- The full `flutter test` takes about 6 minutes: while you work, run the files you touched; run the full suite one time at the end.
- Append to `## Implementation Notes` of this plan: decisions, files touched, surprises, and each test you did not see fail first.

**Manual checks (if no CLI):**
- On a phone, by Q at the end: the line "Verify" of the story.

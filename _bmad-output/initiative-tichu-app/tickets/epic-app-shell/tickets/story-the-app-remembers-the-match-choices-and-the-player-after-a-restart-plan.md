---
title: 'The app remembers the match choices and the player after a restart'
type: feature
ticket: '1'
created: '2026-12-24'
status: ready-for-dev
baseline_revision: '53546d0d761b5a0047bb4240ee1f8ae63ef98ffc'
route: full
route_source: auto
risk: low
review: quick
review_source: pinned
lenses_ran: []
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
- [ ] `app/lib/storage.dart` -- add the 2 new keys with a comment each, remove the 2 old ones -- one place for the keys.
- [ ] `app/lib/settings.dart` (new), `app/test/settings_test.dart` (new) -- the settings as a value with its first-start values, its JSON form with `schema` 1 and a strict decode; the rule for an unknown level; the levels of the app with the stored limits -- E04-REQ-03, 05, 06, 07. Tests first, one row of the matrix at a time.
- [ ] `app/lib/settings.dart`, `app/test/settings_test.dart` -- the settings store: reads at its start, `ready` and `loaded`, the current settings, one call that takes new settings and writes them in order, delete of an unreadable value, log lines, a storage that throws -- E04-REQ-06 and the row "Early tap".
- [ ] `app/lib/app.dart`, `app/lib/home_screen.dart` -- the app owns one settings store; the home screen reads the match choices from it, waits for its read before "Who sits where?" and before the tables open, and stores at "Start match" -- E04-REQ-01, 02, 04.
- [ ] `app/test/home_screen_test.dart` or `app/test/settings_app_test.dart` (new) -- widget tests of the rows "Start, restart", "No start", "Play again", "Early tap", "Limits at a table" (fake radio) -- proof on the screens.
- [ ] `app/lib/player.dart`, `app/test/player_test.dart` -- the player record as JSON with `schema` 1 behind the 3 functions that exist; tests first -- E04-REQ-05, 08.
- [ ] the tests of the Code Map that seed or read the old keys -- seed and read the record through one helper; no other expectation changes -- the old keys are gone.
- [ ] `_bmad-output/initiative-tichu-app/deferred-work.md` -- mark the entry on the player id and name with no schema version as resolved -- the debt is paid.

**Acceptance Criteria:**
- E04-REQ-01: WHEN the player taps "Start match", the storage shall hold the settings with the match choices of the screen before the next start of the app.
- E04-REQ-02: WHEN a new app on the same storage opens "Who sits where?", the screen shall show the stored match choices.
- E04-REQ-06: IF the stored settings are unreadable, THEN the app shall delete them and write one log line.
- Solo match and tables: The tests of the app that exist before this story shall pass with no change of an expectation, apart from the seeding and reading of the 2 old keys.
- AD-6: `lib/match/` shall import neither the settings nor the storage.

## Implementation Notes

## Plan Change Log

## Review Triage Log

## Design Notes

- The settings are one immutable value. A sketch of the stored text, not a contract for names:
  ```json
  {"schema":1,"language":null,"memoryHelper":true,
   "seatLevels":[2,1,1],"limits":{"2":{"deals":80,"budgetMs":2000}},
   "targetPoints":500}
  ```
  `seatLevels` follows `botSeatPlaces`. A level is stored by its level number, limits by the level number of their search level. `language` is null for the phone language.
- The decode is strict: a missing key, a wrong type or a value outside the choices of the menus makes the whole value unreadable. The one soft rule is the unknown level number at a seat (E04-REQ-07). Limits of a level number that the app does not offer are unreadable, not soft: the story has no rule for them.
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

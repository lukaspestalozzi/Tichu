---
title: 'A solo match resumes after the app closes'
type: feature
ticket: '4'
created: '2026-12-22'
status: built
baseline_revision: '7250b1c1d519ab04afca0b528123d8604e667512'
route: full
route_source: auto
risk: low
review: quick
review_source: pinned
lenses_ran: [quick]
review_loop_iteration: 0
context:
  - _bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md
  - _bmad-output/initiative-tichu-app/tickets/epic-rules-engine-and-solo-match/tickets/story-a-solo-match-resumes-after-the-app-closes.md
  - _bmad-output/initiative-tichu-app/deferred-work.md
---

<frozen-after-approval reason="human-owned intent — do not modify unless human renegotiates">

## Intent

**Traces:** E01-REQ-37 to E01-REQ-40, AD-5, AD-8, INV-3, INV-7

**Problem:** A solo match lives only in memory. When Android or iOS closes the app, or the player leaves the match, the match is gone.

**Approach:** Give game data one JSON form (AD-8): the engine encodes the game state, the move and the match setup, `tichu_table` encodes the table snapshot. The local game session can start from a table snapshot. The app saves the table snapshot of a solo match after each accepted move in `shared_preferences`, offers "Continue" on the home screen, and deletes the saved match when the match ends or when the app cannot read it.

## Boundaries & Constraints

**Always:**
- AD-8: the JSON form of this plan is the only encoding of game data. Each form carries a schema version. The saved match is a table snapshot.
- AD-6: the screens talk to the game session and never call `apply`. Saving happens outside the screens of the match.
- INV-3: no network call. The release APK still asks for no `INTERNET` permission.
- INV-7: every new text is in `app_en.arb` and `app_de.arb`. German uses Swiss spelling (ss, never ß).
- Spine conventions: one storage service in the app wraps `shared_preferences`; controllers are `ChangeNotifier` or `ValueNotifier`; `package:material_ui/material_ui.dart`; the packages stay pure Dart and return codes, never text.
- Stored data is input from outside the program: decoding throws a `FormatException` for every malformed input (wrong type, missing field, value out of range, unknown schema version). No other exception type leaves a decoder for bad input.

**Never:**
- No change to the rules of the engine, to the table loop for a new match or to the simulation output.
- No settings screen, no player name input, no second saved match, no Bluetooth, no migration code between schema versions (only version 1 exists).
- No new dependency beyond `shared_preferences`.
- Do not skip, weaken or delete an existing test. The one exception is the test of the question "Leave the match?": this plan removes that question (see Design Notes), so its test changes with it.

## I/O & Edge-Case Matrix

| ID | Scenario | Input / State | Expected Output / Behavior | Error Handling |
|----|----------|--------------|---------------------------|----------------|
| AD-8 | Round trip of game data | Table snapshots from every phase of random matches (at least 100 game states), each `Move` type, a match setup | `decode(jsonDecode(jsonEncode(encode(x))))` equals `x` | A decoder throws `FormatException` for an unknown schema version and for malformed input |
| E01-REQ-37 | Save | The table of a solo match publishes a snapshot (the first one and one after each accepted move) | The storage holds that snapshot, with its state version | Saves reach the storage in the order of the snapshots |
| E01-REQ-38 | Resume | App start with a saved match | The home screen offers "Continue" above "New match"; the match screen shows the saved hand, trick, score and holders; play goes on and the state version counts on | No "Continue" with no saved match |
| E01-REQ-38 | Leave and return | The player leaves a running match | No question; the home screen offers "Continue"; the match continues from the last snapshot | No error expected |
| E01-REQ-38 | New match over a saved one | Tap "New match" while a saved match exists | The app asks before it replaces the saved match | "No" keeps the saved match |
| E01-REQ-39 | Unreadable save | App start with a stored value that is no JSON, or has an unknown schema version, or fails a decoder | The app deletes the stored value and shows a message on the home screen; no "Continue" | The app does not crash |
| E01-REQ-40 | Finished match | The table publishes a snapshot in the phase `matchEnd` | The storage holds no saved match; back on the home screen there is no "Continue" | No error expected |

</frozen-after-approval>

## Code Map

- `packages/tichu_engine/lib/src/game_state.dart` -- `MatchSetup`, `GameState`, `TrickPlay`, `RoundResult`, `Phase`, `TichuCall`; the deal of a round comes from the seed and the round index, so the game state is all that a resume needs
- `packages/tichu_engine/lib/src/move.dart`, `card.dart`, `combination.dart` -- `Move` types, `Card` (has an `id`), `Combination` (rebuild it with `classify` from its cards and `phoenixRank`, do not store derived fields)
- `packages/tichu_bots/lib/src/bot.dart` -- `BotSpec` (bot id, level, seed, information access), `createBot`
- `packages/tichu_table/lib/src/table.dart` -- `Table` (starts with `newGame(setup)` and version 0), `TableSnapshot` (state version, game state, holders, last move as `SeatMove`), `onSnapshot`
- `packages/tichu_table/lib/src/seat_driver.dart` -- `SeatHolder`, `HumanHolder`, `BotHolder`
- `packages/tichu_table/lib/src/local_game_session.dart` -- `LocalGameSession`, `LocalGameSession.solo`; it builds the drivers and the table in its constructor
- `packages/tichu_table/test/helpers.dart`, `table_test.dart`, `local_game_session_test.dart` -- helpers (`runMatch`, `shortMatch`, `randomDrivers`, `ScriptedPlayer`, fake timers)
- `app/lib/app.dart`, `home_screen.dart`, `solo.dart`, `main.dart` -- `TichuApp(newSession:, locale:)`, the home screen with "New match", `newSoloSession`
- `app/lib/match/match_screen.dart` -- the "Leave" button and its question, the back button
- `app/test/support.dart`, `match_screen_test.dart`, `solo_match_test.dart` -- `FakeGameSession`, `pumpMatch`, keys such as `new-match`, `leave`, `leave-confirm`

## Tasks & Acceptance

**Execution:**
- [x] `packages/tichu_engine/lib/src/` -- `toJson()` and a `fromJson` factory for `MatchSetup`, `Move` (all 7 types) and `GameState` (with `Card`, `TrickPlay`, `RoundResult`); one constant for the schema version of the engine forms, written into the JSON of `GameState`, `Move` and `MatchSetup` when they stand alone -- AD-8
- [x] `packages/tichu_engine/test/` -- round trip of each move type, of a match setup and of game states from every phase; `FormatException` for an unknown schema version and for malformed input -- AD-8
- [x] `packages/tichu_bots/lib/src/bot.dart` -- `BotSpec.toJson()` and `BotSpec.fromJson`, with a test -- AD-8
- [x] `packages/tichu_table/lib/src/table.dart` -- `TableSnapshot.toJson()` and `TableSnapshot.fromJson` with their own schema version (state version, game state, holders, last move); a second way to construct a `Table` that starts from a snapshot (state, state version, last move) and checks that the holders of the drivers equal the holders of the snapshot -- AD-5, AD-8
- [x] `packages/tichu_table/lib/src/local_game_session.dart` -- an `onSnapshot` callback with the full table snapshot; `LocalGameSession.resume(snapshot, ...)` for a snapshot with one human seat and 3 bot seats -- E01-REQ-37, 38
- [x] `packages/tichu_table/test/` -- property test of the snapshot round trip over snapshots of random matches; a resumed table plays a match to its end and counts the state version on; a session that resumes from the JSON text of a snapshot in the middle of a trick shows the same view as the session that wrote it -- AD-8, E01-REQ-38
- [x] `app/lib/` -- the storage service (`shared_preferences`, one key for the saved solo match, a fake for tests); read at app start; save on each snapshot, delete at `matchEnd`; home screen with "Continue", the question before a new match replaces a saved one, and the message for an unreadable save; no question when the player leaves a match -- E01-REQ-37 to 40
- [x] `app/lib/l10n/app_en.arb`, `app_de.arb` -- the new texts; remove the texts of the old question -- INV-7
- [x] `app/test/` -- widget tests for each row E01-REQ-37 to E01-REQ-40 with the fake storage and the real `LocalGameSession` -- all rows
- [x] `_bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md` -- convention row "Match setup": the match setup holds the seed and the target points; the bot specification of each seat lives in the holders of the table snapshot. Stack table: the `shared_preferences` version that pub resolves -- spine

**Acceptance Criteria:**
- AD-8: WHEN a test encodes a table snapshot to JSON text and decodes it, the result shall equal the snapshot, for snapshots from every phase.
- E01-REQ-38: WHEN the app starts with a saved match and the player taps "Continue", the match screen shall show the hand, the trick, the totals and the state version of the saved snapshot.
- E01-REQ-39: WHEN the stored value is unreadable, the app shall delete it, show the message and not crash.
- The existing gate stays green: `dart analyze --fatal-infos` and `dart test` in each package, `flutter analyze` and `flutter test` in `app/`, and 1,000 simulated matches with `finished 1000, failed 0`.

## Implementation Notes

- Engine: `packages/tichu_engine/lib/src/json.dart` holds `engineSchemaVersion`, `schemaVersionKey` and the readers (`JsonObject`, `jsonInteger`, `jsonListOf` and others). The engine exports the readers, because the decoders of `tichu_bots` and `tichu_table` use them too. Every reader throws a `FormatException` and nothing else.
- Every field is always written, also when it is null. A decoder treats a missing field as malformed input.
- A move inside a table snapshot (the last move) carries the schema version of the engine, like a move that stands alone. The match setup inside a game state carries none.
- Phoenix single in the trick: `TrickPlay.fromJson(json, on:)` names the combination with `classify` and then calls `playedOn` with the play under it. `GameState.fromJson` reads the trick in order and passes the play before. The rank of the Phoenix single is not stored.
- Move decoder: it checks types, card ids, the seat of `GiveDragonTrick` (0 to 3) and the ranks of `phoenixAs` and `wish` (2 to 14). It does not check the number of cards: `apply` rejects such a move.
- `Table.resume(snapshot:, drivers:)` throws an `ArgumentError` when a holder of a driver differs from the holder in the snapshot.
- `LocalGameSession.resume` closes the gate of the bot pace at its start in the phases `playing` and `dragonGift`. The first bot move then comes one bot pace after "Continue".
- `LocalGameSession` hands no snapshot to `onSnapshot` and updates no view after `dispose`.
- App storage: `AppStorage` (read, write, delete of one text for each key) in `app/lib/storage.dart`, with `SharedPreferencesStorage` and the fake `MemoryStorage`. The implementation uses the `SharedPreferences` class and not `SharedPreferencesAsync`: `SharedPreferences.setMockInitialValues` lets a test run the real implementation with no further dependency, and on Android each write ends with `commit()`. The key is `solo_match`; `shared_preferences` stores it as `flutter.solo_match`.
- `SavedMatchStore` (`app/lib/saved_match.dart`, a `ChangeNotifier`) reads the saved match at the start of the app, keeps the newest snapshot in memory for "Continue" and chains the writes. It also treats two readable values as unreadable: a snapshot in the phase `matchEnd` and a snapshot that does not have exactly 1 human seat. A failure of the storage goes to the app log and to `FlutterError.reportError`; the match goes on.
- `TichuApp` is a `StatefulWidget` now and owns the store. The session factories take the snapshot callback: `newSession(onSnapshot)` and `resumeSession(snapshot, onSnapshot)`.
- "New match" waits for the end of the read at the start before it decides whether to ask.
- The match screen has no `PopScope` any more: "Leave", "Back to the home screen" and the back button of the phone pop the route.
- Changed existing tests: the test of the question "Leave the match?" became 2 tests of leaving with no question; 3 places in `layout_test.dart` no longer tap `leave-confirm`; the calls of `TichuApp` pass a storage in memory and the new signature of `newSession`.
- Measured: the longest snapshot of the test matches has 1,457 characters of JSON (spine assumption: at most 2 kB).

## Plan Change Log

## Review Triage Log

Pass 1 (quick lens, 2026-12-22, diff from the baseline to the working tree after the build): 0 high, 1 medium, 4 low, 1 false, 0 maybe-false.

| Finding | Verdict | Route | Evidence and action |
|---------|---------|-------|---------------------|
| A resumed match screen loses the "last play" row of the round result, and the line for a led Dog, a trick-ending pass or a Dragon gift when a call came after it (E01-REQ-38) | low | defer | True: the snapshot holds one last move, and the controller keeps the last table move in memory only (design of ticket 1.3). Hand, trick, score and holders are right after a resume, which is what the matrix asks. The fix changes what the snapshot keeps; the story for Q's UI feedback does that anyway. Entry in `deferred-work.md`. |
| For about 300 ms after "Leave", the left session and a continued one can both save | medium | patch | True: the screen disposes its session only when the pop transition ends, and the home screen takes taps before that. A late save of the left session could replace the newer one, or delete the save when its move ends the match. `SavedMatchStore.sink()` gives each session its own save function, and only the newest one saves. New test "only the newest session saves". |
| A snapshot that decodes but cannot be resumed (unknown bot id) leaves "Continue" dead (E01-REQ-39) | low | defer | True and chosen in the Design Notes: an unknown bot id is a bug today, since only `random` exists and an APK update needs an uninstall. It becomes real when E02 changes the bot ids. Entry in `deferred-work.md`. The second case of the finding (a game state that no match can reach) is rejected: the app trusts its own save. |
| `checkSchemaVersion` accepts `1.0` | low | patch | True: `1.0 == 1` in Dart. The check now also asks for an `int`. The 3 tests of an unknown schema version try `1.0` too; they failed before the fix. |
| `pubspec.lock` is not in the reviewed diff | false | rejected | I left the generated lock file out of the diff file on purpose. It goes into the commit with `app/pubspec.yaml`. |
| `deferred-work.md` still lists the open point that this story closes | low | patch | True. The entry has a `resolved` line now. The contract index of the spine also said "Planned" for the parts that E01 has built; it says "Built". |

## Design Notes

- Where the bot specifications live (open point from the review of ticket 1.2, see `deferred-work.md`): in the holders of the table snapshot. The engine cannot hold a `BotSpec`, because `tichu_bots` depends on the engine. `MatchSetup` stays seed and target points. The spine convention changes to say so.
- JSON shape: plain maps, lists, numbers, strings, booleans and null, so `jsonEncode` needs no helper. A card is its `id`. An enum is its `name`. A move has a `type` field. A combination in the trick is stored as its cards and `phoenixRank` and rebuilt with `classify`; a decoder throws `FormatException` when `classify` gives null.
- Schema versions: `TableSnapshot.toJson()` writes the schema version of the table form and embeds the game state with the schema version of the engine form. Both start at 1. A decoder compares for equality and throws `FormatException` for any other value. No migration code.
- A decoder checks structure and ranges (seat 0 to 3, card id known, list lengths of 4). It does not prove that a game state is reachable under the rules; the app trusts its own save.
- Resume: the table starts from the snapshot with its state version and last move, publishes that snapshot first, and goes on. The bots are created again from their specifications, so the random numbers of a bot start again at its seed. A resumed match need not equal the same match played without a stop.
- An unknown bot id in a readable snapshot is a bug of the app, not bad input: `createBot` throws, and nothing catches it.
- Storage service: an interface with read, write and delete of one string, an implementation on `shared_preferences`, and an in-memory fake for tests. The app reads the value before the first frame of the home screen, or shows the home screen without "Continue" until the read is done; either is fine. `TichuApp` gets the storage as a parameter with the real one as default, like `newSession` today.
- Saving: the app passes `onSnapshot` to the session. Each snapshot is encoded and written; writes are chained so that an older snapshot never overwrites a newer one. A snapshot in `matchEnd` deletes the saved match. The first snapshot of a new match is saved too, so "Continue" exists from the first second.
- Home screen: with a saved match, "Continue" is the main button and "New match" the second one. "New match" then asks "Start a new match? The saved match is deleted." with yes and no. With no saved match the screen looks as today. After an unreadable save the screen shows one line: "The saved match could not be read and was deleted." The home screen updates when the player comes back from a match.
- Leaving: the question "Leave the match?" existed because leaving lost the match. The match is saved now, so "Leave" and the back button go straight to the home screen and dispose the session. Remove the question, its texts and its keys.
- Keys for tests: `continue-match`, `new-match` (as today), `replace-confirm`, `replace-cancel`, `save-unreadable`.

## Verification

Environment: run `export PATH=/opt/flutter-sdk/flutter/bin:$PATH` in every shell call (Flutter 3.50.3; CI uses 3.50.4). pub.dev is reachable. Resolve dependencies with `flutter pub get` at the repository root (plain `dart pub get` fails in this workspace). The container has no Android SDK: do not try to build an APK or run on a device; CI does that after the push. Do not commit and do not push.

**Commands:**
- `for d in packages/*/; do (cd $d && dart analyze --fatal-infos && dart test); done` -- expected: no issues, all tests pass (the engine suite takes 1 to 3 minutes; run it once at the end)
- `cd app && flutter gen-l10n && flutter analyze && flutter test` -- expected: no issues, all tests pass
- `cd packages/tichu_table && dart run tichu_table:simulate --matches 1000 --seed 1` -- expected: last line `finished 1000, failed 0`
- `dart format --output=none --set-exit-if-changed packages app/lib app/test` -- expected: 0 changed

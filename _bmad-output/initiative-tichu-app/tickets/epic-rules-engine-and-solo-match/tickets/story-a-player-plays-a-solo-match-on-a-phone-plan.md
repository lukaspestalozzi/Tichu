---
title: 'A player plays a solo match on a phone'
type: feature
ticket: '3'
created: '2026-12-22'
status: built
baseline_revision: '4ab35eafabc1ea208183aaf2b201449c6201310b'
route: full
route_source: auto
risk: medium
review: quick
review_source: pinned
lenses_ran: [quick]
review_loop_iteration: 0
context:
  - _bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md
  - _bmad-output/initiative-tichu-app/tickets/epic-rules-engine-and-solo-match/rules-tichu.md
  - _bmad-output/initiative-tichu-app/tickets/epic-rules-engine-and-solo-match/tickets/story-a-player-plays-a-solo-match-on-a-phone.md
---

<frozen-after-approval reason="human-owned intent — do not modify unless human renegotiates">

## Intent

**Traces:** E01-REQ-28 to E01-REQ-36, INV-1, INV-2, INV-3, INV-7

**Problem:** The engine, the bots and the table loop run only in tests and in the simulation. No app exists, so nobody can play a match on a phone.

**Approach:** Add a game session to `tichu_table` (AD-6) with a local implementation that runs the table loop for one human seat and 3 random bots. Add the Flutter app `app/` with a home screen, a landscape match screen and a result view, in English and German. CI analyzes and tests the app and builds a release APK as an artifact.

## Boundaries & Constraints

**Always:**
- INV-1: only `apply` of the engine changes the game state. The screen sends each move to the game session and shows the reason of a rejection.
- INV-2: each bot seat shows the declared information access of its bot.
- INV-3: no network call, no `INTERNET` permission in the release APK, no analytics.
- INV-7: every text on the screen comes from `app_en.arb` and `app_de.arb`. German uses Swiss spelling (ss, never ß).
- AD-6: a screen reads the seat view from the game session and never calls `apply`. A screen shows a move as done only when the session publishes a new view.
- Spine conventions: controllers are `ChangeNotifier` or `ValueNotifier`, no state-management package; `package:material_ui/material_ui.dart`, not `package:flutter/material.dart`; packages return codes, never text; `tichu_table` stays pure Dart.
- Q's decisions of 2026-12-22: the match screen is landscape only with all 14 cards of the player in one row; the next seat in play order (seat 1) sits on the right of the player, the partner (seat 2) opposite, seat 3 on the left; cards are drawn in code with rank and suit symbol, no image files.

**Never:**
- No change to the behaviour of the rules engine or the table loop. Additions to `tichu_table` (game session, human driver) are allowed.
- No save and resume (ticket 1.4), no settings screen, no Bluetooth, no remote game session, no bot other than the random bot.
- No portrait layout. No new dependency beyond `material_ui`, `flutter_localizations`, `intl` and the 3 workspace packages.
- Do not skip, weaken or delete an existing test.

## I/O & Edge-Case Matrix

| ID | Scenario | Input / State | Expected Output / Behavior | Error Handling |
|----|----------|--------------|---------------------------|----------------|
| E01-REQ-28 | Solo start | Tap "New match" on the home screen | Match screen; the player holds seat 0; seats 1 to 3 show a bot | No error expected |
| E01-REQ-29 | Own view | A running round | The hand of seat 0 face up; for each other seat only the card count, the call and the finish place | No hand card of another seat is in the widget tree |
| E01-REQ-30 | Player moves | Each phase with a move of seat 0 | Grand Tichu yes or no; choose 3 exchange cards with their target seats; play selected cards; pass; call Tichu; wish with the Mah Jong (none or 2 to Ace); give the Dragon trick left or right; start the next round | A bomb out of turn is a normal play |
| E01-REQ-30 | Phoenix with 2 readings | Selected cards have 2 legal plays that differ in `phoenixAs` | The screen asks which reading; the higher reading is the default | No question for a card set with one reading |
| E01-REQ-31 | Rejected move | A pair of 9 on a pair of 10, tap "Play" | The reason text for `tooLow`; hand and selection unchanged | Every `RejectReason` has a text in both languages |
| E01-REQ-32 | Bot pace | 3 bots play or pass in a row | At least 1 s between the views of two bot moves in the phases `playing` and `dragonGift` | A human move is shown at once |
| E01-REQ-33 | Bot information | A bot seat | The text "sees what a player in this seat sees" in the phone language | No error expected |
| E01-REQ-34 | Result | `matchEnd` | The winning team and both totals; a button back to the home screen | No error expected |
| E01-REQ-35 | Phone language | Locale `de`, locale `fr` | German texts, English texts | CI fails when a key has no German text |
| E01-REQ-36 | Android build | A push that changes `app/` or a package | CI stores the release APK as an artifact | The job fails when the APK asks for the `INTERNET` permission |

</frozen-after-approval>

## Code Map

- `packages/tichu_table/lib/src/table.dart` -- `Table`, `TableSnapshot`, `runMatch`; the loop asks a `SeatDriver` and calls `moveRejected` on a rejected human move
- `packages/tichu_table/lib/src/seat_driver.dart` -- `SeatDriver`, `MoveRequest`, `HumanHolder`, `BotHolder`, `BotDriver`
- `packages/tichu_table/test/helpers.dart` -- fake drivers (`ScriptedHuman`, `CallingHuman`) to copy from
- `packages/tichu_engine/lib/tichu_engine.dart` -- `viewFor`, `SeatView`, `legalMoves`, `legalMovesInView`, `seatsToAct`, `Move` types, `RejectReason`, `Card` (clashes with the Material `Card` widget: import with `hide` or a prefix)
- `packages/tichu_bots/lib/tichu_bots.dart` -- `BotSpec`, `InformationAccess`, `RandomBot`, `createBot`
- `prototypes/ble_link/` -- a working Flutter 3.50 project with `material_ui`; copy the Android Gradle setup from it, nothing else
- `.github/workflows/ci.yml` and `.github/workflows/ble-link-prototype.yml` -- the package gate and a working APK build job to copy from
- `pubspec.yaml` -- workspace root

## Tasks & Acceptance

**Execution:**
- [x] `packages/tichu_table/lib/src/game_session.dart` -- `GameSession` interface (seat, current `SessionView`, listeners or a stream, `Future<RejectReason?> send(Move)`, `dispose`) and `SessionView` (state version, seat view, holders, legal moves of the seat, `mustAct`) -- AD-6
- [x] `packages/tichu_table/lib/src/local_game_session.dart` -- `LocalGameSession`: runs a `Table` with a human driver at one seat and bot drivers at the others; bot pace; passes a log callback -- E01-REQ-28, 32
- [x] `packages/tichu_table/test/local_game_session_test.dart` -- a scripted human plays a short match to its end through `send`; a rejected move returns its reason and the wait goes on; `send` with no legal move returns a reason; bot pace with a fake clock -- E01-REQ-31, 32
- [x] `app/` -- `flutter create` (platforms android and ios, org `dev.tichu`, project name `tichu_app`), workspace member, `l10n.yaml`, landscape only on both platforms -- E01-REQ-36
- [x] `app/lib/l10n/app_en.arb`, `app_de.arb` -- every text, the card names, one text for each `RejectReason` and each `InformationAccess` -- E01-REQ-31, 33, 35
- [x] `app/lib/` -- `main.dart`, home screen, match controller (`ChangeNotifier` over a `GameSession`), match screen (seat panels, trick, hand row, action bar, score, wish, round result, match result), card widget -- E01-REQ-28 to 34
- [x] `app/test/` -- widget tests for every row of the matrix: screen tests on a fake `GameSession` with hand-made views; one test from "New match" to the first accepted move of the player on the real `LocalGameSession` -- all rows
- [x] `.github/workflows/ci.yml` -- job `app` (`flutter analyze`, `flutter test`, untranslated keys fail), job `android` (release APK, check for no `INTERNET` permission, upload artifact `tichu-android-apk`), job `ios` (compile with no code signing) -- E01-REQ-35, 36, INV-3

**Acceptance Criteria:**
- E01-REQ-30: WHEN the widget tests run, the tests shall send each move type of the matrix row through the screen at least once.
- INV-3: WHEN CI builds the release APK, the job shall fail if the APK declares the `INTERNET` permission.
- INV-7: WHEN a key of `app_en.arb` has no entry in `app_de.arb`, the CI job `app` shall fail.
- The existing gate stays green: `dart analyze --fatal-infos` and `dart test` in each package, and 1,000 simulated matches with `finished 1000, failed 0`.

## Implementation Notes

- Game session: `GameSession` has `seat`, `view`, `addListener`, `removeListener`, `send` and `dispose`. `LocalGameSession` adds `done` (the future of the table loop) and the factory `LocalGameSession.solo`.
- Acceptance of a move: the table gives no sign when it drops an answer that meets the accepted move of another seat. The session compares the new snapshot with a dry `apply` of its own move. On a dropped move it sends the move again with the next request, or answers with the reason when the seat has no legal move any more.
- Bot pace: the wait lies in the bot driver of the session, after the answer of the bot and before the table gets it. The session starts the wait at each view in the phases `playing` and `dragonGift`, also after a move of the player. The table gets the time limit 10 s plus the pace; a bot that needs more than 10 s for its own answer still gets the timeout fault, at most 1 s later than in a simulation. `Table.longestBotMove` of this table includes the wait (OKR-4 hook, not shown in this story).
- Clock: `createTimer` (default `Timer.new`). The package test passes fake timers; the widget test runs on the fake time of `testWidgets`.
- Workspace: `flutter_test` of Flutter 3.50.3 and 3.50.4 pins `test_api` 0.7.14, which is `test` 1.32.0. The 3 packages now ask for `test: ^1.32.0` (was `^1.34.0`), else the app cannot be a workspace member.
- `flutter create` gave the same Android Gradle files as `prototypes/ble_link`, so nothing was copied. App id: `dev.tichu.tichu_app` (Android) and `dev.tichu.tichuApp` (iOS), from the org and the project name of the plan. The spine names the placeholder `dev.tichu.app`.
- `lib/l10n/app_localizations*.dart` and `l10n_untranslated.json` are built by `flutter pub get` and `flutter gen-l10n` and are not in git.
- Beyond the task list: a question before the player leaves a running match; a border on the 3 cards from the exchange until the first play; the log lines of the table are kept in memory (`app_log.dart`), with no "copy log" button yet.
- Not run here: the jobs `android` and `ios` (no Android SDK, no Mac). The aapt2 check and both builds run first in CI.

## Plan Change Log

- 2026-12-22, review pass 1: the fix for "some bot moves are never drawn" adds the last accepted move with its seat to `TableSnapshot` and `SessionView` (`SeatMove`), and `GameSession` gets `failure`. Both are additions to the public surface of `tichu_table`; the frozen block names no such field. The spine rule for the snapshot content (AD-5) has the new field. KEEP: everything else of the build.

## Review Triage Log

Pass 1 (quick lens, 2026-12-22, diff from the baseline to commit `4be6bf6`): 0 high, 4 medium, 3 low, 1 false, 0 maybe-false; 1 docs finding.

| Finding | Verdict | Route | Evidence and action |
|---------|---------|-------|---------------------|
| A move of the player waits while an optional move of a bot (a bomb out of turn, a Tichu call) stands at the pace gate | low | rejected | True, and harmless: the engine checks the move of the player against the new state when it arrives, and the screen shows the reason of a rejection. The class comment of `LocalGameSession` said the opposite and is corrected. |
| Some bot moves are never drawn: a led Dog, the pass that ends a trick, the Dragon trick that a bot gives away, the play that ends a round (E01-REQ-29) | medium | patch | True: the game state keeps no trace of these moves, so the screen jumped. `TableSnapshot` and `SessionView` now carry the last move with its seat; the exchange cards of another seat are hidden. The match screen shows a line for the first 3 cases, the result view shows the last play of the round. New tests: 1 in `table_test.dart`, 1 in `local_game_session_test.dart`, group "moves that leave no card on the table" in `match_screen_test.dart`. |
| The bot information text can be cut off on a small phone (INV-2, E01-REQ-33) | medium | patch | True at 568x320 in German. The text now wraps in the narrow panel and scales down in the wide one. New layout tests at 800x360, 640x360 and 568x320 in both languages with the font of an Android phone. |
| German shows when German is only a later language of the phone (E01-REQ-35) | medium | patch | True: Flutter picks the first supported language of the list. The app now reads the first language only. New test "the first language of the phone decides". |
| An exception of a bot leaves the screen frozen with no sign | medium | patch | True. `GameSession.failure` holds the error, the screen shows "The match stopped because of an error in the app" with the error text, and offers no move. New tests in `local_game_session_test.dart` and `match_screen_test.dart`. |
| The OKR-4 hook includes the bot pace, and the app shows neither faults nor the log | low | defer | True and in the Implementation Notes. No bot thinks yet, so there is nothing to measure. Entry in `deferred-work.md` for E02 and E04. |
| The selection of cards is dropped on every change of the phase, also when another seat wins a Dragon trick | low | patch | True. The selection now goes only at a new round or a real change of the phase; the gift of a Dragon trick counts as play. New test. |
| `flutter_lints` is a new dev dependency against "no new dependency" | false | rejected | The stack table of the spine lists `flutter_lints` 6.0.0. |
| The spine names `test` 1.34.0 and the app id `dev.tichu.app` | docs | patch | True. The spine now names `test` 1.32.0 with the reason, and both placeholder ids. |

## Design Notes

- Game session lives in `tichu_table` and is pure Dart, so E03 can add a remote session with the same interface. The app wraps it in a `ChangeNotifier`.
- `send`: with an open request of the human driver the move goes to the table; the future completes with null on acceptance and with the reason on a rejection. With no open request (the seat has no legal move) the session answers with the reason of a dry `apply` on the current state; the session may call `apply`, the screen may not.
- Bot pace: a bot move in the phases `playing` and `dragonGift` reaches the table at least 1 s after the view of the bot move before it. Grand Tichu answers, exchange cards and `StartNextRound` of bots are not paced; a request about optional moves that the bot declines is not paced. Put the wait where the table's time limit does not turn it into a fault, and make the clock injectable. Hint: in `testWidgets` timers run on fake time and `Stopwatch` on real time.
- Solo setup: seed from the clock at the tap on "New match"; target 1,000 points; the bot of seat `s` gets seed `matchSeed * 4 + s`, as in the simulation.
- Screen, landscape: seat 3 left, seat 2 top, seat 1 right, the open trick in the centre with the seat of each play, the hand of seat 0 in one row at the bottom (cards may overlap), the action bar beside or above the hand. A seat panel shows the holder (the player's name "You" or "Bot"), the card count, the call, the finish place, a mark at the seat at turn and the last action in the open trick (cards or "passed"). The score line shows both totals, the target and an open wish.
- Exchange: the player picks 3 cards and a target seat for each; "Give cards" is active with 3 targets filled. The Tichu button shows whenever `CallTichu` is in the legal moves.
- Round end: the result of the round (points of both teams, calls made and failed, double victory) and "Next round". Match end: the same view with the winning team and no next round.
- The screen offers what the legal moves hold, but "Play" sends any selection, so the engine's reason reaches the player (E01-REQ-31).
- Release APK: Flutter's template signs it with the debug key; that is enough for a sideload. A stable signing key is open for E04.

## Verification

Environment: run `export PATH=/opt/flutter-sdk/flutter/bin:$PATH` in every shell call (Flutter 3.50.3; CI uses 3.50.4). pub.dev is reachable. The container has no Android SDK: do not try to build an APK or run on a device; CI does that after the push. Do not commit and do not push.

**Commands:**
- `for d in packages/*/; do (cd $d && dart analyze --fatal-infos && dart test); done` -- expected: no issues, all tests pass (the engine suite takes about 2.5 minutes; run it once at the end)
- `cd app && flutter analyze && flutter test` -- expected: no issues, all tests pass
- `cd packages/tichu_table && dart run tichu_table:simulate --matches 1000 --seed 1` -- expected: last line `finished 1000, failed 0`

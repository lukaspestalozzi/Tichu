---
title: 'Players create, join and play a Bluetooth table on their phones'
type: feature
ticket: '4'
created: '2026-12-24'
status: built
baseline_revision: '22a5ddb1504973e2b1d645b999e2591f81b3a142'
route: full
route_source: auto
risk: medium
review: quick
review_source: pinned
lenses_ran: [quick]
review_loop_iteration: 0
context:
  - _bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md
  - _bmad-output/initiative-tichu-app/tickets/epic-bluetooth-table/epic-bluetooth-table.md
  - _bmad-output/initiative-tichu-app/tickets/epic-bluetooth-table/tickets/story-players-create-join-and-play-a-bluetooth-table-on-their-phon.md
  - _bmad-output/initiative-tichu-app/tickets/epic-ui-overhaul/design/DESIGN.md
  - _bmad-output/initiative-tichu-app/tickets/epic-ui-overhaul/design/EXPERIENCE.md
  - docs/link-test.md
  - _bmad-output/initiative-tichu-app/deferred-work.md
---

<frozen-after-approval reason="human-owned intent — do not modify unless human renegotiates">

## Intent

**Traces:** E03-REQ-39, E03-REQ-40, E03-REQ-41, E03-REQ-42, E03-REQ-43, E03-REQ-44, E03-REQ-45, E03-REQ-46, E03-REQ-47, E03-REQ-48, OKR-6, INV-2, INV-3, INV-7

**Problem:** The Bluetooth table of stories 1 to 3 has a host, a joiner and a transport, and only the plain link test uses them, with a bot at every seat. No player can sit at a table and play.

**Approach:** The home screen gets the entry "Play with friends". One screen lists the tables nearby and offers "Create a table"; the open table shows the 4 seats around the table on every phone; the host player swaps seats, picks the bot level of each empty seat and the target points, and starts. Each phone then shows the match screen of the solo match on its own game session. The seating message carries the bots and the target points, so that joiners see them before the start.

Q said on 2026-12-24 "cant test yet. but merge and continue. i will test everything at the end": the story is built on a Bluetooth link that has run on no phone. The Notes of the story mark the builder's choices on the screens as assumptions; Q has not seen them.

## Boundaries & Constraints

**Always:** INV-2: a bot seat names its level and what the bot may know, on every phone, on the open table and in the match. INV-3: no network but Bluetooth, no INTERNET permission. INV-7: every new text in `app_en.arb` and `app_de.arb`, German with Swiss spelling (ss). The look follows `DESIGN.md` and `EXPERIENCE.md`: `Wood` as ground, paper (`showPaper`, `OnPaper`, `sheetDecoration`) for all that is read or answered, at most one ochre `FilledButton` on a screen, other buttons outlined, buttons 44 high, no new colour, no icon or badge beside a word. Every new screen fits 800 x 360 and 568 x 320 in both languages. Screens talk to a `GameSession` and a controller only (AD-6); the controller is the one place of the app that holds `TableHost`, `TableJoiner` and the links. Bytes and stored values are outside input. No code catches an exception to go on silently: a caught radio failure becomes a problem text and a log line. Widget tests never await a future of a controller (helper `settle` of the link-test tests).

**Never:** Story 3.5: no notice for a seat that waits, no stand-in bot, no seat for a waiting player, no rejoin offer after a restart, no question before the host leaves a match, no drops on the result. E04: no change of the name after the first time, no editing of bot limits at a table. No saved Bluetooth match; the saved solo match is not read, written or deleted by the table flow. No "Play again" at a table. No removal of the link test. No raise of `tableProtocolVersion`. No change to the Bluetooth transport in `app/lib/ble/` beyond a moved class. No change to the match screen beyond the 2 points named in the tasks. No claim in any text or document that the table works on a phone.

## I/O & Edge-Case Matrix

| ID | Scenario | Input / State | Expected Output / Behavior | Error Handling |
|----|----------|--------------|---------------------------|----------------|
| E03-REQ-39 | First name | No stored name; tap "Create a table" or a table | A paper sheet at the top of the screen asks for the name (1 to 16 characters after trimming); confirm stores it and goes on with the step; closing the sheet does nothing | Button off while the name is empty; the field takes no 17th character |
| E03-REQ-39 | Stored name | A stored name; the same taps; a restart | No sheet; the stored name is used | A stored name that is empty or too long counts as none |
| E03-REQ-40 | Target points | Host picks 500 in the menu of the open table | Host and every joiner show 500; the match has the target 500 | Menu only on the host, only before the start |
| E03-REQ-41 | Bot level | Host taps an empty seat, picks a level | Every phone shows the level at the seat; the match seats that bot there | A joiner that takes the seat and leaves again gives the seat its level back |
| E03-REQ-42 | Join | 2 hosts advertise; tap one | "Connecting" with a way back, then the seating with the own seat at the bottom | The link tries until the player goes back |
| E03-REQ-43 | Seating | Host, 2 joiners, 1 empty seat | Each phone: own seat bottom, partner top, opponents left and right as in the match; each seat with the player name or the bot level, and "you", "your partner" or "opponent" | A joiner whose link is down sees one line that the phone tries again |
| E03-REQ-43 | Swap | Host taps a seat and picks another seat | Both holders swap on every phone; a moved joiner sees its new seat at the bottom | Only on the host, only before the start |
| E03-REQ-44 | Start | Host taps "Start match" with 1 or more joiners | Every phone opens the match screen with its own hand | "Start match" is off with no joiner |
| E03-REQ-45 | Whole match | Host and joiner play to 250 points on the fake radio | Both show the match result with the same score; no "Play again"; "Home" leads to the home screen and closes the table | A saved solo match is unchanged after it |
| E03-REQ-45 | Host leaves the match | Host leaves through the menu | The joiner reads that the host has closed the table, with a button home; no raw error text | A table that is lost for 60 s gives its own text |
| E03-REQ-45 | Host goes home from the result | Match ended, host taps "Home" | The joiner still sees the result and can go home | — |
| E03-REQ-46, INV-2 | Bot information | Tap a bot seat on the open table, host or joiner; tap a bot seat in the match on a joiner | A sheet names the level, how it plays and what the bot may know | The level of another phone is shown with the limits of its specification |
| E03-REQ-47 | Refused | The table is full; the host runs another protocol version | Back on the list with a text: the table is full, or the 2 phones run different versions of the app | The table joiner is closed, so the phone asks no second time |
| E03-REQ-48 | Bluetooth not ready | Bluetooth off at the start or going off while the list shows; no permission; a phone that cannot advertise taps "Create a table" | A text says to switch Bluetooth on, to allow Bluetooth for the app in the settings of the phone, or that this phone can join tables only; "Try again" starts the search again, and so does Bluetooth coming back | A radio failure gives a text and a line in `appLog` |
| E03-REQ-42 | Table gone before the start | The host leaves the open table, or the link is lost for 60 s | The joiner is back on the list with a text | — |
| E03-REQ-34 | Screen on | A phone creates or joins a table; later it leaves or goes home | The wake lock is on in between and off after | A phone with no wake lock still plays; one log line |
| INV-7 | German | Every new screen and sheet with the German locale | No English text, no "ß" | — |

</frozen-after-approval>

## Code Map

- `packages/tichu_table/lib/src/table_protocol.dart` -- `SeatingMessage(seating, yourSeat:)`, JSON `seats` + `yourSeat`, parsed at `case SeatingMessage._type`; `BotSpec.toJson/fromJson` exist in `tichu_bots`.
- `packages/tichu_table/lib/src/table_host.dart` -- every `SeatingMessage(...)` send (7 places), `movePlayer`, `start({setup, bots, botFactory, createTimer, ...})` (throws unless `bots` names exactly the empty seats), `_seatingChanged`, `close`. A joiner whose link ends on the open table loses its seat.
- `packages/tichu_table/lib/src/table_joiner.dart` -- `case SeatingMessage` at line 217; getters `seating`, `seat`, `refusal`, `session`, `failure` (`TableClosed` with `TableClosedReason.endedByHost | lost`), `connected`, `waiting`.
- `app/lib/link_test/link_test_controller.dart` -- the pattern to follow, not to share: `hostTable` (permissions, `hostingState` with retries for an iPhone, `BleHostLink.start`), `findTables`, `join`, `_onJoiner`, `_stop` (order of closing, role `leaving`), `_screen` (wake lock), `_player` (player id under `playerIdKey`). `LinkTestParts` in `link_test_screen.dart` holds the 2 ports and the wake lock.
- `app/lib/ble/` -- `BleHostLink`, `BleJoinerLink`, `TableFinder`, ports; `BleCentralPort.radioOn`. Fake radio: `app/test/ble/fake_ble.dart`, `fake_time.dart`; a match of 3 phones on it: `app/test/ble/table_over_ble_test.dart`.
- `app/lib/home_screen.dart` -- `_menu` (buttons 184 wide, 44 high; ochre "Continue" or "New match"), `_levels` (the levels with the limits of the level screen), `linkTest` builder.
- `app/lib/app.dart`, `app/lib/main.dart` -- `TichuApp(linkTest: LinkTestParts?)`, real ports and `WakelockPlus.toggle`.
- `app/lib/match/match_screen.dart` -- `MatchScreen({session, onPlayAgain})` disposes its session; failure box at line 604 prints `'$failure'`; `_leave` pops. `result_view.dart` line 183: "Play again" when a winner exists; `back-home` button.
- `app/lib/match/seat_panel.dart` line 282 -- the seat sheet with the bot information from `holders` (works for a `RemoteGameSession`). `app/lib/match/texts.dart` -- `botLevelName`, `informationText`, `seatText` (places 1 right, 2 partner, 3 left).
- `app/lib/bot_levels.dart` -- `BotLevel.of(spec, levels)`, `level.spec(seed)`, `appBotLevels`, `defaultBotLevel`; `app/lib/solo.dart` -- `targetPointsChoices`, `soloTargetPoints`; `app/lib/app_bots.dart` -- `createAppBot`; `app/lib/level_screen.dart` -- the target-points menu and the look of level texts.
- `app/lib/storage.dart` -- `AppStorage`, `playerIdKey`, `MemoryStorage`. `app/lib/look.dart` -- `Wood`, `showPaper`, `OnPaper`, `sheetDecoration`, `Look`.
- `app/test/support.dart`, `app/test/layout_test.dart`, `app/test/l10n_test.dart` -- phone sizes, `loadPhoneFont`, the list of screens that the layout and language tests walk.

## Tasks & Acceptance

**Execution:**
- [x] `packages/tichu_table/lib/src/table_protocol.dart` + `test/table_protocol_test.dart` -- `SeatingMessage` gets `bots` (`Map<int, BotSpec>`, default empty) and `targetPoints` (`int?`); JSON keys `bots` (4 entries, a bot specification or null) and `targetPoints`, both left out when unset, so a message without them has the bytes of today; the parser refuses a bot at a held seat and target points below 1 -- joiners see bots and target before the start.
- [x] `packages/tichu_table/lib/src/table_host.dart` + `test/table_host_test.dart` -- `setBot(seat, spec)` and `setTargetPoints(points)` on the open table (`StateError` after start or close), getters `bots` (the chosen bot of each seat that is empty now) and `targetPoints`; every seating message carries both; each change sends the seating to every joiner and calls the listeners; a chosen bot stays with its seat number through joins, leaves and swaps -- the host is the one source of what the table offers.
- [x] `packages/tichu_table/lib/src/table_joiner.dart` + `test/table_joiner_test.dart` -- getters `bots` and `targetPoints` from the newest seating message.
- [x] `app/lib/ble/bluetooth_parts.dart`, `app/lib/app.dart`, `app/lib/main.dart`, `app/lib/link_test/link_test_screen.dart` and its tests -- move `LinkTestParts` there as `BluetoothParts`; `TichuApp(bluetooth:)` feeds the link test and the table -- one set of radio parts.
- [x] `app/lib/player.dart` + test, `app/lib/storage.dart`, `app/lib/link_test/link_test_controller.dart` -- the stored player id moves out of the link test into a shared function; `playerNameKey`, reading and storing the checked name -- both table flows know the same player.
- [x] `app/lib/table/table_controller.dart` + `app/test/table/table_controller_test.dart` -- a `ChangeNotifier` with the stages looking, opening, joining, open table, match, leaving, and a problem enum for the texts of REQ-47 and REQ-48; it looks for tables, creates a table, joins, swaps, sets levels and target points through the host, starts with `host.start(setup:, bots: host.bots, botFactory:)`, exposes seating, own seat, level of each empty seat, target points, link state and the `GameSession`; it holds the wake lock while at a table and closes host, joiner, finder and links in the order of the link test -- the screens stay free of table objects.
- [x] `app/lib/table/tables_screen.dart`, `app/lib/table/open_table_view.dart`, `app/lib/table/name_sheet.dart` + `app/test/table/tables_screen_test.dart` -- the list with "Create a table", the name sheet, "Connecting", the open table for host and joiner with the seat sheets, the route to `MatchScreen` when the session is there, and the way home after it.
- [x] `app/lib/match/match_screen.dart`, `app/lib/match/result_view.dart` + tests -- `onPlayAgain` may be null and then no "Play again" shows; a `TableClosed` failure shows its text by reason and a button home in place of the raw error, and never covers a match result.
- [x] `app/lib/home_screen.dart` + test -- an outlined button "Play with friends" under "New match" when the app has Bluetooth parts; it opens the tables screen with `_levels`.
- [x] `app/lib/l10n/app_en.arb`, `app_de.arb`, `app/test/l10n_test.dart`, `app/test/layout_test.dart` -- the texts; the new screens and sheets in the walks of both tests, at both sizes.
- [x] `app/test/table/table_match_test.dart` -- the rows E03-REQ-44 and E03-REQ-45 on the fake radio: 2 tables screens (host and joiner) reach the match screen, a match to 250 points ends on both with the same score, the host leaves, the saved solo match is untouched.
- [x] `_bmad-output/initiative-tichu-app/deferred-work.md` -- close the entry on the refused joiner; add what this build leaves.

**Acceptance Criteria:**
- E03-REQ-45: The app shall show a Bluetooth match on `MatchScreen` with no second match screen and no copy of its widgets.
- INV-2: WHEN a joiner shows a bot seat, the app shall take the level and the information from the bot specification that the host sent.
- AD-6: The widgets of `app/lib/table/` shall import no `TableHost`, `TableJoiner`, `BleHostLink` or `BleJoinerLink`.
- E03-REQ-39: WHILE the name sheet shows with a keyboard that covers the lower 200 pixels of an 800 x 360 screen, the app shall keep the field and its button visible.
- INV-3: The app shall add no permission and no package.
- Regression: The 3 simulate gates of CI and every test of today shall pass unchanged, apart from the rename of `LinkTestParts`.

## Implementation Notes

Built on 2026-12-24 on the fake radio only. No phone has run any of it: the row "device" of the story is open.

**Decisions.** Each one is a choice of the builder on a screen or an interface that the plan left open. Q has not seen them.

- `SeatingMessage` carries `bots` (a list of 4, a specification or null for each seat, written only when a bot is named) and `targetPoints` (written only when set). Both keys are optional, so a host of story 3 and the link test still speak version 1. The parser refuses a bot at a seat that a player holds, a list that is not 4 long, and target points below 1.
- `TableHost.setBot` keeps the bot of a seat that a player holds and sends nothing for it: the seat gets the bot back when the player leaves (row E03-REQ-41). `TableHost.bots` names the empty seats only, so `start(bots: host.bots)` always fits.
- One `TableController` (`app/lib/table/table_controller.dart`) is the one place with `TableHost`, `TableJoiner`, the 2 links and the finder. Its stages are `looking`, `opening`, `joining`, `openTable`, `match` and `leaving`. `leaveTable()` goes back to the list and searches again; `close()` ends the visit. A problem before the match is one `TableProblem` of 8, and the list shows its text.
- A refused join closes the table joiner and its link at once and shows the list with the reason (closes the deferred entry on the refused joiner).
- The list knows "Bluetooth is off" from `hostingState` of the peripheral port and from the event `radioOn`, because the central port has no call for the state of the radio. "Try again" shows only when a problem shows and no search runs.
- The name of the player is at most 16 characters as a player counts them (grapheme clusters), after trimming. It is stored under the key `player_name`. `app/lib/player.dart` holds the player id and the name for the link test and the table.
- The name sheet is a dialog at the top of the screen with the title, the field and the ochre button "Go on" in one row. The hint "The others see it at the table" is in the field. The key "done" of the keyboard is the button.
- The open table: the 4 seats as 2 lines of text on the wood (name or "Bot: level", then "you", "your partner" or "opponent"), with no outline. The seats at the sides stand at the edges; a long name takes 2 lines and is not scaled down. The column of 184 at the right has, for the host, the line "Tap a seat to change it.", the outlined button "Target points: 1000" (a menu of the 5 choices of the level screen, with no icon), the ochre "Start match" and the outlined "Leave". A joiner reads the target points and "The host starts the match." there, and "No link to the host. The phone tries again." while its link is down.
- The seat sheet of the host asks, so it has no cross: the bot with how it plays, what it may know and its limits; "Bot level" with one outlined button for each level of the app (the level of the seat is off); "Swap with" with one outlined button for each other seat. A swap button has 2 lines: the place on the screen ("Left", "Partner", "Right", "You", the texts of the match) and who holds the seat, because 2 seats can have the same bot level. An empty seat swaps with a player only: a swap of 2 empty seats changes nothing at the host.
- The seat sheet of a joiner only shows (`ShowSheet` with the cross), and only for a bot seat. A level that this app does not know shows the bot id and no line on how it plays.
- The limits of a bot at a table are those of the level screen of the host (`HomeScreen._levels`). The table edits no limit.
- The match of a table is `MatchScreen(session, onPlayAgain: null)`. The 2 changes of the match screen: with no `onPlayAgain` the result has no "Play again"; a `TableClosed` failure shows "The host has closed the table." or "The link to the table was lost." with the ochre button "Home" in place of the raw error. A closed table shows that text in place of a round result (the round has no next one); nothing covers a match result. Every other failure keeps its raw text for a bug report.
- When the match screen pops, the tables screen closes the controller and pops itself, with every sheet that lay on it. The back button of the phone leaves a table to the list and the list to the home screen.
- The home menu stands closer (gaps of 8, 8, 6 and 0 in place of 12, 18, 8 and 6) only when it has a saved match and the Bluetooth entry: with "Continue", the standing, "New match", "Play with friends" and "Link test" it did not fit 568 x 320.
- `settle` is copied into `app/test/table/table_support.dart`; the link-test tests keep their own.

**Files touched.**

- `packages/tichu_table/lib/src/table_protocol.dart`, `table_host.dart`, `table_joiner.dart`; `packages/tichu_table/test/table_protocol_test.dart`, `table_host_test.dart`, `table_joiner_test.dart`.
- New: `app/lib/ble/bluetooth_parts.dart` (the moved class), `app/lib/player.dart`, `app/lib/table/table_controller.dart`, `tables_screen.dart`, `open_table_view.dart`, `name_sheet.dart`.
- Changed: `app/lib/app.dart`, `main.dart`, `home_screen.dart`, `storage.dart`, `link_test/link_test_screen.dart`, `link_test/link_test_controller.dart`, `match/match_screen.dart`, `match/result_view.dart`, `l10n/app_en.arb`, `l10n/app_de.arb` (37 new texts).
- Tests, new: `app/test/player_test.dart`, `app/test/table/table_support.dart`, `table_controller_test.dart`, `tables_screen_test.dart`, `table_match_test.dart`. Changed: `app/test/support.dart`, `match_screen_test.dart`, `layout_test.dart`, `l10n_test.dart`, `link_test/link_test_screen_test.dart` (the rename only).
- `_bmad-output/initiative-tichu-app/deferred-work.md`: one entry resolved, 5 added.
- Not touched: `app/lib/ble/` beyond the new file, every `pubspec.yaml`, the Android manifest and the iOS plist, `tableProtocolVersion` (still 1).

**Surprises.**

- A player that plays through its game session can get `notYourTurn`: a bot bombs while the move of the player is on its way. The helper `SeatPlayer` of the tests counts such answers and no test demands zero.
- A `createTable` or a `join` that the player cancels could turn the wake lock on after the stop. Both now check the run before the wake lock.
- The key of a `Dialog` is on a widget as large as the screen. The test of the name sheet failed on it; the key is on the sheet now.
- 16 wide letters at 18 pixels do not fit half of the table on a 568 wide screen. The first version scaled the name down to 10 pixels; the layout test failed, and the name wraps now.
- The last trick stays for its moment before the match result shows: the test of the whole match waits 5 s of test time before it reads the result.
- The rename to `bluetooth:` made one line of `link_test_screen_test.dart` too long; the formatter wrapped it.

**Tests not seen failing first.**

- `packages/tichu_table`: the new tests of the protocol, the host and the joiner failed first as a compile error (the members did not exist), not as a failed expectation.
- `app/test/player_test.dart`: failed first because `player.dart` did not exist.
- `app/test/table/table_controller_test.dart` (41 tests): written before the controller, first run after it; all passed at the first run except the one on `SeatPlayer.rejections`, whose expectation was wrong (see Surprises) and was taken out.
- `app/test/match_screen_test.dart`, group "E03-REQ-45 the match of a Bluetooth table": 4 tests failed for the right reason before the change (the closed text, the lost text, the German texts, "Next round" after a closed table). 5 passed at once: no "Play again" (seen only as a compile error), the round result of a table match, the match result that nothing covers, the raw text of another error, the bot information on a joiner.
- `app/test/table/tables_screen_test.dart` (54 tests): written before the 3 widget files, first run after them. 2 failed for a real reason (the key of the name sheet, twice). The other tests passed at the first run. To check that they can fail, 12 faults were put into the widgets one at a time (left and right swapped, no closing of sheets, no pop after the match, back always allowed, wrong team text, "Try again" always, swap of 2 empty seats, a sheet for every seat on a joiner, the current level on, no question for the name, "Play again" at a table, no close after the match). 11 made tests fail. The last one, no `controller.close()` after the match, fails no test: the screen is disposed right after and closes the controller too. The test on the sheet under the match was made stronger after its fault passed.
- `app/test/layout_test.dart`, group "the Bluetooth table" (28 tests): 3 kinds failed first for a real reason (the home menu at 568 x 320, the scaled name, a wrong card text in the test itself). The others passed at the first run.
- `app/test/l10n_test.dart` (2 new tests) and `app/test/table/table_match_test.dart` (3 tests): passed at the first run, apart from the wait for the last trick. The fault "Play again at a table" makes the whole-match test fail.

**Checks at the end.**

- `packages/tichu_table`: `dart analyze --fatal-infos` no issues; `dart test` 393 passed.
- Repo root: `simulate --matches 200 --seed 1 --joiners 3` finished 200, failed 0; `--matches 100 --seed 1 --joiners 3 --drops 20` finished 100, failed 0; `--matches 50 --seed 1 --joiners 1` finished 50, failed 0.
- `app`: `flutter gen-l10n` with no untranslated text; `flutter analyze` no issues; `flutter test` all passed (689 tests).
- `dart format --output=none --set-exit-if-changed` on the 30 touched Dart files: exit 0.
- No `git add`, no commit, no push.

## Plan Change Log

## Review Triage Log

Review pass 1, 2026-12-24, lens `quick`, 2 reviewers with no context: A (table package, controller, player, link test) and B (screens, match screen, texts, tests). 22 findings: high 1, medium 4, low 9, false 4, maybe-false 2, and 2 that name the same thing twice. No finding touches the frozen intent or needs another plan, so no loopback. The main session applied the patches, test first where a test can show the fault.

| # | Finding | Verdict | Route | Evidence and action |
|---|---------|---------|-------|---------------------|
| A1 | The plugin sends the state of Bluetooth to a new listener of `radioOn`; the controller read it as a change. Android, first visit: a second permission request fails and the list shows the permission text with no search. iPhone without permission: "Bluetooth is off". | high | patch | Confirmed in `universal_ble-3.5.1/lib/src/utils/universal_ble_stream_controller.dart` (`onListen` adds `initialEvent`). `_onRadio` now acts on a change only: "off" ends a search that runs, "on" starts one after "off", and nothing while a search starts. The fake central refuses a second permission request like the plugin. 2 tests, red first. |
| A2 | "Back" while the radio still starts to advertise: the late close of that link stops the advertising of the next table, with no text. | medium | patch | Confirmed by reading `createTable` and `BleHostLink.close`. The start of the host link is one step (`_startHostLink`); `_stop` waits for it in the stage `leaving`. Test with a held start, red first (the stage was `looking`). |
| A3 | `_stop` does not wait for the link of a joiner that closed itself. | maybe-false | defer | The reviewer found no failing order, and neither did I. Deferred with the device test. |
| A4 | On Android each failure of the first start to advertise reads "allow Bluetooth". | medium | patch | Confirmed (`atFailure` stayed `noPermission`). After a failed start the controller asks the radio again: only "no permission" keeps the permission text. Test, red first. |
| A5, B7 | A storage that fails in `open()` leaves the list with no text. | low | reject | Real by reading, but `SharedPreferences` failing at a read or a write is not an everyday case, and the fix is a new problem state with 2 texts. The error reaches the error handler of Flutter. |
| A6 | A name from another phone is not checked by the host. | low | reject | All phones run this app (friends, no protection between phones); the seat plate limits its lines. |
| A7 | `player_name` and `player_id` are stored with no schema version (spine, Storage). | low | defer | True for both keys; `player_id` is from story 3. E04 defines the stored settings; deferred there. |
| A8, B14 | The log lines "table opened" and "4 of 4 seats held" of OKR-6 can be read on no screen. | medium | defer | True: only the link test shows a log. Story 5 measures OKR-6; noted on its ticket and deferred. |
| A9 | The cancel paths of the controller have few tests. | low | patch | Tests added with A1, A2 and A4 (a cancel during the start, a radio event during the start of a search). The other cases stay open: the fake has no held scan stop. |
| B1 | The home screen with the line on an unreadable save and the Bluetooth entry does not fit 568 x 320. | medium | patch | Confirmed by a new state in the layout test: "Link test" ended at 324.4 of 320 in German. The menu stands closer in that state too. Red first. |
| B2 | `expectWhole` of the layout test could not fail on a scaled text. | low | patch | Confirmed: both widths came from one render box. It compares the rectangle on the screen now. No text was scaled. |
| B3 | The test "an open sheet goes away" did not pin the close at the start of the match. | false | patch | The finder now also looks under the match screen. With that the test fails when the close is taken out (tried), and it passed with the code as built: the code was right, the test was weak. |
| B4 | "Try again" showed for a moment after each return to the list, a tap there dropped the reason, and the buttons moved when it came or went. | low | patch | Confirmed by reading. The button has the last place, which stays empty without it, and it is not there while a search starts (`startingSearch`). Test, red first. |
| B5 | A seat sheet stayed open as a bare name when its seat got a player, and the sheet of the host changed under the finger. | medium | patch | Confirmed. Every sheet closes when the seating changes. The buttons of the sheet close it before they change the table: the first version of the fix popped the screen too, and 2 older tests caught it. Test, red first. |
| B6 | The stage `leaving` has no way out when a radio call never returns. | maybe-false | defer | Only a phone can show it; the link test has the same stage. Deferred with the device test. |
| B8 | A closed table takes the place of a round result. | false | reject | Meant: the player must learn that the table is gone, and "Next round" of that result is dead. The match result stays, as the matrix asks. |
| B9 | Text below the sizes of DESIGN.md: 13 on the swap buttons, 15 for 3 lines on the wood. | low | patch | The lines on the wood use `bodyLarge` (17), the place line of a swap button is 14. The layout tests pass at both sizes. |
| B10a | Sentences lie on the wood, not on paper. | false | reject | The match screen has its lines on the wood too (`messageStyle`). The look of the open table is an assumption that Q sees with the images. |
| B10b | The line "no link" had the colour of the wish. | low | patch | DESIGN: no second accent colour, also not for errors. The line has the colour of the other lines now. |
| B10c | The level of a seat was drawn as "off" in the seat sheet. | low | patch | "Off" means "not possible yet". The level of the seat is the dark button now; a tap on it closes the sheet. Test, red first. |
| B11 | German: "erneut" beside "nochmals", "zwei" beside digits. | low | patch | "Das Telefon versucht es nochmals.", "zwischen 2 Runden". |
| B12 | The German widget test visits a part of the new screens. | low | reject | No English text is hard-coded today; the arb test and the layout test in German cover the texts and the sizes. |
| B13 | The test of the bot information in a match of a joiner used a fake session. | low | patch | New test on the fake radio: a joiner taps a bot seat in a real table match and reads the level of the host. It passed at the first run. |

Also from the main session's own reading: `startMatch` no longer falls back to the solo target when the host has none (it is always set), and `_afterMatch` no longer closes the controller a second time (the disposal of the screen does it).

Checks after the patches, run by the main session: `packages/tichu_table` `dart analyze --fatal-infos` no issues and `dart test` 393 passed (no file of the package changed after that run); `simulate --matches 200 --seed 1 --joiners 3` finished 200, failed 0; `simulate --matches 100 --seed 1 --joiners 3 --drops 20` finished 100, failed 0; `app` `flutter analyze` no issues, `flutter test` 698 passed; format clean on every touched Dart file. Tests of the patches that were not seen failing first: B13 (passed at once), the test that a level change leaves a joiner's sheet open (a guard for the fix of B5), and the final form of the A4 test (red before the fix in its first form).

## Design Notes

- One screen widget owns one `TableController` for the whole visit. It shows the list, the open table, and pushes `MatchScreen` once when `controller.session` appears. When that route pops, it tells the controller to leave and pops itself, so the player is home. `MatchScreen` disposes the session; the controller closes the host or the joiner after it (`LocalGameSession.dispose` is safe twice).
- A problem before the match (refused, table closed, table lost, radio) ends the table objects and returns to the list with the text. A problem during the match stays on the match screen as the session's failure.
- The controller makes the bot specifications: at "Create a table" each of the 4 seats gets `defaultBotLevel.spec(seed * 4 + seat)`, a level change replaces the one of its seat. A joiner turns a received specification into a level with `BotLevel.of(spec, appBotLevels)`.
- The open table is drawn like the table of the match seen from above, names on the wood in the manner of the seat plates, a column of 184 at the right with the target points, the ochre "Start match" (host) or the line "The host starts the match." (joiner), and the outlined "Leave". A tap target is 44 high or more. A seat sheet of the host lists the 4 levels (empty seat) and "Swap with" for each other seat.
- The name sheet sits at the top of the screen with field and button in one row: a landscape keyboard covers the lower half.
- An empty seat for which the host sent no bot (a table of the link test) reads "Free". A joiner with no seat at a table whose match runs reads one line that the host can give a seat between rounds, and "Leave".
- The link-test controller keeps its own wiring. Sharing it with the table controller would tie a test tool to the product flow; story 4's epic line plans its removal after the device gate.

## Verification

**Commands:**
- `cd packages/tichu_table && dart analyze --fatal-infos && dart test` -- expected: no issues, all pass
- `dart run tichu_table:simulate --matches 200 --seed 1 --joiners 3` and `dart run tichu_table:simulate --matches 100 --seed 1 --joiners 3 --drops 20` (repo root) -- expected: `failed 0`
- `cd app && flutter gen-l10n && flutter analyze && flutter test` -- expected: no issues, all pass
- `dart format --output=none --set-exit-if-changed <touched files>` -- expected: exit 0

**Environment:**
- Flutter is at `/opt/flutter-sdk/flutter`: start every shell command with `export PATH=/opt/flutter-sdk/flutter/bin:$PATH`. `flutter pub get` runs at the repo root (a plain `dart pub get` fails). The machine has 4 cores and no Android SDK or Xcode: no device build.
- Import `package:material_ui/material_ui.dart`, as the other screens do. The generated l10n files are git-ignored: run `flutter gen-l10n` in `app` after each change of an arb file.
- Format only the files you touched; never `dart format .` at the repo root.
- One test at a time: write it, see it fail for the right reason, make it pass. Never skip or weaken a test. Do not commit, do not push, do not run `git add`.
- Append to `## Implementation Notes` of this plan: decisions, files touched, surprises, and each test you did not see fail first.

**Manual checks (if no CLI):**
- Q, at the end: create a table on one phone, join from a second, swap seats, start, play to the result on both (row "device" of the story).

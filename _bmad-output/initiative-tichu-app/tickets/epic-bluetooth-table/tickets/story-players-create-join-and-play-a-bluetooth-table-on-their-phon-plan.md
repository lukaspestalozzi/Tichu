---
title: 'Players create, join and play a Bluetooth table on their phones'
type: feature
ticket: '4'
created: '2026-12-24'
status: in-progress
baseline_revision: '22a5ddb1504973e2b1d645b999e2591f81b3a142'
route: full
route_source: auto
risk: medium
review: quick
review_source: pinned
lenses_ran: []
review_loop_iteration: 0
context:
  - _bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md
  - _bmad-output/initiative-tichu-app/tickets/epic-bluetooth-table/epic-bluetooth-table.md
  - _bmad-output/initiative-tichu-app/tickets/epic-bluetooth-table/tickets/story-players-create-join-and-play-a-bluetooth-table-on-their-phon.md
  - _bmad-output/initiative-tichu-app/tickets/epic-ui-overhaul/design/DESIGN.md
  - _bmad-output/initiative-tichu-app/tickets/epic-ui-overhaul/design/EXPERIENCE.md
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
- [ ] `packages/tichu_table/lib/src/table_protocol.dart` + `test/table_protocol_test.dart` -- `SeatingMessage` gets `bots` (`Map<int, BotSpec>`, default empty) and `targetPoints` (`int?`); JSON keys `bots` (4 entries, a bot specification or null) and `targetPoints`, both left out when unset, so a message without them has the bytes of today; the parser refuses a bot at a held seat and target points below 1 -- joiners see bots and target before the start.
- [ ] `packages/tichu_table/lib/src/table_host.dart` + `test/table_host_test.dart` -- `setBot(seat, spec)` and `setTargetPoints(points)` on the open table (`StateError` after start or close), getters `bots` (the chosen bot of each seat that is empty now) and `targetPoints`; every seating message carries both; each change sends the seating to every joiner and calls the listeners; a chosen bot stays with its seat number through joins, leaves and swaps -- the host is the one source of what the table offers.
- [ ] `packages/tichu_table/lib/src/table_joiner.dart` + `test/table_joiner_test.dart` -- getters `bots` and `targetPoints` from the newest seating message.
- [ ] `app/lib/ble/bluetooth_parts.dart`, `app/lib/app.dart`, `app/lib/main.dart`, `app/lib/link_test/link_test_screen.dart` and its tests -- move `LinkTestParts` there as `BluetoothParts`; `TichuApp(bluetooth:)` feeds the link test and the table -- one set of radio parts.
- [ ] `app/lib/player.dart` + test, `app/lib/storage.dart`, `app/lib/link_test/link_test_controller.dart` -- the stored player id moves out of the link test into a shared function; `playerNameKey`, reading and storing the checked name -- both table flows know the same player.
- [ ] `app/lib/table/table_controller.dart` + `app/test/table/table_controller_test.dart` -- a `ChangeNotifier` with the stages looking, opening, joining, open table, match, leaving, and a problem enum for the texts of REQ-47 and REQ-48; it looks for tables, creates a table, joins, swaps, sets levels and target points through the host, starts with `host.start(setup:, bots: host.bots, botFactory:)`, exposes seating, own seat, level of each empty seat, target points, link state and the `GameSession`; it holds the wake lock while at a table and closes host, joiner, finder and links in the order of the link test -- the screens stay free of table objects.
- [ ] `app/lib/table/tables_screen.dart`, `app/lib/table/open_table_view.dart`, `app/lib/table/name_sheet.dart` + `app/test/table/tables_screen_test.dart` -- the list with "Create a table", the name sheet, "Connecting", the open table for host and joiner with the seat sheets, the route to `MatchScreen` when the session is there, and the way home after it.
- [ ] `app/lib/match/match_screen.dart`, `app/lib/match/result_view.dart` + tests -- `onPlayAgain` may be null and then no "Play again" shows; a `TableClosed` failure shows its text by reason and a button home in place of the raw error, and never covers a match result.
- [ ] `app/lib/home_screen.dart` + test -- an outlined button "Play with friends" under "New match" when the app has Bluetooth parts; it opens the tables screen with `_levels`.
- [ ] `app/lib/l10n/app_en.arb`, `app_de.arb`, `app/test/l10n_test.dart`, `app/test/layout_test.dart` -- the texts; the new screens and sheets in the walks of both tests, at both sizes.
- [ ] `app/test/table/table_match_test.dart` -- the rows E03-REQ-44 and E03-REQ-45 on the fake radio: 2 tables screens (host and joiner) reach the match screen, a match to 250 points ends on both with the same score, the host leaves, the saved solo match is untouched.
- [ ] `_bmad-output/initiative-tichu-app/deferred-work.md` -- close the entry on the refused joiner; add what this build leaves.

**Acceptance Criteria:**
- E03-REQ-45: The app shall show a Bluetooth match on `MatchScreen` with no second match screen and no copy of its widgets.
- INV-2: WHEN a joiner shows a bot seat, the app shall take the level and the information from the bot specification that the host sent.
- AD-6: The widgets of `app/lib/table/` shall import no `TableHost`, `TableJoiner`, `BleHostLink` or `BleJoinerLink`.
- E03-REQ-39: WHILE the name sheet shows with a keyboard that covers the lower 200 pixels of an 800 x 360 screen, the app shall keep the field and its button visible.
- INV-3: The app shall add no permission and no package.
- Regression: The 3 simulate gates of CI and every test of today shall pass unchanged, apart from the rename of `LinkTestParts`.

## Implementation Notes

## Plan Change Log

## Review Triage Log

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

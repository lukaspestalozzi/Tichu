---
title: 'A player drops and rejoins on the phone, and 4 phones finish their test matches'
type: feature
ticket: '5'
created: '2026-12-24'
status: built
baseline_revision: 'fec57caeb3f8ecdef25c91a2cf9cbeb45da5c592'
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
  - _bmad-output/initiative-tichu-app/tickets/epic-bluetooth-table/tickets/story-a-player-drops-and-rejoins-on-the-phone-and-4-phones-finish.md
  - _bmad-output/initiative-tichu-app/tickets/epic-ui-overhaul/design/DESIGN.md
  - _bmad-output/initiative-tichu-app/tickets/epic-ui-overhaul/design/EXPERIENCE.md
  - docs/link-test.md
  - _bmad-output/initiative-tichu-app/deferred-work.md
---

<frozen-after-approval reason="human-owned intent — do not modify unless human renegotiates">

## Intent

**Traces:** E03-REQ-49, E03-REQ-50, E03-REQ-51, E03-REQ-52, E03-REQ-53, E03-REQ-54, E03-REQ-56, E03-REQ-57, OKR-5, OKR-6, INV-4, INV-7

**Problem:** The table host of story 2 lets a seat wait for its player, seats a stand-in bot, gives the seat back and seats a new player between rounds. The phones of story 4 show none of it: a match stands still when a player drops, no phone says why, and the host player has nothing to tap.

**Approach:** The match screen reads the wait and the stand-in from the holders of its session view and shows them at the seat. One optional object of the table gives the match screen what only a table has: the stand-in bot and the seat for a waiting player on the host, the state of the own link on a joiner, the question before a leave, and the drops on the result of the host. A joiner stores a small record while its match runs, and the home screen offers the way back at the next start of the app.

Q said on 2026-12-24 "cant test yet. but merge and continue. i will test everything at the end": the story is built on a Bluetooth link that has run on no phone. The Notes of the story mark the builder's choices as assumptions; Q has not seen them.

## Boundaries & Constraints

**Always:** INV-4: every phone reads the state of a seat from the holders of its own session view; the table object adds actions and counts, never a second state of a seat. INV-7: every new text in `app_en.arb` and `app_de.arb`, German with Swiss spelling (ss). The look follows `DESIGN.md` and `EXPERIENCE.md`: a notice is text on the wood, a question or a choice is paper (`showPaper`, `OnPaper`, `sheetDecoration`), at most one ochre (filled) button on a screen or sheet, no new colour, buttons 44 high, text at least 16 on a 360-high phone and 14 on a 320-high one. A solo match passes no table object and looks and behaves as before. The host starts no bot by itself and runs no timer for a seat. A sheet button closes its sheet first and changes the table after that. A tap that comes too late (the player is back, the round has gone on) changes nothing and throws nothing. The record for the rejoin is a stored value: JSON with a schema version; a record that cannot be read is deleted with a log line (AD-8). Packages do not print; an exception means a bug.

**Never:** No change of the table protocol, the table schema or the engine schema. No handling of a host whose Bluetooth goes off (stays in `deferred-work.md` until a phone has shown what the radio does). No way out of the stage `leaving`. No log screen, no settings (E04). No saved Bluetooth match. No "Play again" at a table. No removal of the link test. No split or reorder of `match_screen.dart` beyond the hooks that this story needs. No claim in a document that the table works on a phone.

## I/O & Edge-Case Matrix

| ID | Scenario | Input / State | Expected Output / Behavior | Error Handling |
|----|----------|--------------|---------------------------|----------------|
| E03-REQ-49 | A seat waits | A holder `HumanHolder(waiting: true)` in the view | The seat shows the name of the player and the word "waits", on every phone; gone when the holder waits no more | No error expected |
| E03-REQ-49 | The table waits for that seat | The seat is in `seatsToAct` (the turn, an exchange, a Grand Tichu answer) | One line in the middle: "The table waits for {name}."; on the host with "Tap the name to seat a bot." | No error expected |
| E03-REQ-49 | Own link gone | Joiner, `linked` false, no failure yet | A line says that the phone has no link and tries again; gone when the link is back | After 60 s the failure of the next row |
| E03-REQ-52 | Table lost in a match | `TableClosed(lost)` as the failure of the session | Text: the link was lost and the match has ended; the button home; no raw error | No error expected |
| E03-REQ-56 | Stand-in | The host player taps the waiting seat, then a level | The sheet names the player and offers each level of the table; the tap closes it and seats a bot of that level | Player back before the tap: nothing changes |
| E03-REQ-56 | Not the host | A joiner taps the waiting seat | The same sheet with no buttons | No error expected |
| E03-REQ-50 | Stand-in bot | A holder `BotHolder(standInFor: name)` | The seat shows "Bot for {name}"; its sheet names level and information (INV-2) | No error expected |
| E03-REQ-57 | A player waits, round result | Host, `waitingPlayers` not empty, phase `roundEnd` | A line names the oldest waiting player, with the button "Give a seat"; its sheet lists the seats of the bots of the table (no stand-in); a tap seats the player | Round gone on before the tap: nothing changes |
| E03-REQ-57 | A player waits, other phases | Host, phase not `roundEnd`, or the match result | No line and no button | No error expected |
| E03-REQ-57 | The waiting phone | Seating with no own seat | The text of story 4; with no empty seat in the seating: "No seat is free at this table." | The match ends: the host sends "table ended", the phone is on the list with the text of a closed table |
| E03-REQ-53 | Host leaves a running match | "Leave the match" or the back button, phase not `matchEnd`, no failure | Paper: "End the table for all players?" with "End the table" and "Stay" (filled) | "Stay" and a tap beside the sheet change nothing |
| E03-REQ-53 | Joiner leaves a running match | The same on a joiner | Paper: leave the table, the seat waits, the player can come back; "Leave" and "Stay" (filled) | The same |
| E03-REQ-53 | Leave with no question | Match result, a failure, or a solo match | As before this story | No error expected |
| E03-REQ-54 | Drops on the result | Match result of the host | A line with the number of drops and of rejoins, also 0 and 0; no such line on a joiner or in a solo match | No error expected |
| OKR-6 | Time to the table | 4 players were seated before the start | The match result of the host says after how many seconds (rounded up) 4 players were seated, counted from "Create a table"; no line when a bot sat at the start | No error expected |
| E03-REQ-51 | Record | A joiner gets its game session | The record (Bluetooth id and name of the table) is stored; it is deleted at the match result and at a closed or lost table; it stays at a leave and at a stop of the app | A storage that fails: a log line, the match goes on |
| E03-REQ-51 | Offer | The app starts with a record | Paper on the home screen: the player left {name}'s table while the match ran; "Back to the table" (filled) and "No"; one time per start of the app | Unreadable record: no sheet, deleted, log line |
| E03-REQ-51 | "No" | Tap | The record is deleted; no sheet at the next start | No error expected |
| E03-REQ-51 | "Back to the table" | Tap; the table advertises | The tables screen opens, looks for the table (same Bluetooth id, or same name when the name is not empty), joins it with no tap and shows the match screen with the seat | The host refuses or the table is closed: the text of story 4 on the list |
| E03-REQ-51 | The table is gone | Tap; no such table | The list shows with a line "Looking for {name}'s table …"; "Create a table", a tap on a table and "Back" work and end that search | No error expected |

</frozen-after-approval>

## Code Map

- `packages/tichu_table/lib/src/table_host.dart` -- `_peerGone` (a seated link ends after the start: the drop), `_onHello` (the line "its player is back": the rejoin), `_seatingChanged`/`_held` (seats held), `start` (`session.done.then`), `seatStandIn`, `seatWaitingPlayer`, `waitingPlayers`, `_endLinks`, `_clock`. A normal end of the match tells the waiting players nothing today.
- `packages/tichu_table/lib/src/seat_driver.dart` -- `HumanHolder(name, waiting:)`, `BotHolder(spec, standInFor:)`: what every phone gets in `SessionView.holders`.
- `packages/tichu_table/lib/src/table_joiner.dart` -- `connected`, `waiting`, `session`, `failure` (`TableClosed`).
- `app/lib/table/table_controller.dart` -- the one holder of host, joiner, links, finder. `_onJoiner` (the session of a joiner appears), `join(FoundTable)`, `_startSearch` (`TableFinder(_central, onChange: _notify)`), `linked`, `levels`, `_seed`, `level.spec(seed)`, `_toList`, `_stop`.
- `app/lib/table/tables_screen.dart` -- owns the controller, pushes `MatchScreen(session:, onPlayAgain: null)` in `_openMatch`, pops itself in `_afterMatch`; `_list`/`_sheet` (the list with the problem text). `open_table_view.dart` line 53: the text of a waiting phone (`table-waiting`).
- `app/lib/match/match_screen.dart` (874 lines) -- `_leave`, `_menu` ("Leave the match"), no `PopScope` yet; the failure box at line 615 (`tableProblemClosed`, `tableProblemLost`, button `failure-home`); the middle lines `line(key, text, top)` per phase from line 688; `Listenable.merge([_controller, _trick, _moments])`.
- `app/lib/match/seat_panel.dart` -- `SeatPlate` (name, won tricks, card count, call, state; `FittedBox` scales a seat down), `seatName`, `seatState`, `showSeatInformation` (paper beside the seat, closes at a tap anywhere).
- `app/lib/match/result_view.dart` -- the buttons of the round and match result from line 150; `match_controller.dart` -- `holders`, `seatAt`, `positionOf`, `canStartNextRound`, `failure`.
- `app/lib/home_screen.dart` -- `tables` builder `(context, levels)`, `showPaper` in `_askReplace`; `app/lib/app.dart` line 126 builds `TablesScreen`. `app/lib/storage.dart` -- keys and `AppStorage`. `app/lib/player.dart` -- the pattern for a small stored value.
- `app/lib/match/texts.dart` -- `botLevelName`, `informationText`, `seatText`. `app/lib/match/styles.dart`, `app/lib/look.dart` -- text styles and paper.
- Tests: `app/test/support.dart` (`pumpTableMatch` with `FakeGameSession` and `holders`, `loadPhoneFont`), `app/test/table/table_support.dart` (`TablePhone`, `SeatPlayer`, `settle`), `app/test/ble/fake_ble.dart` (`FakeRadio.breakConnection`, `switchBluetooth`), `app/test/table/table_match_test.dart` (a whole match of 2 phones), `app/test/layout_test.dart` and `l10n_test.dart` (the lists of screens they walk), `packages/tichu_table/test/table_host_test.dart`.

## Tasks & Acceptance

**Execution:**
- [x] `packages/tichu_table/lib/src/table_host.dart`, `test/table_host_test.dart` -- getters `drops` and `rejoins` (counted where the log lines of E03-REQ-29 are written, during a running match only) and `seatedAfter` (the time from the opening to the first moment when all 4 seats had a player before the start, else null); at a normal end of the match each waiting player gets `TableEnded` and its link ends -- E03-REQ-54, OKR-6, E03-REQ-57.
- [x] `app/lib/match/match_table.dart` (new) -- `abstract interface class MatchTable implements Listenable`: `isHost`, `linked`, `levels`, `waitingPlayers`, `drops`, `rejoins`, `seatedAfter`, `seatStandIn(seat, level)`, `seatWaitingPlayer(playerId, seat)` -- the one object of the table for the match screen.
- [x] `app/lib/table/table_controller.dart`, `app/test/table/table_controller_test.dart` -- implements `MatchTable`; both actions check the state first and do nothing when it has changed -- E03-REQ-56, E03-REQ-57.
- [x] `app/lib/match/seat_panel.dart`, `app/lib/match/match_screen.dart`, `app/lib/match/table_notices.dart` (new, the widgets and sheets of this story), `app/test/match_screen_test.dart` -- `MatchScreen(table: MatchTable?)`; the notice of a waiting seat, the name of a stand-in bot, the middle line, the line of the own link, the seat sheet with the levels for the host -- E03-REQ-49, 50, 56.
- [x] `app/lib/match/match_screen.dart`, `table_notices.dart`, tests -- the question before a leave (`PopScope` and "Leave the match"), host and joiner; the text of a lost table -- E03-REQ-53, E03-REQ-52.
- [x] `app/lib/match/result_view.dart`, `table_notices.dart`, tests -- on the host: the waiting player with "Give a seat" and its sheet on the round result; the drops, the rejoins and the time to 4 players on the match result -- E03-REQ-57, E03-REQ-54, OKR-6.
- [x] `app/lib/table/open_table_view.dart`, test -- "No seat is free at this table." for a waiting phone -- E03-REQ-57.
- [x] `app/lib/table/rejoin.dart` (new), `app/lib/storage.dart`, `app/test/table/rejoin_test.dart` -- the record with read, store, delete -- E03-REQ-51.
- [x] `app/lib/table/table_controller.dart`, `tables_screen.dart`, tests -- store and delete the record; `TablesScreen(rejoin:)` and the search that joins by itself; the line on the list -- E03-REQ-51.
- [x] `app/lib/home_screen.dart`, `app/lib/app.dart`, `app/test/home_screen_test.dart` or the test file that holds the home tests -- the offer at the start of the app -- E03-REQ-51.
- [x] `app/lib/l10n/app_en.arb`, `app_de.arb`, `app/test/l10n_test.dart`, `app/test/layout_test.dart` -- every new text in both languages; every new state and sheet at 800 x 360 and 568 x 320 in both languages -- INV-7.
- [x] `app/test/table/table_match_test.dart` -- one match on the fake radio with a drop, a stand-in bot, a rejoin and a new player between rounds, through the controllers -- INV-4.
- [x] `_bmad-output/initiative-tichu-app/deferred-work.md`, `docs/link-test.md` -- mark what this story resolves (the match that stands still, the host that closes with no question, the waiting player who is not told, the OKR-6 times); add what it leaves; a short part in `docs/link-test.md` on the drop test and the 5 matches with 4 phones.

**Acceptance Criteria:**
- INV-4: WHEN a player drops, a stand-in bot is seated, a player rejoins or a new player is seated, the host and each linked joiner shall show the same state version and the same holders.
- E03-REQ-51, E03-REQ-22: WHEN a phone with a record joins its table again with a new controller on the same storage, the phone shall show the match screen with its old seat and its hand.
- INV-7: The app shall show every new text in English and in German, with no English word on a German phone.
- Solo match: The widget tests of the match screen, the result and the home screen that exist before this story shall pass with no change to their expectations, apart from tests that this story names in its Implementation Notes with the reason.
- Layout: WHILE a seat waits, a stand-in bot plays, a line of this story shows or a sheet of this story is open, at 800 x 360 and 568 x 320 in both languages, no text shall overflow or lie under another one, and no text of a seat shall be scaled below 14.
- OKR-5, OKR-6 (measure, Q on 4 phones): 5 matches; the result of the host names the drops, the rejoins and the time to 4 seated players.

## Implementation Notes

2 implementers did this work. The first one was cut off with no report; the second one read that work against this plan, kept or changed it, and did the rest. No phone has run any of it.

**Decisions**

- Middle line: with a trick or a question to the player in the middle of the table, the line lies just above the hand (`TableNotice`, `TableLayout.notice`). On a narrow screen at a table, or while a line shows, the points move to the top left under the wish, so that the line has room.
- A round result covers the seats. The line "The table waits for {name}." stands there too, and the host player gets a button "Seat a bot" that opens the same seat sheet. The plan names no such button; without it the host player could not reach the seat.
- "Home" on a round result ends the visit like "Leave the match", so it asks the same question.
- Text of the own link: `tableNoLink` "No link to the table. The phone tries again." The counts read "Drops: 1, rejoins: 1", also 0 and 0.
- The name of a stand-in bot takes 2 lines at a table where one line is too narrow, and is cut with "…" after that. The sheet has the whole name.
- `seatedAfter` counts from the tap on "Create a table": the controller adds the time that the radio took to start. On a phone with no stored player name the count starts when the name is given, since the name sheet comes first.
- Record: the steps with the storage run one after the other, so a delete never overtakes the store before it. Beyond the plan, the record of a table is also deleted when a join of that table ends with "table full" or with a closed table. "That table" is the table the phone looked for, or one with the Bluetooth id of the record; another table with the same name leaves the record alone. A refusal for another version of the app keeps it.
- Search of a rejoin: the phone joins the first table of the list that fits the record. When 2 tables fit at the same moment, the one with the exact Bluetooth id wins over one with the same name; a table with the same name that the scan reports first is joined first.
- A tap beside the offer is no answer: the record stays, and the next start asks again.
- `match/` imports no Bluetooth: the match screen knows `MatchTable` only. `lib/table/rejoin.dart` is a 4th file with stored or radio data in `lib/table`, and the AD-6 test names it.

**Files**

- New: `app/lib/match/match_table.dart`, `app/lib/match/table_notices.dart`, `app/lib/table/rejoin.dart`, `app/test/home_screen_test.dart`, `app/test/table/rejoin_test.dart`.
- Changed in `packages/tichu_table`: `lib/src/table_host.dart`, `test/table_host_test.dart`.
- Changed in `app/lib`: `app.dart`, `home_screen.dart`, `storage.dart`, both arb files, `match/match_screen.dart`, `match/result_view.dart`, `match/seat_panel.dart`, `match/table_layout.dart`, `table/open_table_view.dart`, `table/table_controller.dart`, `table/tables_screen.dart`.
- Changed in `app/test`: `l10n_test.dart`, `layout_test.dart`, `match_screen_test.dart`, `support.dart`, `table/table_controller_test.dart`, `table/table_match_test.dart`, `table/table_support.dart`, `table/tables_screen_test.dart`.
- Documents: `deferred-work.md`, `docs/link-test.md`.

**Taken over from the first implementer**

- `table_host.dart` with its 11 tests. Against stubs of the getters and the old host 5 of the 11 failed for the right reason. The other 6 say that something does not happen, and passed.
- `match_table.dart`, `rejoin.dart`, the storage key, most of the texts, and the tests of the controller. With stubs in the controller 20 of the tests of story 5 failed, then passed with the implementation.
- `rejoin_test.dart` (18 tests): nobody that left a record has seen them fail.

**Tests not seen failing first**

- The widget tests of this story in `match_screen_test.dart` and `tables_screen_test.dart`, `home_screen_test.dart`, the l10n test and the INV-4 match in `table_match_test.dart` came after the code.
- As a check, 14 single faults were put into the code afterwards, one at a time: no waiting seat found, a stand-in seat offered to a new player, the waiting player shown on a joiner, the seconds rounded down, no "waits", a question at the match result, a back button with no question, "Stay" that leaves, no "No seat is free", no join by itself, a level tap after the player is back, a record that stays at the match result, "No" that keeps the record, an offer with no Bluetooth. Each one made at least one test fail. The l10n test and the INV-4 match had no such check.
- The new layout tests failed at first and led to changes: the exchange prompt under the line, dialog buttons 40 high, a German "Grand Tichu" below 14, an offer sheet too high for 320.

**Changed expectations of older tests**, all of them tests of a Bluetooth table, none of a solo match:

- `match_screen_test.dart` (2) and `table_match_test.dart` (1): the text of a table that is lost in a match is new (E03-REQ-52).
- `table_match_test.dart` (1) and `tables_screen_test.dart` (3): a leave of a running match now answers the question first (E03-REQ-53).
- `tables_screen_test.dart`, AD-6: 4 files, not 3 (`rejoin.dart`).

**Surprises**

- On the fake clock with a bot pace of 0 a whole round runs in one step. The INV-4 match gives the bots 100 ms, so that it can stop in the middle of a round.
- The layout tests of this story once ran over every full trick and every call, and all 20 passed; that took 5 minutes. They now keep the largest trick and no trick, and the longest call and no call.
- Rendered images of the new states at 800 x 360 (en) and 568 x 320 (de) were looked at by the implementer. The look of the main session, and of Q, is still to come.

**Checks on 2026-12-24**

- `packages/tichu_table`: `dart analyze --fatal-infos` no issues, 404 tests pass.
- Simulation: 200 matches with 3 joiners, and 100 with 3 joiners and `--drops 20`: `failed 0` in both.
- `app`: `flutter analyze` no issues, 803 tests pass in 5 minutes.
- `dart format` leaves every touched file as it is.
- Open: the rows "device" of the story, OKR-5 and OKR-6, which need 4 phones.

**Checks after the review patches, 2026-12-24** (main session)

- `packages/tichu_table`: `dart analyze --fatal-infos` no issues, 405 tests pass.
- Simulation: 200 matches with 3 joiners, and 100 with 3 joiners and `--drops 20`: `failed 0` in both.
- `app`: `flutter analyze` no issues, 823 tests pass in 6 minutes.
- `dart format` leaves every touched file as it is. `tickets.py trace epic-bluetooth-table` is clean.
- The images of the match result and of the sheet "Which seat for {name}?" in `/mnt/project-files/tichu/e03/story-5/` are from before the review: the text of the time and the cross of the sheet have changed since.
- Open as before: the rows "device" of the story, OKR-5 and OKR-6, which need 4 phones.

## Plan Change Log

## Review Triage Log

Before the review the main session looked at 26 rendered images and found one fault itself: on a round result with both lines of the table (a seat waits, a player waits for a seat) the row "Total" had no room at 568 x 320. The lines and their 2 buttons now share one row.

Review pass 1, 2026-12-24, lens `quick`, 2 reviewers with no context: A (table package, controller, record) and B (screens, texts, tests). 19 findings, 2 of them the same as another one, so 17: medium 4, low 11, false 2. Routes: patch 11, reject 5, defer 1. No finding touches the frozen intent or needs another plan, so no loop back.

| # | Finding | Verdict | Route | Evidence and action |
|---|---------|---------|-------|---------------------|
| A1 | The search joins the first table that fits the record, so "the Bluetooth id wins over the name" holds only when both tables are in the list at the same moment. | low | patch | Confirmed by reading `_onTables`. The code stays: waiting for a better match would slow down every rejoin. The Implementation Notes and the deferred entry now say what the code does. |
| A2 | A refusal or a closed table at another table with the same name deleted the record. | low | patch | Confirmed: `_forgetJoined` compared by `isTable`, which takes the name too. It now deletes for the table the phone looked for, or for the Bluetooth id of the record. Test with a refusing host of the same name, red first. |
| A3, B11 | A table with no name that the player tapped during a search got the name of the record, and the link never got the name of the record, so it could not find a host with a new address. | low | patch | Confirmed. The name of the record is used only for the table the phone looked for, and `link.connect` gets it. 2 tests, both red first (the second one with the line of the link taken out again). |
| A4 | A player that comes on a new link while the host still holds the old one counted as a rejoin with no drop, so the counts could not say whether a drop stayed open. The comment of `drops` claimed the number of log lines. | medium | patch | Confirmed in `_onHello`. That case counts a drop and a rejoin; the comment says so and claims no log lines. Package test, red first ((0, 1) against (1, 1)). |
| A5 | On a phone with no stored name the OKR-6 time starts after the name sheet, not at the tap. | low | patch | Confirmed (`_create` asks for the name first). No code: the notes, the deferred entry and `docs/link-test.md` say it, and the test steps ask for a name before the first table. |
| A6 | "Back to the table" does not use up the record, so the offer can come again for a table that is gone. | false | reject | Meant: the matrix row "the table is gone" keeps the search and the record, and "No" deletes it. |
| A7, B10 | No widget test on the fake radio shows the host flow or a count that is not 0 with the real controller. | low | patch | Half false: `tables_screen_test.dart` has the host flow (drop, level, "Bot for Berta", rejoin). That test now also reads the counts through the `MatchTable` of the match screen: (1, 0) after the drop, (1, 1) after the rejoin. The text of counts above 0 stays covered with the fake table. |
| A8 | The test "a stand-in that comes too late" said that a joiner calls for a seat that waits; no seat waited there. | low | patch | Confirmed. The joiner case is its own test now, with 2 joiners and a seat that waits. It passed at once: the guard was right, the test was wrong. |
| B1 | The 2-line name of the partner was scaled below 14 at its turn on a 320-high phone. | medium | patch | Confirmed by the layout test with the turn at seat 2: 11.88. The frame of the turn takes no height from a 2-line name now. Red first. |
| B2 | The line of the table had 14 points at 640 x 360; the rule allows 14 only on 320-high phones. | medium | patch | Confirmed: the size followed the width. It follows the height now, and the layout tests of this story also run at 640 x 360. Red first. The 2-line name of the partner keeps 14 there: its row is 28 high. |
| B3 | Texts of a seat go down to 14 at 800 x 360 with long names. | low | reject | The acceptance criterion "Layout" of this plan allows 14 for a text of a seat, and the seats of E05 scale the same way. |
| B4 | A waiting seat whose player has finished the round shows its place, not "waits". | low | reject | The choice of the Design Notes: the place wins. The line of the table names the player as soon as the seat has to act. Listed for the phone test. |
| B5 | The Dragon question loses its text line while a line of the table shows. | low | reject | Only on a joiner with no link, who cannot answer then. Listed for the phone test. |
| B6 | The sheet "Which seat for {name}?" had a cross, against the house rule for a sheet that asks. | low | patch | Confirmed against `open_table_view.dart`. No cross; a tap beside the sheet closes it. The test asks for no close icon, red first. |
| B7 | The buttons of a round result move down when the row of the table appears. | low | defer | True. A row that is always kept free costs the smallest phone a line of the score for good, and no tap there can do harm that a question does not catch. Deferred to the phone test. |
| B8 | The line "Looking for {name}'s table" has 15 points. | false | reject | The same E05 text style (`strongText`) as the problem line beside it. Nothing of this story sets that size. |
| B9 | On the match result of the host the 2 lines of the table pressed "Bot report" and "Home" below 44 in German at a large text size. | medium | patch | Confirmed with a bot report in the layout test: 40.98 high. The text is shorter ("Table full after {seconds} s"). The first version of the test passed wrongly, because `getSize` does not see a scale; it reads the rectangle on the screen now. Red first. |

## Design Notes

- `MatchTable` is an interface although one class implements it: the folder `match/` knows no Bluetooth (AD-6), and the tests of the match screen pass a fake of 20 lines in place of 2 controllers on a fake radio. It has no member that a holder of the view already tells.
- The notice of a seat uses what `SeatPlate` has: the word "waits" stands where the state of the seat stands ("passed", the finish place). The finish place wins over "waits", "waits" wins over "passed". The name plate of a stand-in bot reads "Bot for {name}" and may be cut with "…"; the sheet has the whole name.
- The seat sheet stays the one sheet of a seat (`showSeatInformation`): it gets the text of a waiting seat and, on the host, one outlined button per level. No sheet opens by itself.
- The record: `{"schema": 1, "deviceId": "...", "name": "..."}` under the key `table_rejoin`. The controller listens to the session of a joiner and deletes the record when the phase is `matchEnd` or the failure is a `TableClosed`.
- The search of a rejoin is the normal search of the list with a target: each change of the found tables looks for the target and calls `join`. `createTable`, `join` and the end of the visit drop the target.
- The home screen asks one time, when it is first built. A return to the home screen after a leave opens no sheet: the player has just left, and the table is on the list.
- New widgets and sheets go to `table_notices.dart`; `match_screen.dart` and `result_view.dart` get calls only. The split of `match_screen.dart` that the retrospective of E05 asks for is not part of this story.
- Texts (German to check for Swiss spelling): "waits" / "wartet"; "Bot for {name}" / "Bot für {name}"; "The table waits for {name}." / "Der Tisch wartet auf {name}."; "Tap the name to seat a bot." / "Tippe auf den Namen, um einen Bot zu setzen."; "{name} waits for a seat." / "{name} wartet auf einen Platz."; "Give a seat" / "Platz geben"; "End the table for all players?" / "Den Tisch für alle beenden?"; "End the table" / "Tisch beenden"; "Stay" / "Bleiben"; "Back to the table" / "Zurück zum Tisch".

## Verification

**Commands:**
- `cd packages/tichu_table && dart analyze --fatal-infos && dart test` -- expected: no issues, all pass
- `dart run tichu_table:simulate --matches 200 --seed 1 --joiners 3` and `dart run tichu_table:simulate --matches 100 --seed 1 --joiners 3 --drops 20` (repo root) -- expected: `failed 0`
- `cd app && flutter gen-l10n && flutter analyze && flutter test` -- expected: no issues, all pass
- `dart format --output=none --set-exit-if-changed <touched files>` -- expected: exit 0

**Environment:**
- Flutter is at `/opt/flutter-sdk/flutter`: start every shell command with `export PATH=/opt/flutter-sdk/flutter/bin:$PATH`. `flutter pub get` runs at the repo root (a plain `dart pub get` fails). The machine has 4 cores and no Android SDK or Xcode: no device build.
- Import `package:material_ui/material_ui.dart`, as the other screens do. The generated l10n files are git-ignored: run `flutter gen-l10n` in `app` after each change of an arb file.
- A widget test never awaits a future of a controller: use `settle` of `app/test/table/table_support.dart`. Layout tests load the fonts with `loadPhoneFont`.
- Format only the files you touched; never `dart format .` at the repo root.
- One test at a time: write it, see it fail for the right reason, make it pass. Never skip or weaken a test. Do not commit, do not push, do not run `git add`.
- Append to `## Implementation Notes` of this plan: decisions, files touched, surprises, and each test you did not see fail first.

**Manual checks (if no CLI):**
- Rendered images of each new state at 800 x 360 (en) and 568 x 320 (de), looked at by the main session.
- On phones, by Q at the end: the rows "device" of the story.

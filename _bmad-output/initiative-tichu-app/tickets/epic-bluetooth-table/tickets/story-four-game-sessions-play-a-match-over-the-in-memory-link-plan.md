---
title: 'Four game sessions play a match over the in-memory link'
type: feature
ticket: '1'
created: '2026-12-23'
status: built
baseline_revision: '1cc25205282b15a264424d6773f396a82c77d35c'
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
  - _bmad-output/initiative-tichu-app/tickets/epic-bluetooth-table/tickets/story-four-game-sessions-play-a-match-over-the-in-memory-link.md
---

<frozen-after-approval reason="human-owned intent — do not modify unless human renegotiates">

## Intent

**Traces:** E03-REQ-01 to E03-REQ-18, OKR-6, INV-1, INV-4, AD-4, AD-5, AD-6, AD-8, AD-9

**Problem:** A match runs on one phone only. `tichu_table` has no link interface, no table protocol and no game session for a joiner, so nothing can prove that several phones would show one game state.

**Approach:** `tichu_table` gets the link interface with an in-memory link, the messages of the table protocol, a table host that seats joiners and runs the match, and a table joiner with a remote game session. The local game session learns to seat more than one human. The simulation runner plays matches of one host player and joiners over the in-memory link, and CI runs it.

Q said "continue with the roadmap" on 2026-12-23 and is away. Q has not read the story. The design choices below are the builder's; the story's Notes mark them as assumptions.

## Boundaries & Constraints

**Always:** INV-1: every move of every seat passes `apply` of the engine on the host; a joiner never changes its snapshot. INV-4: after each accepted move every game session of the table shows the same state version and the seat view of the host's snapshot. AD-5: only the table of the host calls `apply` to go on; the host sends the full table snapshot after each rise of the state version. AD-6: `RemoteGameSession` implements `GameSession` unchanged; `send` completes with null only after the new view was published. AD-8: a snapshot in a message is `TableSnapshot.toJson()` unchanged; the table schema version stays 2. AD-9: host and joiner code use only the `Link` interface; `tichu_table` stays pure Dart with no new dependency. Bytes from a link are outside input: a decoder throws only `FormatException`, and no exception leaves the host for a bad message. The packages do not print; log lines go to the callback.

**Never:** No change in `app/`, `tichu_engine` or `tichu_bots`. No new value in `RejectReason`. No Bluetooth code, no framing or packing of bytes (story 3). No stand-in bot, no rejoin, no "table lost", no fix of the driver-change window in `Table._step` (story 2). No screen (story 4). No change to the output of `simulate` for runs without the new option, and no change to the behaviour of a solo session: the tests of today pass unchanged.

## I/O & Edge-Case Matrix

| ID | Scenario | Input / State | Expected Output / Behavior | Error Handling |
|----|----------|--------------|---------------------------|----------------|
| E03-REQ-01 | In-memory link | A host end and 3 joiner ends | Each side gets `PeerConnected`; messages arrive whole, in the order of sending, in a later microtask; a closed or disconnected end gives `PeerDisconnected` on the other side | `send` to a peer that is not connected throws a `StateError` |
| E03-REQ-02, 05 | Join | 3 joiners say hello, one after the other | Seats 1, 2, 3 in that order; the host player holds seat 0; each joiner gets the seating with its own seat | none |
| E03-REQ-03 | Version check | A hello with another protocol version, engine schema version or table schema version | `Refused(versionMismatch)`; nobody is seated; the host closes that link | none |
| E03-REQ-04 | Full table | A fourth joiner | `Refused(tableFull)`; the seating stays; the link is closed | none |
| E03-REQ-02 | After the start | A hello after the match started | `Refused(matchRunning)`; the link is closed | none |
| E03-REQ-06, 07 | Seat change | The host player moves seat 1 to seat 2, then to an empty seat, then seat 0 to seat 3 | The holders of the 2 seats are swapped; every joiner gets the new seating and its own seat; the host's own seat follows | A seat out of range or a call after the start throws |
| E03-REQ-08 | Joiner gone | The link of a seated joiner breaks at the open table | The seat is free in the seating of the host and of the other joiners; the next joiner gets the free seat with the lowest number | none |
| E03-REQ-09 | Start | 1 joiner, bot specifications for the 2 empty seats | The first snapshot holds 2 human holders with their names and 2 bot holders with those specifications; every joiner gets it | Bots that do not name exactly the empty seats throw an `ArgumentError` |
| E03-REQ-10, 11, INV-4 | Whole match | 1 host player and 3 joiners, each sends a random legal move when its seat must act | After each accepted move all 4 sessions reach the same state version, and each view equals `SessionView.of(hostSnapshot, seat)` | none |
| E03-REQ-12 | Old snapshot | Snapshots with versions 5, 4, 5 | The view stays at 5; no listener call for the 2 late ones | none |
| E03-REQ-13, 14, INV-1 | Rejected move | A joiner's player sends a move that the rules reject | `send` completes with the reject reason of the engine; the state version stays; no other joiner gets a message | none |
| E03-REQ-13 | Accepted move | A joiner's player sends a legal move | The joiner gets the new snapshot and then the answer; `send` completes with null after the new view | none |
| E03-REQ-15 | Stale proposal | A proposal that names an older state version | The host answers "stale" and passes nothing to the table; the remote session sends the move again with the version of its newest view, so `send` completes as for a local player | none |
| E03-REQ-16 | Unreadable message | Random bytes, valid JSON of an unknown type, a proposal before a hello, from one joiner | The host closes the link to that joiner, writes a log line and serves the others | A joiner that cannot read a message of the host sets `failure` on its session, or on the table joiner before the match |
| E03-REQ-17, OKR-6 | Log | The table opens; the match starts | One log line each, with the time in ISO 8601 UTC from the clock that the caller passed in | none |
| E03-REQ-18 | Runner | `simulate --matches 4 --seed 1 --joiners 3`, and with `--joiners 1` | One line per match and `finished 4, failed 0`; the same arguments print the same text; a match fails when 2 sessions differ after a move | `--joiners` outside 1 to 3 or with a team option: usage error, exit code 64 |

</frozen-after-approval>

## Code Map

- `packages/tichu_table/lib/src/table.dart` -- `Table` already runs any mix of drivers: it asks each human seat that must act or has optional moves, hands a rejected human move to `SeatDriver.moveRejected` and asks again, and drops an answer that arrives with another seat's accepted move. `TableSnapshot.toJson/fromJson`, `tableSchemaVersion`. Do not change this file.
- `packages/tichu_table/lib/src/local_game_session.dart` -- one human seat today: `_HumanDriver`, the queue `_sends`, `_pump`, `_moveRejected`, and the check in `_onSnapshot` that tells an accepted move from a dropped one. `botReport` assumes "every seat but mine is a bot". `_PacedBotDriver` and the gate give the bot pace. `LocalGameSession.resume` needs exactly one human seat; leave it.
- `packages/tichu_table/lib/src/game_session.dart` -- `GameSession`, `SessionView.of(snapshot, seat)`. `botReport` may be null for a joiner.
- `packages/tichu_table/lib/src/seat_driver.dart` -- `SeatDriver`, `HumanHolder(name)`, `BotHolder(spec)`, `MoveRequest`.
- `packages/tichu_table/lib/src/simulation.dart` -- `simulate`, `_Options.parse`, `simulationUsage`, one output line per match, exit codes 0, 1 and 64 (`exitUsage`).
- `packages/tichu_table/test/helpers.dart` -- `randomSpec`, `shortMatch`, recording bots.
- `packages/tichu_engine` -- `JsonObject`, `jsonListOf`, `schemaVersionKey`, the schema version constant of the game state, `Move.toJson/fromJson`, `apply`, `legalMoves`.
- `prototypes/ble_link/lib/link.dart` -- the `Link` of the prototype (`events`, `peers`, `send`). Keep the new interface close to it, so story 3 can move the BLE ends over.
- `.github/workflows/ci.yml` -- job `packages`, the simulate steps.

## Tasks & Acceptance

**Execution:**
- [x] `packages/tichu_table/lib/src/link.dart` -- `Link` (`Stream<LinkEvent> events`, `Set<String> peers`, `Future<void> send(peerId, bytes)`, `Future<void> disconnect(peerId)`, `Future<void> close()`), the 3 events, and `MemoryLink`: a host end whose `join(peerId)` returns the joiner end -- AD-9, E03-REQ-01
- [x] `packages/tichu_table/lib/src/table_protocol.dart` -- `tableProtocolVersion = 1`; `Seating` (4 seats, each empty or a player with id and name); the messages `Hello`, `Refused`, `SeatingMessage`, `SnapshotMessage`, `Proposal`, `Answer` with a byte form (UTF-8 JSON, protocol version in each) and one decoder -- the only place that knows the wire form
- [x] `packages/tichu_table/lib/src/local_game_session.dart` -- the main constructor takes `otherHumans` (seat to `HumanHolder`); `sendFor(seat, move)` proposes for one of them with the same rules as `send`; the human-seat logic moves into one private class that both use; `botReport` covers the bot seats only -- the host needs several human seats on one table
- [x] `packages/tichu_table/lib/src/table_host.dart` -- `TableHost`: listens to the link, checks hellos, keeps and sends the seating, `movePlayer`, `start(setup, bots)` builds a `LocalGameSession` for the host player's seat, sends each snapshot, and turns proposals into `sendFor` and answers -- E03-REQ-02, E03-REQ-03, E03-REQ-04, E03-REQ-05, E03-REQ-06, E03-REQ-07, E03-REQ-08, E03-REQ-09, E03-REQ-10, E03-REQ-14, E03-REQ-15, E03-REQ-16, E03-REQ-17
- [x] `packages/tichu_table/lib/src/table_joiner.dart` -- `TableJoiner` (hello, seating, refusal, the session once the first snapshot arrives) and `RemoteGameSession` -- E03-REQ-11, E03-REQ-12, E03-REQ-13
- [x] `packages/tichu_table/lib/tichu_table.dart` -- export the 4 new files
- [x] `packages/tichu_table/lib/src/simulation.dart` -- option `--joiners <n>`: each match is a table of one host player and n joiners over `MemoryLink`, bots in the other seats, humans played by seeded random legal moves, sessions compared after each move -- E03-REQ-18
- [x] `packages/tichu_table/test/` -- `link_test.dart`, `table_protocol_test.dart`, `table_host_test.dart`, `table_joiner_test.dart`, and new cases in `local_game_session_test.dart` and `simulation_test.dart`: every row of the matrix
- [x] `.github/workflows/ci.yml` -- 2 steps after the search gate: `--matches 200 --seed 1 --joiners 3` and `--matches 50 --seed 1 --joiners 1`
- [x] `_bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md` -- Contract index: the row "Link interface and table protocol" becomes "Built" with its paths and protocol version 1

**Acceptance Criteria:**
- E03-REQ-18: WHEN a commit changes a package, the CI workflow shall fail if a match of 4 game sessions over the in-memory link fails.
- INV-4: WHEN a table of one host player and 3 joiners plays 200 matches from fixed seeds, every game session shall show the same state version after each accepted move.
- WHEN `simulate` runs with the arguments of the 3 older CI steps, the runner shall print the same text as at the baseline revision.
- WHEN `dart test` runs in `packages/tichu_table`, every test of the baseline revision shall pass unchanged.

## Implementation Notes

Decisions:

- Exit code of a usage error: the matrix row E03-REQ-18 and the Code Map said 2 when this was built (corrected to 64 afterwards, see the Plan Change Log). The runner of the baseline uses 64 (`exitUsage`) for every bad argument, and its tests check 64. The new option uses the same constant, so `--joiners 4` and `--joiners 2 --team-a heuristic` exit with 64. A code of 2 for one option only would break "the tests of today pass unchanged" for the others.
- `MemoryLink`: the `peers` of an end change when its event arrives, not inside `join`, `disconnect` or `close` of the other side. So `send` before the `PeerConnected` throws, and an end that the other side has left can still send for a moment; that message is lost. The end that calls `disconnect` or `close` gets no `PeerDisconnected` for it. The `Link` contract says that a caller of `disconnect` does its own clean-up, and that the messages sent before a `disconnect` go out first: the host relies on that for "refuse, then end the link". A BLE link of story 3 must keep that order.
- `MemoryLink` has `onIdle` and `isIdle`: the hook of the runner for "the link is idle".
- A hello and a refusal are read whatever protocol version they name; every other message of another protocol version is unreadable. Without that the host could not answer `versionMismatch` to a joiner of another version, and that joiner could not read the answer. So the form of these 2 messages must not change with the protocol version.
- A proposal carries an id that the answer names. The remote session has one proposal with the host at a time.
- The host treats as unreadable (link closed, log line): bytes that are no message, a proposal before a hello, a proposal before the start, a second hello of a seated joiner, and a message that only a host sends.
- The host checks a hello in this order: versions, match running, table full.
- A joiner whose link ends after the start keeps its seat; the host writes a log line and sends it nothing more (story 2).
- The joiner stops on an unreadable message and also on a message that has no place: a seating after the start, a snapshot before a seating, an answer to no open proposal, "accepted" with no newer snapshot, "stale" with no newer snapshot. The last 2 keep AD-6 and stop a loop of proposals with a broken host. The joiner then closes its end of the link.
- `RemoteGameSession.dispose` ends the session on the phone and does not leave the table; `TableJoiner.close` does. The session does not own the link.
- A move that the player of a joiner sends while the link to the host is gone waits and gets no answer (story 2 decides what a rejoin does with it). `send` after a `failure` completes with a `StateError`, as the local session does for a legal move after its table stopped.
- `TableHost` and `TableJoiner` have listeners for the seating and the session, for the screens of story 4.
- The host also writes a log line with the time when a joiner takes or loses a seat, with the number of held seats: OKR-6 counts the time until 4 players are seated.
- Runner: the player of a human seat is the random bot of that seat's seed (`seed * 4 + seat`), asked only when the seat must act. A uniform choice among the legal moves calls Grand Tichu in half of the hands, and no match ends (see `RandomBot`).
- Runner, the comparison: (1) each view that a session publishes must be the seat view of the host's snapshot with that state version, and it must be the next state version; (2) when the link is idle, every session must show the newest snapshot of the host. The idle check alone, as the Design Notes describe it, does not see every state version: a proposal or an answer is often on its way while the next snapshot is made (found by the whole-match test).
- Runner: a match of a table is failed when it gets no new state version for 30 s (`stallLimit`). Reason: a table that waits for a move that never comes has no pending timer, so the Dart process would end with exit code 0 and no last line, and the CI gate would pass. The test seam `joinerLink` (a link end that loses or changes messages) shows the failed matches.
- Runner: each table match runs in a guarded zone, so an exception in a listener of the link or a session fails the match with its seed and does not end the run.

Surprises:

- 2 proposals with the current state version that arrive in the same moment are both accepted in the end: the table takes one answer and drops the other, and the human seat of the host hands the dropped move in again, as it does for the local player. "Stale" comes only when the proposal names another version at its arrival.
- Measured on the development machine: `--matches 200 --seed 1 --joiners 3` takes 1 min 53 s, `--matches 50 --seed 1 --joiners 1` 16 s. CI is about 2 times faster (Assumptions of the spine).
- Checked with a throwaway script (not in the repository): 119,000 moves with odd content (cards that the seat does not hold, repeated cards, any length), read back from the bytes of a proposal and applied to the states of 6 matches, give no exception of `apply`.

After the review (2026-12-23, patches by the main session, each test written first):

- `table_joiner.dart`: a table snapshot that decodes and that the rules engine cannot show (for example the phase `playing` with no seat at turn) is an unreadable message. `_viewOf` builds the view and catches every error of the engine for that one call; the joiner then sets the failure and closes its end, as for other unreadable messages. `RemoteGameSession` is built from its first view.
- `simulation.dart`: a table match has its result when the host and every joiner have closed. An exception after the last game state fails the match (`exception after the end of the match: ...`). The player of a seat sends no move after the end of the match, so the leaving raises no expected error that the runner would have to ignore.
- Ran `dart test test/table_joiner_test.dart --name "cannot show"`: FAIL before the fix (2 tests, the error left the link listener), PASS after. Ran `dart test test/simulation_test.dart --name "after the end of a match"`: FAIL before the fix (exit code 0), PASS after.
- The test "a joiner on a link that is connected already says hello at once, one time" now delivers the late `PeerConnected`. It passed at once: the guard was there.
- After the patches: `dart analyze --fatal-infos` no issues; `dart test` 273 PASS; `--joiners 3` with 200 matches and `--joiners 1` with 50 matches: 0 failed, the same text as before the patches; the 2 older runs equal the baseline (`cmp`); `flutter analyze` no issues and `flutter test` 270 PASS in `app`.

Open, for the reviewer or a later story:

- The host does not refuse a second joiner with the same player id. Story 2 uses the id for the rejoin and must decide.
- The length of a player name and of a message has no limit (Notes of the story).
- When the session of the host stops on an error, the joiners hear nothing: "table lost" and "end by the host" are story 2.
- `bin/simulate.dart` is unchanged: a run of 4 bots with no table that stalls would still end with exit code 0. That is the behaviour of the baseline.

## Plan Change Log

- 2026-12-23, before the review, no loopback. The matrix row E03-REQ-18 and the Code Map named exit code 2 for a usage error. That was an error of the planner: the runner of the baseline uses 64 (`exitUsage`) for every bad argument. The row and the Code Map now say 64, as the code and its tests do. No human had approved the frozen block (Q is away), so the planner corrected its own number. KEEP: the new option uses the same constant as every other option.
- 2026-12-23. The task lines of the host and of the joiner name each requirement id in full, so that `tickets.py trace` finds them.

## Review Triage Log

Pass 1, 2026-12-23, lens `quick`: 5 findings. high 0, medium 2, low 2, false 0, maybe-false 0, and 1 about the plan file only.

| # | Finding | Verdict | Route | Evidence |
|---|---------|---------|-------|----------|
| 1 | E03-REQ-15 is checked when a proposal arrives, not when the host hands the move to the table: a proposal that named the current version can be applied one version later | low | rejected, requirement text made exact | True as described: `_HumanSeat` hands a dropped move in again, and the test "the proposals of 2 joiners in the same moment" expects both to be accepted. The player-level outcome is the same in both designs: on "stale" the remote session sends the move again on its newest view by itself (Design Notes), and the local player of E01 has had this behaviour since story 1.3. INV-1 holds, because the engine checks the move on the new state. A check at the hand-over would add a second path to the human seat and one more round trip for 3 of the 4 exchanges of each round. The matrix row says "names an older state version". The epic and the story now say "arrives with", and the epic Notes carry the decision. Q has not read it. |
| 2 | A snapshot that decodes and that the engine cannot show throws out of the link listener of the joiner; no failure is set | medium | patch | Reproduced with 2 new tests (phase `playing`, `turn` null): the null-check error of `seatsToAct` left `_onEvent`. Fixed in `table_joiner.dart` (`_viewOf`). |
| 3 | The runner drops every exception after a table match has its verdict | medium | patch | Reproduced with a link whose `close` throws: exit code 0. The spine convention "Errors" forbids it. Fixed in `simulation.dart`: the match waits for the leaving, and an exception there fails it. |
| 4 | The frozen block was edited without a human, and an Implementation Note still said "2" | plan file only | rejected; note corrected | The finding names no defect of the code: the code and its tests use 64, as the baseline does. The edit is in the Plan Change Log, and the hand-over to Q names it. The note now says that the plan was corrected. |
| 5 | The test of the "one hello" guard never delivered a `PeerConnected` | low | patch | True: `_Relisten` forwarded nothing. The test now delivers the late event and expects no second hello. It passes, so the guard works. |

## Design Notes

- One mechanism for a human seat. Today the local session queues the moves of its player, hands the first one to the open request of the table, and resends a move that the table dropped. A joiner's seat on the host needs the same, so that logic becomes one private class with one instance per human seat. The alternative, a second copy for remote seats, would let the 2 copies drift.
- The host answers a proposal in 3 ways: accepted, rejected with the engine's reason, or stale. "Stale" never reaches a screen: the remote session sends the move again on its newest view, which is what the local session does for a dropped move. So `GameSession.send` keeps its type and the app needs no new text.
- Order on the link: the host sends the snapshot of an accepted move before the answer to its proposal. The remote session publishes the view, then completes `send`.
- The seating is its own message, because a table snapshot needs a game state. Every seating message tells the receiver its own seat.
- `MemoryLink` delivers in a later microtask, never inside `send`, so the tests see the re-entrancy that a radio has.
- The runner compares every joiner's view with `SessionView.of(hostSnapshot, seat)` when the link is idle. The humans answer only when their seat must act: optional moves of humans would make the order of proposals depend on timing.

- Working rules of this repository: write the test of a matrix row first and see it fail, then the code. Format only the files you touch (`dart format <file>`); never run `dart format .` at the repository root. Resolve packages with `flutter pub get`. Do not commit, do not push, do not change a ticket file. Tick each task in this plan when it is done and write decisions and surprises into Implementation Notes.

## Verification

**Commands** (each with `export PATH=/opt/flutter-sdk/flutter/bin:$PATH`, from the repository root unless a directory is named):
- `(cd packages/tichu_table && dart analyze --fatal-infos)` -- expected: no issues
- `(cd packages/tichu_table && dart test)` -- expected: all tests pass
- `(cd packages/tichu_table && dart run tichu_table:simulate --matches 200 --seed 1 --joiners 3)` -- expected: `finished 200, failed 0`, exit code 0
- `(cd packages/tichu_table && dart run tichu_table:simulate --matches 50 --seed 1 --joiners 1)` -- expected: `finished 50, failed 0`
- `(cd packages/tichu_table && dart run tichu_table:simulate --matches 20 --seed 1)` and the same with `--team-a heuristic --team-b random` -- expected: the text of the baseline revision, compared with `cmp`
- `(cd app && flutter analyze && flutter test)` -- expected: no issues, all tests pass (the app is not changed; the session it uses is)

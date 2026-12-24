---
title: 'A bot holds the seat of a dropped player until the player rejoins'
type: feature
ticket: '2'
created: '2026-12-23'
status: built
baseline_revision: 'a6bee30f36971bb5c029228c682fe67d936b2728'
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
  - _bmad-output/initiative-tichu-app/tickets/epic-bluetooth-table/tickets/story-a-bot-holds-the-seat-of-a-dropped-player-until-the-player-rejoins.md
  - _bmad-output/initiative-tichu-app/deferred-work.md
---

<frozen-after-approval reason="human-owned intent — do not modify unless human renegotiates">

## Intent

**Traces:** E03-REQ-19, E03-REQ-20, E03-REQ-21, E03-REQ-22, E03-REQ-23, E03-REQ-24, E03-REQ-25, E03-REQ-26, E03-REQ-27, E03-REQ-28, E03-REQ-29, E03-REQ-30, E03-REQ-55, OKR-5, INV-1, INV-4, INV-6, AD-4, AD-5, AD-7, AD-8

**Problem:** At the table of story 1 a broken link is the end for that player: the host only writes a log line, the seat waits for ever, a hello after the start is refused, and a joiner never learns that the host is gone. `Table._step` can still apply a move of a driver one microtask after the driver was replaced.

**Approach:** A seat holder says more: a human holder can wait for its player, and a bot holder can stand in for a named player. The host changes the holder of a seat through the table (`replaceDriver`), so every phone learns it from the next table snapshot. The host marks a seat as waiting when its link breaks, seats a stand-in bot when the host player asks, gives the seat back to the player at a hello with the known player id, keeps unknown players waiting and seats one at a bot seat when the round result shows. A joiner reports the table as lost after 60 s without the host and as ended when the host says so. The simulation runner plays table matches with random drops, and CI runs it.

Q's decisions of 2026-12-23 ("1c, 2b, 3b") are in the epic Notes. Q has not read the story. The other design choices are the builder's; the story's Notes mark them as assumptions.

## Boundaries & Constraints

**Always:** INV-1 and AD-5: only the table of the host calls `apply`; every move of every seat passes it. INV-4: after each accepted move and each change of a holder every connected game session shows the state version and the seat view of the host's snapshot. INV-6 and AD-7: a stand-in bot is asked like every bot of the table, with the seat view, the time budget and the time limit. AD-4: one table loop; a change of who plays a seat is `Table.replaceDriver`. E03-REQ-28: after `replaceDriver` or `stop` the table applies no move that the old driver gave. The host starts no stand-in bot by itself and runs no time limit for a waiting seat (Q, 1c).

**Never:** No change in `app/`, `tichu_engine` or `tichu_bots`. No new value in `RejectReason`. No Bluetooth code, no screen. No rise of the table schema version (2) or of the protocol version (1). No change to the output of `simulate` for runs without the new option. No change to a solo session: its tests pass unchanged. No test of the baseline is weakened; the tests of story 1 that change are the ones named in Design Notes, each because this story changes the behaviour that it pinned.

## I/O & Edge-Case Matrix

| ID | Scenario | Input / State | Expected Output / Behavior | Error Handling |
|----|----------|--------------|---------------------------|----------------|
| AD-8 | Holder forms | `HumanHolder('Anna', waiting: true)`, `BotHolder(spec, standInFor: 'Anna')`, and both without the new field | The JSON form has `waiting: true` or `standInFor: 'Anna'` only when set; a form without them reads as today; equality, hash and text include the fields; `tableSchemaVersion` is 2 | A `waiting` that is no boolean or a `standInFor` that is no text: `FormatException` |
| E03-REQ-28, INV-1 | Driver change window | A table where a driver answers a request; `replaceDriver` for that seat runs k microtasks after the answer, for k from 0 to 8; the same with `stop` | No snapshot after the snapshot of the replacement holds a move of the old driver; after `stop` no further snapshot comes | none |
| E03-REQ-28 | Late stand-in | A stand-in bot answers after the player took the seat back | The table does not apply the answer | none |
| Link | Break and restore | `MemoryLink.drop(peerId)`, then `reconnect(peerId)` | `drop`: both ends get `PeerDisconnected`, and the messages that wait on that connection are lost. `reconnect`: the same joiner end and the host get `PeerConnected` again; messages flow | `drop` of a peer that is not connected, `reconnect` of a peer that is connected, unknown or closed: `StateError` |
| Protocol | New forms | `SeatingMessage(seating, yourSeat: null)`, `TableEnded()` | Both pass the byte form and back; `RefuseReason` has no `matchRunning` | A form with another type of `yourSeat`: `FormatException` |
| Session | `replaceHolder` | `LocalGameSession.replaceHolder(seat, holder)` for a waiting human, a present human, a bot with `standInFor` | The next snapshot has that holder at the seat and a state version that is 1 higher; a human holder gives a seat that `sendFor` serves; a bot holder gives a bot that the session paces like its other bots; the moves of the old human driver that wait are dropped | The own seat of the session or a seat out of range: `ArgumentError`. A disposed or ended session: `StateError` |
| E03-REQ-19, 29 | Drop | The link to the joiner of seat 2 breaks during the match | The host calls `replaceHolder(2, HumanHolder(name, waiting: true))`; the other joiners and the host session get the snapshot; one log line `seat 2: the link to its player ended at <time>` | After the end of the match: only the log line |
| E03-REQ-19 | Waiting seat | The waiting seat must act | No move for the seat; no bot is asked for it; optional moves of other seats still go through | none |
| E03-REQ-20, 21, 29 | Stand-in | `TableHost.seatStandIn(2, spec)` at the waiting seat 2 | The next snapshot has `BotHolder(spec, standInFor: name)` at seat 2; the bot plays; one log line with seat, bot and time | Seat not waiting (a present player, a bot seat, a stand-in, the host's seat), match not started or over: `StateError`, nothing changes |
| INV-6 | Late stand-in bot | A stand-in bot that never answers | Fallback move after the time limit, one bot fault | none |
| E03-REQ-22, 23, 29 | Rejoin | A hello with the player id of seat 2, on a new connection, while seat 2 waits; the same while a stand-in holds it | The link holds seat 2; the next snapshot has `HumanHolder(name)` there; the phone gets `SeatingMessage` with `yourSeat: 2` and then the snapshot; one log line `seat 2: its player is back at <time>` | After the end of the match: seating and the last snapshot, no holder change |
| E03-REQ-22 | Takeover | A hello with the player id of seat 2 while the host still holds a link for seat 2; also at the open table before the start | The new link holds the seat; the host disconnects the old link; during a match the holder is replaced as at a rejoin, so waiting moves of the old link are dropped | none |
| E03-REQ-22, INV-4 | Play after a rejoin | The rejoined player sends a legal move | Accepted; all 4 sessions show the same state version | none |
| E03-REQ-23 | Move with no answer | A joiner sent a proposal; the link breaks before the answer; also `send` while the link is gone | The remote session does not send the move again. `send` completes with null when the session has taken the first snapshot after the reconnect. `TableJoiner.connected` is false in between | If the table is lost first, `send` does not complete, as for every failure |
| E03-REQ-24 | Leave | `TableJoiner.close()` during a match | The host handles the seat as in the row "Drop" | none |
| E03-REQ-25 | Unknown player | A hello with an unknown player id during a match that has a bot seat with no `standInFor` | The host keeps the link, adds the player to `waitingPlayers`, sends `SeatingMessage(seating, yourSeat: null)` and notifies its listeners; `TableJoiner.waiting` is true; no snapshot goes to that phone | No such bot seat, or the match is over: `Refused(tableFull)` and the link is closed. The link of a waiting player breaks: the player leaves `waitingPlayers` |
| E03-REQ-55 | Seat a waiting player | `TableHost.seatWaitingPlayer(playerId, 3)` while the phase is `roundEnd` and seat 3 has a bot with no `standInFor` | The seating has the player at seat 3; every seated and waiting phone gets the seating; the next snapshot has `HumanHolder(name)` at seat 3; the phone of the player has a game session at seat 3 | Another phase, a seat with a human or a stand-in, a player who does not wait: `StateError`, nothing changes |
| E03-REQ-26 | End by the host | `TableHost.close()` with joiners and a waiting player | Each of them gets `TableEnded` before the link closes; each joiner and its session report `TableClosed(endedByHost)` as their `failure` | none |
| E03-REQ-26 | Host error | The match of the host stops on an error | The host sends `TableEnded` to every phone and writes a log line | none |
| E03-REQ-27 | Table lost | A joiner with a session; `PeerDisconnected` of the host; the test timer of 60 s fires | The joiner and its session report `TableClosed(lost)`; the joiner closes its end; `send` fails as for every failure | A `Refused` after the joiner had a seating: `TableClosed(lost)` at once |
| E03-REQ-27 | Back in time | `PeerConnected` before the timer fires | The timer is cancelled; the joiner says hello again; no loss | none |
| E03-REQ-30, INV-4 | Runner | `simulate --matches 4 --seed 1 --joiners 3 --drops 30` | One line per match that ends with the counts `drops`, `stand-ins` and `rejoins`, and `finished 4, failed 0`; the counts are above 0 over the 4 matches; the same arguments print the same text; a match fails when a connected session differs from the host or the match does not reach its end | `--drops` without `--joiners`, or outside 1 to 1000: usage error, exit code 64 |

</frozen-after-approval>

## Code Map

- `packages/tichu_table/lib/src/seat_driver.dart` -- `SeatHolder` and its JSON; `BotDriver` builds its holder from the bot
- `packages/tichu_table/lib/src/table.dart` -- `Table.replaceDriver`, `stop`, `_step`, `_nextEvent`, `_interrupted`: the window of E03-REQ-28
- `packages/tichu_table/lib/src/local_game_session.dart` -- builds the drivers (`_HumanSeat`, `_PacedBotDriver`), owns the `Table`; `sendFor`; `done`
- `packages/tichu_table/lib/src/link.dart` -- `Link` contract and `MemoryLink` (`join`, `_Connection`, `_schedule`)
- `packages/tichu_table/lib/src/table_protocol.dart` -- messages, `Seating`, `RefuseReason`, the decoder
- `packages/tichu_table/lib/src/table_host.dart` -- `_onHello`, `_peerGone`, `_onProposal`, `close`, `_seatingChanged`
- `packages/tichu_table/lib/src/table_joiner.dart` -- `TableJoiner._onEvent`, `_onMessage`, `_fail`; `RemoteGameSession` (`send`, `_pump`, `_onSnapshot`, `_onAnswer`)
- `packages/tichu_table/lib/src/game_session.dart` -- the doc of `GameSession.send`
- `packages/tichu_table/lib/src/simulation.dart` -- `_TableMatch`, `_SeatPlayer`, `_onIdle`, the argument parser with `exitUsage`
- `.github/workflows/ci.yml` -- the 2 table steps of story 1
- `_bmad-output/initiative-tichu-app/deferred-work.md` -- the entry on `Table._step` and `_interrupted`

## Tasks & Acceptance

**Execution:**
- [x] `packages/tichu_table/lib/src/seat_driver.dart` -- `HumanHolder(name, {waiting = false})` and `BotHolder(spec, {standInFor})` with optional JSON fields, written only when set; `BotDriver(bot, {standInFor})` gives that holder -- AD-8, matrix row "Holder forms"
- [x] `packages/tichu_table/lib/src/table.dart` -- after each `await _nextEvent()` in `_step` the step ends with no move when `_interrupted` is set -- E03-REQ-28
- [x] `packages/tichu_table/lib/src/link.dart` -- the `Link` contract says that a peer can connect again after `PeerDisconnected` and that no message of the old connection comes after it; `MemoryLink.drop(peerId)` and `MemoryLink.reconnect(peerId)` -- matrix row "Break and restore"
- [x] `packages/tichu_table/lib/src/table_protocol.dart` -- `SeatingMessage.yourSeat` is `int?`; new message `TableEnded`; `RefuseReason.matchRunning` goes -- matrix row "New forms"
- [x] `packages/tichu_table/lib/src/local_game_session.dart` -- `replaceHolder(seat, holder)`; the session keeps its bot factory for it -- E03-REQ-28, matrix row "`replaceHolder`"
- [x] `packages/tichu_table/lib/src/table_host.dart` -- drop, `seatStandIn`, rejoin and takeover in `_onHello`, `waitingPlayers`, `seatWaitingPlayer`, `TableEnded` in `close` and when `done` fails, the log lines -- E03-REQ-19, E03-REQ-20, E03-REQ-21, E03-REQ-22, E03-REQ-23, E03-REQ-24, E03-REQ-25, E03-REQ-26, E03-REQ-29, E03-REQ-55
- [x] `packages/tichu_table/lib/src/table_joiner.dart` -- `TableClosed` and `TableClosedReason`; `lostAfter` and `createTimer`; hello again at each `PeerConnected`; `waiting`; a seating during the match; `TableEnded`; the remote session drops moves with no answer at a break and completes them at the rejoin -- E03-REQ-23, E03-REQ-26, E03-REQ-27
- [x] `packages/tichu_table/lib/src/game_session.dart` -- the doc of `send` names the remote case of E03-REQ-23
- [x] `packages/tichu_table/lib/src/simulation.dart` -- option `--drops <n>` -- E03-REQ-30
- [x] `packages/tichu_table/test/` -- every row of the matrix: `seat_driver` or `snapshot_test.dart`, `table_test.dart`, `link_test.dart`, `table_protocol_test.dart`, `local_game_session_test.dart`, `table_host_test.dart`, `table_joiner_test.dart`, `simulation_test.dart`
- [x] `.github/workflows/ci.yml` -- one step after the 2 table steps: `--matches 100 --seed 1 --joiners 3 --drops 20` -- E03-REQ-30
- [x] `_bmad-output/initiative-tichu-app/deferred-work.md` -- the entry on `Table._step` gets a `resolved:` line; `_bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md` -- the Contract index row "Link interface and table protocol" names the new parts if it lists parts

**Acceptance Criteria:**
- E03-REQ-30: WHEN a commit changes a package, the CI workflow shall fail if a match with random drops and rejoins over the in-memory link fails.
- E03-REQ-22: WHEN the phone of a dropped player connects again with its player id, the host shall give the seat back to the player.
- E03-REQ-28: WHEN the table replaces the driver of a seat, the table shall apply no later move of the old driver.
- WHEN `simulate` runs with the arguments of the 5 older CI steps, the runner shall print the same text as at the baseline revision.
- WHEN `dart test` runs in `packages/tichu_table`, every test of the baseline revision shall pass unchanged, except the tests that Design Notes name.

## Implementation Notes

Written by the implementer on 2026-12-23. Nothing is committed.

**Results of the Verification commands** (run on the finished tree):
- `dart analyze --fatal-infos` in `packages/tichu_table`: `No issues found!`, exit code 0.
- `dart test` in `packages/tichu_table`: `+368: All tests passed!`, exit code 0. The baseline had 273 tests.
- `simulate --matches 100 --seed 1 --joiners 3 --drops 20`: `finished 100, failed 0`, exit code 0; over the 100 matches 1010 drops, 654 stand-ins, 710 rejoins. Two runs print the same text. The run takes about 30 s.
- `simulate --matches 200 --seed 1 --joiners 3`, `--matches 50 --seed 1 --joiners 1`, `--matches 20 --seed 1` and `--matches 20 --seed 1 --team-a heuristic --team-b random`: each exit code 0, and `cmp` finds the standard output equal to the baseline text.
- `flutter analyze` in `app`: `No issues found!`, exit code 0. `flutter test` in `app`: `+270: All tests passed!`, exit code 0.

**Decisions beyond the task text.**
1. `Table.replaceDriver` cancels the open request of every seat (`_cancelAll`), not only the request of the changed seat. Reason: a real defect showed in a session test. After `replaceDriver` the requests of the other seats stayed open until the interrupted step ended. A move that a human seat sent in that window went to a request of a step that takes no answer, and the move was lost with no sign (the `send` never completed). Tests: `table_test.dart` "replaceDriver cancels the open request of every seat before it publishes the snapshot, and the table asks every seat again" and `local_game_session_test.dart` "a move of another seat in the moment of a holder change is not lost".
2. The host catches the `StateError` of `replaceHolder` in the paths that a link starts (a drop, a rejoin) and writes the log line `seat N: the session takes no holder (...)`. The session can be disposed in the same moment. `_onProposal` of story 1 does the same for `sendFor`.
3. When the match of the host stops on an error, the host sends `TableEnded` and also disconnects every link, as `close` does. The plan names the message and the log line only.
4. A `send` of the remote session between the reconnect of the link and the first snapshot after it is a dropped move too: it completes with null at that snapshot. The plan names "while the link is gone"; the time up to the rejoin snapshot has the same reason (the move was chosen for the old table).
5. A hello with a known player id at the open table (takeover before the start) moves the link only. The name of the player stays the name of the first hello.
6. A hello with the player id of the host player is handled as an unknown player id.
7. The timer of `lostAfter` starts at every `PeerDisconnected` of the host, as the design note says, also for a joiner with no session. So a joiner that the host refused before it had a seating keeps its `refusal`, and 60 s after the disconnect that follows it also reports `TableClosed(lost)` as its `failure` and closes its end, unless the transport connects again before. At the baseline such a joiner kept its open end for ever. No test pins this case.
8. Runner: the generator of the drops is `Rng(setup.seed)`, the seed of the match. A stand-in bot is a random bot with a seed from that generator. A drop picks one joiner that has its seat in the newest snapshot (a present human holder) and is not away. A plan waits 1 to 12 snapshots for its first step and 2 to 13 snapshots from the stand-in to the return. The runner does the steps in a microtask after the snapshot and at each idle link, never inside the snapshot callback (a nested `replaceDriver` would break the order of the versions that a listener sees).
9. Runner: "the table waits for a dropped seat" also holds in the exchange when bots still have to give cards, because the table asks the bots only when every human seat has given its cards (`holdBots`). The first version of the check missed this and a match stood still (seed 6, `--joiners 1 --drops 100`); the test "--joiners 1 --drops 100" pins it.

**Surprises.**
- E03-REQ-28: the window does not exist for a single answer. An `async` function that has suspended completes its future in the same microtask in which its awaiter runs on. The window exists when `_nextEvent` is called while an event is already in the queue: then it returns with no suspension, and the awaiter runs one microtask later. The tests of the group "E03-REQ-28, INV-1 driver change window" reach this in step (2) with a rejected proposal of another human seat in front of the answer of the old driver; at the baseline they fail for k = 2. For the first `await _nextEvent()` (step 1, the optional moves of the bots) I found no way to have an event in the queue at the call, so no test fails without the check there. The check is in the code because the task asks for it after each of the 2 awaits.
- `_humans.remove(seat)?.dropSends()` in `replaceHolder`: the call `dropSends()` has no effect that a test can see beyond the removal of the old seat (the old seat gets no request after `replaceDriver`). It stays, because the design note names it.
- Runner: a connected joiner that loses a snapshot is found by the idle check in nearly every case, because the in-memory link is idle after each snapshot. The check "a session may pass over state versions over a break only" is reached when the lost snapshot is the one before a change of a holder (the host publishes the next snapshot before the link is idle). The test "INV-4: a connected joiner that loses the snapshot before a change of a holder" pins that case.

**Test-first, where I did not hold it strictly.** The tests of the protocol forms (`TableEnded`, `yourSeat: null`) and of the new joiner API could only fail to compile before the code. The host tests for stand-in, rejoin, waiting player and end of the table were written right after the host code. For these I proved "fails without the code" by mutation: 18 changes of `table_host.dart`, 12 of `table_joiner.dart`, 8 of the drop code of `simulation.dart` and the removal of the `_interrupted` check each made at least one test fail. All sources were restored after each run (checked with `cmp`).

**Tests of the baseline that changed** (old expectation, new expectation):
1. `table_host_test.dart`, group "E03-REQ-02 after the start": "a hello after the match started is refused, and the link is closed". Old: the late phone gets `Refused(RefuseReason.matchRunning)`, its link is closed, the peers are `{'a'}`. New name: "a hello of a new player after the match started, at a table with a bot seat: the player waits for a seat, and the link stays". New: the late phone gets `SeatingMessage(seating, yourSeat: null)`, stays connected, the peers are `{'a', 'late'}`, and `waitingPlayers` holds the player.
2. `table_host_test.dart`: "a joiner whose link broke gets no answer, and the table waits for its seat". Old: after the break the state version 2 was the move of the joiner, seat 1 kept `HumanHolder('A')` ("a drop during a match is story 2"). New: the state version 2 is the change of the holder only; seat 1 has `HumanHolder('A', waiting: true)`; the move that the table had not taken is dropped (`grandTichuDecided[1]` is false); the phone gets no answer. The next proposal of the other joiner has the state version 2 as before.
3. `table_host_test.dart`: "an unreadable message from a seated joiner during the match: the link is closed, and the others get their snapshots and answers". Old: the other joiner proposes with the state version 1, and the snapshot and the view have the state version 2. New: the closed link makes the seat wait (`HumanHolder('A', waiting: true)`, state version 2), so the other joiner proposes with the state version 2, and the snapshot and the view have the state version 3. The design notes do not name this test; it changes for the same reason as test 2 (a link that ends during the match makes the seat wait).
4. `table_joiner_test.dart`: "a message that has no place during the match". Old: the check "a seating" expected that `SeatingMessage(seating, yourSeat: 1)` during the match is an unreadable message. New: 2 checks in its place, "a seating that names another seat" (`yourSeat: 3`) and "a seating with no seat" (`yourSeat: null`), both unreadable; a seating with the seat of the session is legal (new group "story 2: a seating during the match").

Changes of shared test fixtures, with no changed expectation: `OpenTable.start` in `table_host_test.dart` takes `targetPoints`, `botTimeLimit` and `botFactory`; the `messages` list of `table_protocol_test.dart` has 2 more messages (`SeatingMessage(..., yourSeat: null)`, `TableEnded()`); the `setUp` of `table_joiner_test.dart` gives the joiner a fake timer factory. The baseline test "a move while the link to the host is gone waits" is unchanged and passes: the move still does not complete while the link is gone.

**Matrix rows.** Every row has at least one test. Open points of the coverage are the 2 named under "Surprises" (the first `_interrupted` check, `dropSends()`).

**Left open, outside the tasks.**
- The host drops a proposal from the phone of a waiting player with the log text "a proposal before a hello". The text is not exact for a player that said hello and waits.
- `seatWaitingPlayer` is not played by the runner; its tests are in `table_host_test.dart` and `table_joiner_test.dart`.
- The generator of the drops has the seed of the match, as the deal has. The 2 number rows are equal at the start; this changes no result, but a seed of its own would be cleaner.
- The Contract index row "Link interface and table protocol" listed parts, so it now names the new parts (`drop`, `reconnect`, the seating of a waiting player, `TableEnded`).

After the review (2026-12-23, patches by the main session; the Review Triage Log has the findings):

- Note 2 above no longer holds: the host catches no `StateError` of `replaceHolder`. `LocalGameSession.running` is new, and the host's `_over` reads it.
- Note 7 above no longer holds: a joiner that the host refused starts no timer and keeps its reason.
- A known player who says hello after the match stopped on an error gets `TableEnded`. After a match that reached its end the player gets the seating and the last snapshot, as before.
- A proposal for a seat that a bot holds closes the link of that phone. This can happen only after the end of a match that a stand-in bot finished.
- New tests: 7 in `table_host_test.dart`, 2 in `table_joiner_test.dart`; one more check in the error test of the host. The test "a link that breaks in the moment in which the session of the host player is disposed" (written in this story) no longer expects the log line of the catch.
- Checks after the patches are in the hand-over of the main session: `dart analyze`, `dart test`, the 5 simulate runs and the app tests.

## Plan Change Log

- 2026-12-23, review, no loopback. Design Notes, "Host rules": `_over` was planned as a flag that `session.done` sets. It is now read from the session (`LocalGameSession.running`), so it is true in the moment of a `dispose` and the host needs no catch around `replaceHolder`. KEEP: the host checks before it changes a holder; it does not catch after.
- 2026-12-23, review, no loopback. Design Notes, "Joiner rules": the timer of `lostAfter` does not start for a joiner that holds a refusal. KEEP: a refusal is not overwritten by "table lost".

## Review Triage Log

Pass 1, 2026-12-23, lens `quick`: 10 findings. high 0, medium 4, low 6, false 0. Patches by the main session, each test written first and seen to fail, unless the row says otherwise.

| # | Finding | Verdict | Route | Evidence |
|---|---------|---------|-------|----------|
| 1 | After the end of the match a phone rejoins at a seat that a stand-in bot holds; its proposal throws an `ArgumentError` out of the link handler of the host | medium | patch | Reproduced with a new host test (`Invalid argument (seat): no human seat of the session: 2`). `_onProposal` now closes the link of a phone that proposes for a seat that a bot holds, with a log line. |
| 2 | A player whose link was gone when the match stopped on an error says hello later and is seated at a dead table | medium | patch | Reproduced with a new host test (the phone got the seating). A known player now gets `TableEnded` and no seat when the match is over and did not reach `matchEnd`. A session that the app disposes without `TableHost.close()` is the same case for the host. |
| 3 | The remote session drops a move that a listener sends on the view of the rejoin | medium | patch | Reproduced with a new joiner test (no proposal reached the host). `_onSnapshot` ends the rejoin and completes the dropped moves before it calls the listeners. |
| 4 | `TableHost._replaceHolder` catches every `StateError` of the publish chain | medium | patch | The spine convention "Errors" forbids it. `LocalGameSession.running` says whether the match goes on; the host reads it (`_over`) before each change of a holder, and the catch is gone. The test of a link that breaks while the session is disposed passes with the log line of the drop only. Not done: `_interrupt()` before `_publish()` in `Table.replaceDriver`. An exception of a snapshot callback is a bug and now reaches the caller. |
| 5 | Waiting players are never told that no seat can come any more | low | deferred | True for the 2 cases named. The host player closes the table after the result, and then they get `TableEnded`. The message belongs to the screen of story 5; entry in `deferred-work.md`. |
| 6 | `seatWaitingPlayer` changed state before a step that could throw; `replaceHolder` removed the old seat before the bot factory could throw | low | patch | 2 new host tests, both failed before. `_over` no longer lags behind `dispose`, so the precondition holds before any change. `replaceHolder` builds the bot first. |
| 7 | On the error path the host emptied `waitingPlayers` without a call of the listeners | low | patch | The error test now counts the listener calls (0 before, 1 after). |
| 8 | `Table.replaceDriver` cancels every open request | low | rejected | The reviewer confirms that it is correct and that 3 tests fail without it. A bot that thinks is asked again at a holder change, as the doc of `replaceDriver` said before; a queued answer is dropped as the run loop dropped it at the baseline. No change. |
| 9 | Test gaps: the guard for the player id of the host player, a second hello during the match, a refused joiner after 60 s | low | patch | 2 new host tests pass at once: the guards were there. A refused joiner now starts no timer and keeps its reason (new joiner test, failed before); this replaces the builder's note 7. Not done: a test for the baseline guard `_peers[seat] != peer`, which no flow of this story reaches while a match runs. The limits of the runner as a gate are in `deferred-work.md`. |
| 10 | The joiners of the runner used the real timer of 60 s | low | patch | The runner gives its joiners a timer that never fires, so the stall timer is the one clock of a match, as its doc says. No test: the change removes a timer, and the runs with drops print the same text as before it. |

## Design Notes

**Holders.** A waiting seat and a stand-in are seat holders, so they travel in the table snapshot and need no message of their own. The driver of a waiting seat stays a human seat of the session: the table asks it and waits, with no time limit, which is Q's decision 1c. `Table._isBot` reads the holder type, so a stand-in is a bot for the loop (call request, time limit, fallback move, bot fault).

**`Table._step` (E03-REQ-28).** `_nextEvent` returns an event, and `_step` goes on one microtask later. `replaceDriver` or `stop` can run in between. The fix is one check of `_interrupted` after each of the 2 awaits. Write the test first: a table with scripted drivers, the answer of one driver, then `replaceDriver` after k microtask hops, for each k. It must fail for at least one k at the baseline.

**`LocalGameSession.replaceHolder(seat, holder)`.** One method for every change: waiting human, present human, stand-in bot. It builds the driver for the holder (a new `_HumanSeat`, or a paced bot driver from the kept bot factory), updates `_humans` and `_bots`, drops the waiting moves of an old human seat and calls `_table.replaceDriver`. The host owns the rules about when a change is allowed.

**Host rules.**
- The host keeps `_over`: true when `session.done` has completed, with a value or an error. After that it changes no holder.
- Hello, in this order: a second hello on the same link is dropped as today; a version mismatch is refused; a player id that the seating holds takes the seat over (rejoin and takeover are the same code); a player id in `waitingPlayers` replaces the link of that waiting player; an unknown id is seated before the start as today, and waits or is refused during a match.
- At a rejoin the host sets the link of the seat first, sends the seating and then calls `replaceHolder`, so the snapshot of the change goes to that phone through `onSnapshot` like to every phone.
- The answers to proposals stay as in story 1. A proposal of a seat whose link changed gets no answer (`_peers[seat] != peer`).
- The host sends `TableEnded` with `_send` to every seated and waiting link before it closes the link.

**Joiner rules.**
- `PeerDisconnected` of the host: `connected` is false, the timer of `lostAfter` starts, the remote session marks every move that waits as dropped. `PeerConnected`: the timer stops, the joiner says hello again.
- The first `SnapshotMessage` after a reconnect is the snapshot of the rejoin: the session takes it when its version is higher, completes the dropped moves with null and notifies. A `send` while the link is gone is a dropped move too.
- `TableClosed(reason)` is an `Exception` with the reasons `endedByHost` and `lost`. It is the `failure` of the joiner, and of the session when one exists. An unreadable message stays a `FormatException` as in story 1.
- A `SeatingMessage` after the start is legal. It is a problem only when it names another seat than the one of the session.

**Why a dropped move is not sent again.** The table can have a stand-in bot between the break and the rejoin. A move that the player chose before must not be applied to a later table. The host drops its side too (`replaceHolder` gives a new human seat). The player sees the table of the rejoin and moves again. `send` completes with null so that the screen leaves its "sending" state; the doc of `GameSession.send` says so.

**`MemoryLink.drop` loses the waiting messages** of that connection in both directions, as a radio does. So a random drop in the runner gives both cases: a proposal that never arrived, and a move that the host applied with a lost answer.

**Runner, `--drops <n>`.** Needs `--joiners`. After each snapshot of the host the runner breaks the link of one connected joiner with the chance n in 1000, from a random generator with a seed of the match. Each dropped joiner gets a plan from the same generator: come back after some snapshots; or get a stand-in bot (a random bot) and come back later; or get a stand-in bot and stay away. When the link is idle and the table waits for a dropped seat, the runner does the next step of a plan at once, so no match stands still. The checks of story 1 hold for every connected session; a session may skip state versions only over a break. The line of a match ends with `, drops <a>, stand-ins <b>, rejoins <c>` in runs with the option only.

**Tests of story 1 that change**, each because this story replaces the behaviour:
- `table_host_test.dart`: a hello after the start was refused with `matchRunning`. Now: rejoin, waiting player or `tableFull`.
- `table_host_test.dart`: a broken link during the match gave a log line only. Now the seat waits in the snapshot.
- `table_joiner_test.dart`: a seating after the start was an unreadable message. Now it is legal.
- `table_joiner_test.dart` and `table_protocol_test.dart`: every use of `RefuseReason.matchRunning` and of a non-null `yourSeat` type.
- A test that pins "with no link the move waits", if one exists: now the move is dropped and completes at the rejoin.
Name each changed test in Implementation Notes with its old and new expectation. Change no other test of the baseline.

- Working rules of this repository: write the test of a matrix row first and see it fail, then the code; one test at a time. Format only the files you touch (`dart format <file>`); never run `dart format .` at the repository root. Resolve packages with `flutter pub get`. Packages do not print: use the log callback. An exception means a bug: no code catches an exception to go on silently; bytes from a link are outside input and the decoder throws only `FormatException`. Do not commit, do not push, do not change a ticket file or the frozen block of this plan; if the frozen block is wrong, stop and say so in Implementation Notes. Tick each task in this plan when it is done and write decisions and surprises into Implementation Notes.

## Verification

**Commands** (each with `export PATH=/opt/flutter-sdk/flutter/bin:$PATH`, from the repository root unless a directory is named):
- `(cd packages/tichu_table && dart analyze --fatal-infos)` -- expected: no issues
- `(cd packages/tichu_table && dart test)` -- expected: all tests pass
- `(cd packages/tichu_table && dart run tichu_table:simulate --matches 100 --seed 1 --joiners 3 --drops 20)` -- expected: `finished 100, failed 0`, exit code 0, and drops, stand-ins and rejoins above 0
- `(cd packages/tichu_table && dart run tichu_table:simulate --matches 200 --seed 1 --joiners 3)` and `--matches 50 --seed 1 --joiners 1` -- expected: the text of the baseline revision, compared with `cmp`
- `(cd packages/tichu_table && dart run tichu_table:simulate --matches 20 --seed 1)` and the same with `--team-a heuristic --team-b random` -- expected: the text of the baseline revision, compared with `cmp`
- `(cd app && flutter analyze && flutter test)` -- expected: no issues, all tests pass (the app is not changed; the session it uses is)

---
title: 'Four random bots finish 1,000 matches with no crash'
type: feature
ticket: '2'
created: '2026-12-22'
status: built
baseline_revision: 'ec9492752a91fea7e375279758ab35cf159da052'
route: full
route_source: auto
risk: low
review: quick
review_source: pinned
lenses_ran: [quick]
review_loop_iteration: 0
context:
  - _bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md
  - _bmad-output/initiative-tichu-app/tickets/epic-rules-engine-and-solo-match/rules-tichu.md
  - _bmad-output/initiative-tichu-app/tickets/epic-rules-engine-and-solo-match/tickets/story-a-round-of-tichu-plays-out-under-the-rules-plan.md
---

<frozen-after-approval reason="human-owned intent — do not modify unless human renegotiates">

## Intent

**Traces:** E01-REQ-18 to E01-REQ-27, OKR-1, INV-1, INV-2, INV-5, INV-6

**Problem:** The engine plays one round. Nothing plays a match to the target points, no bot exists, and nothing measures crash-free matches (OKR-1).

**Approach:** Extend the engine to the end of a match. Add the pure Dart packages `tichu_bots` (bot interface, random bot) and `tichu_table` (the one table loop of AD-4, seat drivers, simulation runner). CI runs 1,000 simulated matches.

## Boundaries & Constraints

**Always:** INV-1, INV-2, INV-5, INV-6. AD-2: only `apply` makes a next game state. AD-3: bots take randomness from their seed only. AD-4: one table loop; a driver of a seat can be replaced at any time. AD-7: a bot gets the seat view of its seat only, is built from plain data, has an asynchronous interface, and loses its move after 10 s. No package imports Flutter or a plugin.

**Never:** Screens, a human driver with a user interface, the bot pace of E01-REQ-32 (ticket 1.3). JSON forms and saving (1.4). The link interface and the table protocol (E03). Bots stronger than random play (E02). No change to the 1.1 rule behaviour before a round is scored.

## I/O & Edge-Case Matrix

| ID | Scenario | Input / State | Expected Output / Behavior | Error Handling |
|----|----------|--------------|---------------------------|----------------|
| E01-REQ-18 | Match end | Target 300; totals 310 to 250 after a round | Phase `matchEnd`; team 0 wins | none |
| E01-REQ-18 | Equal totals | Target 300; totals 300 to 300 | The match goes on to another round | none |
| E01-REQ-18 | Below target | Totals 250 to 120 | Phase `roundEnd`; the next round starts when all 4 seats are ready | `StartNextRound` in another phase: `wrongPhase` |
| E01-REQ-19 | Random bot | Two random bots, same seed, same seat views | The same moves | none |
| E01-REQ-20, INV-2 | Declared view | A bot that records its input | The input is the seat view of its seat and the time budget, nothing else | none |
| E01-REQ-21, INV-6 | Time limit | A bot that never answers; limit 50 ms in the test | The table plays the fallback move; the match goes on | fault of kind `timeout` recorded |
| E01-REQ-22, INV-1 | Illegal bot move | A bot that proposes an illegal move | The table plays the fallback move | fault of kind `illegalMove` recorded |
| E01-REQ-23 | Simulation | `simulate --matches 20 --seed 7` | 20 matches run with no user interface; exit code 0 | bad arguments: usage text, exit code 64 |
| E01-REQ-24, OKR-1 | Failed match | A bot that throws in match 3 | The runner prints the seed of match 3, runs the other matches, exits with code 1 | none |
| E01-REQ-25, OKR-1 | Count | `simulate --matches 1000 --seed 1` | Last line `finished 1000, failed 0` | none |
| E01-REQ-26 | Repeatable | The same command twice | The same output line for line | none |
| E01-REQ-27, OKR-1 | CI gate | A push that changes a file under `packages/` | The CI job runs the 1,000-match simulation and fails on a failed match | none |

</frozen-after-approval>

## Code Map

- `packages/tichu_engine/lib/src/engine.dart` -- `apply`, `legalMoves`, `seatsToAct`, `fallbackMove`, `_scoreRound` (round end today: phase `roundEnd`, terminal). Extend here.
- `packages/tichu_engine/lib/src/game_state.dart` -- `GameState`, `Phase`, `MatchSetup(seed, targetPoints)`; add the ready flags and `matchEnd`.
- `packages/tichu_engine/lib/src/move.dart` -- sealed `Move`; add `StartNextRound`.
- `packages/tichu_engine/lib/src/seat_view.dart` -- `SeatView`, `viewFor`; holds all that `legalMoves` reads for one seat.
- `packages/tichu_engine/lib/src/rng.dart` -- `Rng` (xorshift32); reuse for bots.
- `packages/tichu_engine/test/` -- 201 tests; `random_rounds_test.dart` asserts `Phase.roundEnd` at the end of a round and must keep passing.
- `pubspec.yaml` (root) -- workspace list; add the two packages.
- `.github/workflows/ci.yml` -- loops over `packages/*/`; add the simulation step.

## Tasks & Acceptance

**Execution:**
- [x] `packages/tichu_engine/lib/src/{move,game_state,engine,seat_view}.dart` -- add `StartNextRound`, `Phase.matchEnd`, ready flags; score → `matchEnd` or `roundEnd`; when all 4 seats sent `StartNextRound`, deal round `roundIndex + 1` -- E01-REQ-18
- [x] `packages/tichu_engine/lib/src/engine.dart` -- add `legalMovesInView(SeatView)`; it returns the same list as `legalMoves(state, seat)` -- a bot needs legal moves from its view
- [x] `packages/tichu_engine/test/match_test.dart` -- matrix rows of REQ-18; `legalMovesInView` equals `legalMoves` for every seat in every state of 200 random rounds
- [x] `packages/tichu_bots/` -- `BotSpec`, `InformationAccess`, `Bot`, `BotRequest`, `createBot`, `RandomBot`; tests for REQ-19
- [x] `packages/tichu_table/lib/` -- `SeatDriver`, `BotDriver`, `Table` (loop, time limit, faults, snapshots, `replaceDriver`), `runMatch` helper; tests for REQ-20, 21, 22 and for a driver replaced during a request
- [x] `packages/tichu_table/bin/simulate.dart` and `lib/src/simulation.dart` -- runner; tests for REQ-23 to 26 (run the function with injected bots and an output sink)
- [x] `.github/workflows/ci.yml` -- step `dart run tichu_table:simulate --matches 1000 --seed 1` -- E01-REQ-27
- [x] `pubspec.yaml` -- add both packages to the workspace

**Acceptance Criteria:**
- OKR-1: WHEN `dart run tichu_table:simulate --matches 1000 --seed 1` runs, the simulation runner shall print `finished 1000, failed 0` and exit with code 0.
- INV-5: The packages `tichu_bots` and `tichu_table` shall depend only on pure Dart packages.
- AD-4: WHEN a test replaces a driver that has an open request, the table shall ask the new driver and finish the match.

## Implementation Notes

- Engine state: `GameState.readyForNextRound` and `SeatView.readyForNextRound` (one flag for each seat), and the getter `winningTeam` on both (0 or 1 at `matchEnd`, else null). A new reason code `alreadyReady` answers a second `StartNextRound` of a seat.
- `legalMoves` and `legalMovesInView` call one private function that takes only what the seat may see, so the two lists cannot differ.
- Tests of ticket 1.1 changed only where they look at a scored round: `seatsToAct` is now `[0, 1, 2, 3]` and `legalMoves` is `[StartNextRound()]` at `roundEnd` (4 places in `round_test.dart`, `seat_view_test.dart`, `random_rounds_test.dart`). The random-round test also sends a second `StartNextRound`, so its check "every reason code was returned" still covers all codes.
- `MatchSetup` still holds only seed and target points. The engine cannot hold a `BotSpec`, because `tichu_bots` depends on the engine. The bot specifications travel as seat holders in the table snapshot. The spine convention "match setup holds the bot specification of each bot seat" is open for ticket 1.3 or E04.
- `SeatDriver` has `holder`, `requestMove(MoveRequest)`, `cancelRequest()` and `moveRejected(move, reason)`. `SeatHolder` is `HumanHolder(name)` or `BotHolder(spec)`; the table tells a bot from a human by the holder. `BotDriver` builds the `BotRequest` from the declared information access. The package has no human driver; the tests use fakes in `test/helpers.dart`.
- Step 2 of the loop asks only one bot at a time: the first bot seat in `seatsToAct`. Human requests are open next to it. So a table of bots has one open request at any time, and a match repeats even if a later bot answers after a real delay.
- `replaceDriver` cancels the open request of the seat, raises the state version, publishes a snapshot and ends the open step. The next step asks again, so the open requests of the other seats are cancelled and opened again too.
- An answer of a human that comes in the same moment as the accepted move of another seat is dropped. The driver gets a new request when its seat still has a move.
- A bot that is late or illegal on a request about optional moves gives a fault and no move (no fallback move exists for a seat that need not act). "No move" from a bot that must act is a fault of kind `illegalMove`.
- Time budget: `Table.botBudget` defaults to 5 s, or to the time limit when the limit is shorter. E02 sets the real budget.
- Time limit: the table uses one timer for all bot requests, not one for each request. A timer for each request cost about 40 % of the simulation run time (2 min 16 s against 1 min for 1,000 matches). The limit cannot stop a bot that blocks its thread; E02 decides how such a bot runs.
- An exception of a bot or a driver ends `Table.run` with that exception. The simulation runner is the only place that catches it. A late exception of a bot whose request is already closed goes to the log callback.
- `Table.stop()` ends a run; `runMatch(maxRounds: n)` uses it. `MatchReport` holds the last state, the faults and the longest bot move of each seat.
- Simulation: matches count from 0 (`match 0 seed 1`). `--matches` defaults to 1000 and `--seed` to 1. `finished N` counts the matches with no failure. A match with a bot fault runs to its end and is then failed. Line of a failed match: `match 3 seed 10: failed, exception: Bad state: boom`; before the last line: `failed seed 10: ` and the 4 bot specifications. Stack traces go to stderr. `--name=value` and `--help` also work.
- E01-REQ-25 in `dart test` runs 200 matches with a target of 200. The run of 1,000 matches is the CI step and the verification command.
- Measured on the development machine: 1,000 matches with seed 1 take 60 to 66 s and give `finished 1000, failed 0`; a match has 5 to 63 rounds, median 18. Two runs give the same 1,001 lines. The spine assumed at most 5 minutes in CI.
- `.github/workflows/ci.yml` ran on GitHub for commit `6292e90` (run 51013667274): all steps passed; the tests took 63 s and the 1,000 matches 24 s.
- Test counts: `tichu_engine` 214 (13 new in `match_test.dart`), `tichu_bots` 11, `tichu_table` 39.
- After the build Q asked for a check of the rules against an official site. Commit `01db9da` is part of the reviewed diff. It follows the publisher's rules and FAQ in 2 points: the Phoenix with 2 readings (the higher reading is the default, `phoenixAs` names the lower one, also for a straight with no gap) and no Tichu call while the exchange is in part done (reason `tichuDuringExchange`). `rules-tichu.md` names the sources. The random bot test "gives no move when the only optional move is a call" now uses a seat that waits before the first lead, because a seat can no longer call after it gave its cards. Test counts after that commit: `tichu_engine` 219, `tichu_bots` 11, `tichu_table` 39; 1,000 matches with seed 1: `finished 1000, failed 0`.
- After the review patches (see the triage log): `tichu_engine` 219, `tichu_bots` 11, `tichu_table` 41 tests pass; 1,000 matches with seed 1 give `finished 1000, failed 0`.

## Plan Change Log

- 2026-12-22, after the build: Q wrote "Check the rules from an official site first, not only from memory". That message reopens the frozen line "No change to the 1.1 rule behaviour before a round is scored" and the story line "Must not change: the public functions of the rules engine from story 1". Commit `01db9da` changes 2 rules of ticket 1.1 to the publisher's rules and FAQ (Phoenix with 2 readings, Tichu call during the exchange), adds the reason `tichuDuringExchange` and rewords E01-REQ-04. No code was reverted: the changes do not touch the match end, the bots or the table loop. KEEP: everything else of this build.

## Review Triage Log

Pass 1 (quick lens, 2026-12-22, diff from the baseline to commit `01db9da`): 0 high, 3 medium, 4 low, 1 false, 0 maybe-false.

| Finding | Verdict | Route | Evidence and action |
|---------|---------|-------|---------------------|
| Commit `01db9da` changes rule behaviour of ticket 1.1 against the frozen block and rewords E01-REQ-04 | false | rejected | The changes are real and wanted: Q asked for them after the build. The Plan Change Log now records it. The fallback move takes the lower reading of a straight; that fits its rule "the lowest rank". |
| A human at a table with a bot can never call Tichu before the exchange (`table.dart`, step 2) | medium | patch | True: the first bot gave its cards in the same step. In the exchange the table now asks the bots when every human seat has given its cards. New test "a human can call Tichu before the exchange at a table with bots". A bot cannot call before the exchange at such a table; see `deferred-work.md`. |
| An answer of a bot that blocks its thread past the time limit is played with no fault (E01-REQ-21, INV-6) | medium | patch | True: the timer cannot fire while the thread is blocked, and `close` did not compare the time. An answer that arrives after the limit is now a timeout: fault and fallback move. New test with a bot that blocks for twice the limit. |
| `MatchSetup` holds no bot specification (spine convention) | medium | defer | True and already in the Implementation Notes. The engine cannot hold a `BotSpec` while `tichu_bots` depends on the engine. Ticket 1.4 needs the specifications in the saved match; entry in `deferred-work.md` and a note on ticket 1.4. |
| A move of a replaced driver, or a move after `stop()`, can still be applied in a window of one microtask (AD-4) | low | rejected | The window exists: `_step` does not read `_interrupted` again after `_nextEvent` returns. No caller can reach it today (tests and the runner replace and stop from snapshot callbacks and timers). The fix adds guards for a state that no test shows. Recorded in `deferred-work.md` for E03, where a bot takes over a seat during play. |
| An error of a bot after the end of its request goes only to the optional log callback | low | rejected | By design (Implementation Notes). In the simulation such an error can only follow a timeout, and the fault of the timeout fails the match already. A note on ticket 1.3 tells the app to pass a log callback. |
| E01-REQ-27 and OKR-1 are not shown by a CI run | low | patch | True until the push. The CI run of the pushed commit is the check. |
| The random bot copies the 2,184 exchange moves on each request (story note) | low | patch | True. The bot now picks from the list of the engine. The output of 60 simulated matches is the same before and after. |

## Design Notes

- Round end: `roundEnd` stays a real phase so that players can read the result. `seatsToAct` lists the seats that are not ready; `StartNextRound` marks one seat ready; the fallback move in `roundEnd` is `StartNextRound`. The new round keeps `result` of the last round until its own score. `matchEnd` has no legal move. Match over: a total is at or above the target and the totals differ.
- `BotSpec`: `botId` (String, `'random'`), `level` (int), `seed` (int), `information` (`InformationAccess.seatView` is the only value). `createBot(spec)` throws on an unknown id.
- `Bot.chooseMove(BotRequest)` returns `Future<Move?>`. `BotRequest` holds `view`, `mustAct` and `budget`. Null is allowed only when `mustAct` is false.
- Random bot, so that a match ends (a uniform choice calls Grand Tichu in half of all hands and totals fall without end): when a call is among the legal moves it calls with probability 1 in 20, else it picks uniformly among the other legal moves. When `mustAct` is false it answers with a move in 1 of 4 requests.
- Table loop, one step: (1) ask each bot seat that has optional moves, in seat order, and take the first move; (2) else await the first answer among the seats in `seatsToAct` and the human seats with optional moves; (3) `apply`; a rejected human move goes back to its driver and the wait goes on; a rejected or late bot move becomes the fallback move plus a fault; (4) cancel the other open requests, raise the state version, publish a table snapshot. Bots only: every await completes in seat order, so a match repeats.
- `TableSnapshot`: state version, game state, holder of each seat (human name or bot specification). No JSON here.
- The table measures each bot answer with a `Stopwatch` and keeps the longest per seat (OKR-4 hook). Timing never changes a result.
- Simulation: match `i` uses seed `seed + i`; the bot of seat `s` uses seed `matchSeed * 4 + s`. One line per match (`match 3 seed 10: 1040:860 in 17 rounds`), failing seeds on their own lines, then `finished N, failed M`. A match is failed on an exception, a bot fault, or more than 500 rounds. Options: `--matches`, `--seed`, `--target` (default 1000).

## Verification

Environment: run `export PATH=/opt/flutter-sdk/flutter/bin:$PATH` in every shell call; `dart pub get` at the repository root reaches pub.dev. Do not commit and do not push.

**Commands:**
- `for d in packages/*/; do (cd $d && dart analyze --fatal-infos && dart test); done` -- expected: no issues, all tests pass (the engine suite takes about 2.5 minutes)
- `cd packages/tichu_table && dart run tichu_table:simulate --matches 1000 --seed 1` -- expected: last line `finished 1000, failed 0`, exit code 0; report the run time

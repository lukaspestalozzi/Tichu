---
title: 'The search bot beats the heuristic bot in simulation'
type: feature
ticket: '3'
created: '2026-12-22'
status: built
baseline_revision: '417455ed555fde974c24110c1dc039cb0fac5b02'
route: full
route_source: auto
risk: high
review: quick
review_source: pinned
lenses_ran: [quick]
review_loop_iteration: 0
context:
  - _bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md
  - _bmad-output/initiative-tichu-app/tickets/epic-rules-engine-and-solo-match/rules-tichu.md
  - _bmad-output/initiative-tichu-app/tickets/epic-bot-ladder/epic-bot-ladder.md
  - _bmad-output/initiative-tichu-app/tickets/epic-bot-ladder/tickets/story-the-heuristic-bot-beats-the-random-bot-in-simulation-plan.md
---

<frozen-after-approval reason="human-owned intent — do not modify unless human renegotiates">

## Intent

**Traces:** E02-REQ-12, E02-REQ-13, E02-REQ-14, E02-REQ-18, OKR-2, INV-1, INV-2, INV-5, AD-3, AD-7

**Problem:** The strongest bot plays by fixed rules and never looks ahead. Q decided on 2026-12-22 that the next level is a search bot that plays out possible card distributions with the heuristic bot. No run compares one bot level with the level below over 1,000 matches when a match takes many seconds.

**Approach:** Add a search bot (bot id `search`, level 2) to `tichu_bots`. For a request in the phase `playing` it deals the cards that it has not seen to the other seats, plays each candidate move to the end of the round with heuristic players, and takes the move with the best mean result. The bot specification gets an optional playout count that makes the bot repeatable with no clock. The simulation runner reads `search:<count>` as a team bot. A CI step runs a few matches with the search bot on each package change. A ladder workflow that a person starts runs each pair of levels in parts and adds the parts up.

## Boundaries & Constraints

**Always:** INV-1: the search bot proposes only moves of `legalMovesInView`; the table checks every move. INV-2, AD-7: the bot reads the seat view of its request and nothing else; the cards of the other seats in a playout come from the bot's own random deal of the unseen cards. AD-3: all randomness comes from the seed of the bot specification and the content of the seat view; with a playout count the bot reads no clock; the same arguments give the same output of a simulation run. INV-5: no package imports Flutter or a plugin. The engine stays the one place that knows the rules: a playout moves a game state only with `apply`.

**Never:** No time budget, no isolate and no second search level (story 4). No change to the app code and its texts (story 2). No change to the choices of the heuristic bot: the match lines of `--team-a heuristic --team-b random` and of a run with no team option stay byte for byte. No change to the rules engine; if a playout cannot be built with the public API of the engine, stop and report that as a blocker in the Implementation Notes. No change that makes a saved match of today unreadable: the JSON form of `BotSpec` only gets one optional key, written only when it has a value, and the schema version stays. No new package dependency. No trained model.

## I/O & Edge-Case Matrix

| ID | Scenario | Input / State | Expected Output / Behavior | Error Handling |
|----|----------|--------------|---------------------------|----------------|
| E02-REQ-12 | Search | A request in the phase `playing` with 2 or more legal moves | The bot deals the unseen cards, plays each candidate move to the end of the round on the same deals, and answers with the candidate of the best mean result | none |
| E02-REQ-12, AD-7 | A deal fits the view | Any seat view in the phase `playing` | In each deal: every seat has its card count; the own hand is the hand of the view; no card that the view shows as played is in a hand; an exchange card that the bot gave and that was not played is in the hand of the seat that got it | none |
| E02-REQ-12 | One legal move | A request with exactly one legal move | That move, with no playout | none |
| E02-REQ-12 | Before the first play | Requests in the phases `grandTichu` and `exchange`, and "next round" | The answer of the heuristic bot for the same request | none |
| E02-REQ-12, INV-1 | Legal | A request in each phase and situation of recorded matches | A move of `legalMovesInView(view)`; null only when `mustAct` is false | none |
| E02-REQ-12, INV-1 | No fault | Matches of the search bot against the heuristic bot and of 4 search bots | 0 failed matches, 0 bot faults | none |
| E02-REQ-13, AD-3 | Repeatable | 2 search bots with the same seed and playout count, the same request; also the same request after other requests | The same move | none |
| E02-REQ-13 | Playout count in the specification | `BotSpec(botId: 'search', playouts: 20, ...)` to JSON and back | The same specification; a specification with no count writes no key for it; JSON of today (no key) reads as "no count" | A count below 1 or of a wrong type: `FormatException` |
| E02-REQ-13 | No count | A search bot whose specification holds no count | It uses a fixed default count and reads no clock (the time budget is story 4) | none |
| E02-REQ-13 | Runner | `simulate --matches 4 --team-a search:10 --team-b heuristic`, twice | The same text line for line; the win line names `search:10` | `search:0`, `search:x`, `heuristic:5`: a message, exit code 64 |
| E02-REQ-18 | Crash gate | A push that changes a package | A CI step in the job `packages` runs matches `search:<n>` against `heuristic` and fails when a match fails; the step takes under 3 minutes | none |
| E02-REQ-14, OKR-2 | Ladder run | A person starts the workflow by hand, or sets the label `ladder` on a pull request | For each pair (heuristic against random, search against heuristic): 1,000 matches in parts that run side by side; a summary with matches, wins, failed matches and win rate for each pair; the run fails when a rate is below 55 % or a match failed | A part that fails makes the run fail |

</frozen-after-approval>

## Code Map

- `packages/tichu_bots/lib/src/bot.dart` -- `BotSpec` (JSON form with `JsonObject`; see `packages/tichu_engine/lib/src/json.dart` for how an optional key can be read), `BotRequest`, `Bot`.
- `packages/tichu_bots/lib/src/heuristic_bot.dart` -- `HeuristicBot.choose(BotRequest)` is synchronous and a pure function of the view: the player of every seat in a playout. Do not change what it chooses.
- `packages/tichu_bots/lib/src/create_bot.dart` -- `createBot`, `botLevels`; add `search` with level 2.
- `packages/tichu_bots/test/heuristic_bot_test.dart` -- `record(...)` plays matches and records every request to a bot; `viewOf(...)` builds a seat view from a hand. Reuse or move shared helpers into a test support file.
- `packages/tichu_engine/lib/src/game_state.dart` -- `GameState(...)` has a public constructor with every field; `packages/tichu_engine/lib/src/engine.dart` -- `apply`, `viewFor`, `legalMoves`, `legalMovesInView`; `seat_view.dart` -- what the bot knows: own hand, `cardCounts`, `given`, `received`, open trick, passes, finished tricks with every play, calls, wish, finish order, totals, target points.
- `packages/tichu_table/lib/src/simulation.dart` -- `_TeamBot.parse` is the one place that reads the value of `--team-a` / `--team-b`; `_TeamBot.spec(seed)` builds the `BotSpec`.
- `packages/tichu_table/lib/src/table.dart` -- how the table asks the bots (optional moves first, then the seats that must act). Read only.
- `.github/workflows/ci.yml` -- job `packages`, the steps "Simulate 1,000 matches" and "The heuristic bot beats the random bot". New file `.github/workflows/ladder.yml`.

## Tasks & Acceptance

**Execution:**
- [x] `packages/tichu_bots/lib/src/bot.dart` -- optional `playouts` in `BotSpec` (constructor, JSON, `==`, `hashCode`, `toString`); tests in `bot_spec_test.dart` -- E02-REQ-13
- [x] `packages/tichu_bots/lib/src/search_bot.dart`, `create_bot.dart`, exports -- the search bot; tests in `packages/tichu_bots/test/search_bot_test.dart` -- E02-REQ-12, E02-REQ-13
- [x] `packages/tichu_table/lib/src/simulation.dart` -- team bot `search:<count>`, usage text; tests in `simulation_test.dart` -- E02-REQ-13
- [x] `.github/workflows/ci.yml` -- crash gate step -- E02-REQ-18
- [x] `.github/workflows/ladder.yml` -- the ladder run -- E02-REQ-14
- [x] This plan -- Implementation Notes with the design as built and every measured number

**Acceptance Criteria:**
- OKR-2: WHEN 200 matches `--team-a search:<N> --team-b heuristic` run on the build machine with the count N that the ladder uses, the runner shall report 0 failed matches and a win rate of team A of 58.0 % or more. The Implementation Notes give N, the rate and the time of a match. (The 1,000 matches of OKR-2 are the ladder run on GitHub; the main session starts it.)
- OKR-1 and the gate of story 1: `simulate --matches 1000 --seed 1` and `simulate --matches 1000 --seed 1 --team-a heuristic --team-b random --min-win-rate 55` shall print the same match lines as at the baseline revision.
- WHEN 20 matches of 4 search bots run (`--team-a search:<n> --team-b search:<n>`, a small n), the runner shall report 0 failed matches.
- The crash gate step shall take under 3 minutes on the build machine.
- One part of the ladder run shall take under 45 minutes by the measured time of a match; the Implementation Notes give the numbers behind the split.

## Implementation Notes

All commands of the Verification section ran on the build machine with the final code on 2026-12-22. Nothing is committed and nothing is pushed. So the new CI step and the ladder workflow have not run on GitHub: the 1,000 matches of OKR-2 are still open (the main session starts the ladder run).

**Measured numbers (build machine, 4 cores)**

- OKR-2, acceptance: 200 matches `--team-a search:80 --team-b heuristic` in 4 parts of 50 matches (`--seed` 1, 26, 51, 76: the match seeds 1 to 100, the first 4 parts of the ladder run), 4 processes side by side. Each part: `finished 50, failed 0`. Wins of team A: 39, 39, 35, 38 = 151 of 200, a win rate of 75.5 % (limit: 58.0 %). The parts alone: 78.0, 78.0, 70.0, 76.0 %. Over the 2,172 rounds the search bot scores 27.0 points more than the heuristic bot for each round.
- N = 80: the count that the ladder run uses (`SEARCH_BOT: "search:80"` in `ladder.yml`) and the default count of the bot (`SearchBot.defaultPlayouts`).
- Time of a match with `search:80` against `heuristic`: 16.3 s with 4 processes side by side (the 4 parts took 837, 776, 823 and 824 s for 50 matches each); 14.4 s for one process alone (8 matches in 115 s) and 13.4 s in a second measurement (10 matches in 134 s). A match has 10.9 rounds on average.
- The longest move of a search bot with 80 deals: 812 ms in 10 matches (temporary script, not in the repository), and 1.4 s in 96 matches of the tuning runs with an older candidate list. The table stops waiting at 10 s.
- OKR-1 and the gate of story 1: `simulate --matches 1000 --seed 1` (43 s) and `simulate --matches 1000 --seed 1 --team-a heuristic --team-b random --min-win-rate 55` (9 s, `team A (heuristic) won 1000`, exit code 0) print the same bytes as at the baseline revision 417455e. The outputs of the baseline were saved before the first change and compared with `cmp`.
- `simulate --matches 4 --seed 1 --team-a search:10 --team-b heuristic`, 2 times: the same text byte for byte (8 s for a run). The first 8 match lines of the part with `--seed 26` came out the same in a second process.
- 4 search bots: `simulate --matches 20 --seed 1 --team-a search:8 --team-b search:8`: `finished 20, failed 0`, 10:10, 71 s.
- Crash gate: `simulate --matches 20 --seed 1 --team-a search:8 --team-b heuristic`: `finished 20, failed 0`, exit code 0, 32 s and 40 s in 2 runs (limit: 3 minutes). The search bot wins 4 of the 20 matches. With 8 deals it is weaker than the heuristic bot; see "Playout count and strength".
- Ladder split: 20 parts of 50 matches (25 match seeds each, `--seed` 1, 26, ... 476). One part: 50 × 16.3 s = 13.6 minutes for the search bot, under 1 s for the 50 matches of the heuristic bot against the random bot, and about 2 minutes to install Flutter (limit: 45 minutes). All parts: 1,000 × 16.3 s = 4.5 hours of computing time. The time on a GitHub runner is not measured. The spine notes 24 s in CI for 1,000 matches of random bots, against 43 s on the build machine today, so a runner should not be slower than the build machine.
- Tests: `tichu_bots` 80 (51 before), `tichu_table` 127 (111 before), `app` 189, all pass. `tichu_engine`: no file changed, tests not run. `dart format`: 0 changed. `dart analyze --fatal-infos` in the 3 packages and `flutter analyze`: no issues.

**Bot specification (E02-REQ-13)**

- `BotSpec.playouts`: an optional whole number, 1 or more. Meaning (in the doc of the field and in the usage text of the runner): the number of card distributions (deals) that the search bot plays out for one request. Each candidate move is played one time on each deal, so a request costs `playouts × candidates` playouts.
- JSON: the key `playouts` is written only when the specification holds a count. A form with no such key reads as "no count", so every saved match of today stays readable and writes the same text as before. A count below 1, a count of a wrong type and an explicit `null` are a `FormatException`. The engine has no reader for an optional key and must not change, so `BotSpec.fromJson` asks the decoded map itself if the key is there. No schema version changed.
- `==`, `hashCode` and `toString` hold the count. `toString` adds `, 20 playouts` only with a count, so the line of a failed match names it (AD-3).

**Search bot as built (E02-REQ-12)**

- `packages/tichu_bots/lib/src/search_bot.dart`: `SearchBot`, id `search`, level 2. `search(request)` returns a `SearchReport` (candidates, mean result of each one, number of deals, answer) or null when the bot answers with no playout. `choose` is the answer with no future. `dealUnseenCards(view, rng)` is the deal. The 3 names are public for the tests and for story 4.
- Loop: `for each deal: play each candidate`, as the Design Notes ask. Deal `i` of a request draws from `Rng.forRound(seed of the request, i)`, so a larger count plays the same first deals. The answer is the candidate with the best mean. Of equal means the first candidate wins, and the first candidate is the move of the heuristic bot.
- Result of a playout: the round score of the own team less the round score of the other team, calls included. The chance to win the match near its end was not tried.
- Random numbers: the seed of a request is a 32-bit mix (FNV-1a steps with one more shift) of the seed of the specification and of the view: seat, "must act", round, phase, turn, wish, totals, card counts, calls, hand, every play of the finished tricks and of the open trick, passes. The bot holds no generator and no other state between requests. It reads no clock and does not read the time budget.
- Deal (`dealUnseenCards`): the unseen cards are the 56 cards less the own hand and less every card of the open trick and the finished tricks. An exchange card that the bot gave and that was not played goes to the seat that got it. More than the Design Notes: the Mah Jong, while it is not played, goes to the seat that led the first trick of the round (a human knows this too). The other cards are shuffled and fill each seat up to its card count. A view with fewer unseen cards than the other seats hold is a `StateError`.
- Game state of a playout: built with the public constructor of `GameState` from the view and the deal, then moved with `apply` only. No blocker in the public API of the engine. The seed of the match and the exchange cards of the other seats are not in a seat view: the state has the seed 0 and no exchange cards. A playout ends with the score of the round and reads neither.
- Playout: the heuristic bot plays all 4 seats to the score of the round. It is asked as the table asks, with 2 short cuts that save time. A seat is asked for a bomb out of turn only when its hand holds a bomb (the heuristic bot gives no move with any other hand). A seat is asked for a Tichu call at its turn and not after every move of another seat. Check with a temporary script: for 21,828 moves of 30 matches of 4 heuristic bots, a playout from the real game state after the move gave the real result of the round each time.
- Candidates, the move of the heuristic bot always first, 16 at most:
  - Answer to a trick: a pass, the 3 lowest and the 2 highest plays that beat the trick, the lowest bomb.
  - Lead: of each combination type the 2 lowest plays and the highest one. Of the straights and the pair sequences only the longest ones.
  - Plays that differ in their suits only are one candidate: the one that takes the fewest cards out of a bomb. A play with the Mah Jong gets one wish, by the rule of the heuristic bot. The lower reading of the Phoenix is no candidate.
  - Bomb out of turn on the trick of an opponent: "no move" and the lowest bomb (and the bomb of the heuristic bot when it differs).
  - Gift of a Dragon trick: the 2 seats of the other team. The matrix names the phase `playing` only; the gift is one more request with 2 legal moves, and its playouts are short.
- Tichu call in the phase `playing`: the heuristic bot decides if a call is a candidate. When the heuristic bot wants to call at the turn of the seat, the candidates are the call and the play of the heuristic bot with no call (2 candidates). After a call the table asks again, and the bot then searches for its play. A call that the heuristic bot does not want is no candidate.

**Readings of the frozen matrix that the main session should check**

- "One legal move" and "2 or more legal moves" count the moves besides a Tichu call that the heuristic bot does not make. Example: the legal moves are `CallTichu` and `Pass`, and the heuristic bot does not call. The bot then passes with no playout. Reason: with the call as a candidate of every search the bot called 308 times in 48 matches and made 47 % (see the table below).
- A request that needs no answer (`mustAct` false) has "no move" as one more choice. The bot searches such a request only when it holds a bomb for the trick of an opponent. Else it answers as the heuristic bot (a Tichu call or no move) with no playout. A literal reading of "one legal move: that move" would make the bot call Tichu at every such request.
- Before the first play (Grand Tichu, exchange, call request of the exchange) and for "next round": the answer of the heuristic bot, as the matrix says.

**Playout count and strength (tuning runs)**

Temporary script (not in the repository): matches of the search bot against the heuristic bot with swapped seats, target 1,000. "Points" is the mean round score of the search bot less that of the heuristic bot.

| Setting | Deals | Matches | Win rate | Points for each round | Time of a match |
| --- | ---: | ---: | ---: | ---: | ---: |
| Call always a candidate | 10 | 6 | 16.7 % | −55.2 | 3.0 s |
| Calls as the heuristic bot, no search of a call | 10 | 80 | 28.8 % | −24.7 | 3.1 s |
| The same | 20 | 48 | 54.2 % | −4.5 | 6.4 s |
| The same | 40 | 48 | 72.9 % | +23.1 | 12.0 s |
| The same | 80 | 24 | 79.2 % | +37.4 | 21.9 s |
| A call of the heuristic bot against all candidate plays | 40 | 48 | 66.7 % | +15.2 | 11.4 s |
| Call always a candidate (308 calls, 47 % made) | 40 | 48 | 54.2 % | +6.7 | 12.2 s |
| Call rule as built | 40 | 96 | 68.8 % | +17.9 | 10.3 s |
| The same, and Dragon, Phoenix and Aces go to a seat that has called with a chance of 0.3 each | 40 | 96 | 68.8 % | +20.1 | 10.1 s |
| Call rule as built, fewer candidates (2 low, 1 high answers; 1 low lead) | 40 | 96 | 62.5 % | +11.8 | 8.9 s |
| Call rule as built, more candidates (4 low answers, 3 low leads) | 40 | 96 | 65.6 % | +17.7 | 9.4 s |
| Call rule as built | 80 | 96 | 80.2 % | +30.1 | 18.0 s |

- The count decides the strength. With few deals the mean of a candidate is noise, and the best of several noisy means is often a bad move: below about 20 deals the search bot is weaker than the heuristic bot. Story 4 must know this: a time budget that gives fewer than about 40 deals for a request makes the bot weak.
- The rows of one count differ by less than their noise (about 7 points for 96 matches), except the 2 rows with the call as a candidate of every search. So the deal stays plain (no card goes to a seat because of its call) and the candidate list stays in the middle.
- After these runs the lead candidates got their bound: only the longest straights and pair sequences, 16 candidates at most. Before, a lead had up to 34 candidates (40 matches of 4 heuristic bots: 6 % of the leads had more than 16), which is 2,720 playouts for one move with 80 deals. Now a request has 4.7 candidates on average and 1,280 playouts at most. The 200 matches of the acceptance criterion ran with this final code.
- 80 is the count of the ladder run because the time allows it. A higher count was not tried.

**Simulation runner (E02-REQ-13)**

- `_TeamBot.parse` reads `<bot id>` or `search:<count>`. The count is 1 to 9 digits with no sign and no space. `search` with no count gives a specification with no count (the bot then uses 80). The win line and the line of a failed match name the value as it was given, for example `team A (search:10) won ...`.
- Exit code 64 with a message that names the value and the option, and the usage text: `search:0`, `search:x`, `search:`, `search:-3`, `search:1.5`, `search:+5`, `search:5:5`, `heuristic:5`, `random:1`, an unknown bot id.
- The usage text names the 3 bot ids and says what the count is and what the bot uses with no count.

**CI (E02-REQ-18) and ladder run (E02-REQ-14)**

- `.github/workflows/ci.yml`, job `packages`: the step "The search bot finishes its matches" after the gate of the heuristic bot: 20 matches `search:8` against `heuristic`. The step fails when a match fails. It sets no win rate.
- `.github/workflows/ladder.yml`: triggers `workflow_dispatch` and `pull_request` of type `labeled`; the job `part` runs only by hand or for the label `ladder`. Matrix of 20 parts. Each part plays 50 matches of each pair (heuristic against random, `search:80` against heuristic) from its seed and stores the 2 texts as the artifact `ladder-part-<seed>`. A match that fails makes the runner exit with code 1, so the part fails (`set -o pipefail`). The job `summary` runs also after a part that failed. It adds up the lines `finished N, failed M` and `team A ... won N` of all parts with `awk`, writes a table (level pair, matches, wins, losses, failed matches, win rate) to the job summary and fails when a pair has not all of its 1,000 matches, when a match failed, when a rate is below 55 % or when a part did not succeed. The concurrency group holds the label, so another label on the pull request does not cancel a ladder run.
- The adding step was tested on the build machine with the script text taken out of the YAML file and the saved outputs of 2 real parts (`PARTS=2`, `MATCHES=4`): exit code 1 and the table for a rate below 55 %; exit code 0 with a lower limit and at exactly 55.0 % (11 of 20); exit code 1 for a missing file, for a failed match, for a part that failed and for no artifact at all.
- Not verified: no run on GitHub. `actions/download-artifact@v8` is the newest tag (checked with `git ls-remote`) beside `upload-artifact@v7` of `ci.yml`. The YAML of both files parses.

**Tests**

- `packages/tichu_bots/test/search_bot_test.dart` (new, 22 tests): 8 recorded matches of search bots with 2 deals (against the heuristic bot in both seatings, and 4 search bots). Every answer is legal; before the first play the answer is the one of the heuristic bot; one legal move comes with no playout; the report of a search holds each candidate with its mean and the answer is the first best mean; with one other seat in play the deal is sure, and each mean is the real result of the round after that move (the test plays the real game state itself); a deal fits the view (card counts, own hand, no played card, the cards of the real hands, exchange cards, Mah Jong); 2 bots with the same seed give the same move, also after other requests; fixed numbers for the means of one request guard the mix of the random numbers against a change from run to run. Single positions: an endgame that the heuristic bot loses and the search bot wins, a bomb out of turn, the gift of a Dragon trick, the Tichu call.
- `packages/tichu_bots/test/support.dart` (new): `record`, `viewOf`, `situationOf` and their helpers moved out of `heuristic_bot_test.dart` with no change of behaviour. `record` can now record the bots of another id, give a playout count and keep the game state of each request.
- `packages/tichu_bots/test/bot_spec_test.dart`: the playout count in the value and in the JSON form; the JSON text of before this story. The list of bot ids is now `random, heuristic, search` (also one line of `heuristic_bot_test.dart`).
- `packages/tichu_table/test/simulation_test.dart`: `search:10` 2 times, the specifications of the seats, the bad values, the usage text, matches with search bots with 0 failed matches. The suite of the package takes 48 s on the build machine.

**Open points and risks**

- The ladder run on GitHub has not run. OKR-2 over 1,000 matches is not shown before that run is green.
- The table stops waiting for a bot after 10 s of real time, also in simulation. A search move that takes longer would be a bot fault and a failed match, and the output of a run would then depend on the machine. With 80 deals the longest measured move is 0.8 to 1.4 s on the build machine, and 16 candidates bound it.
- `SearchBot.defaultPlayouts` is 80. That is too slow for a phone at the first lead of a round (about 1 s on the build machine). No app code seats the search bot today; story 4 replaces the default with the time budget.
- The deal uses no hint from the calls and the passes of the other seats. The heuristic bot makes 74 % of its Tichu calls against the search bot (the tuning run with 80 deals), against 68 % among heuristic bots: the search bot defends less well against a call. The one try (strong cards to a seat that has called) showed no clear gain.
- The temporary scripts (tuning runs, fidelity of the playout, count of candidates, longest move, search for the endgame of the test) are deleted. Their outputs are under `/tmp/tichu` on the build machine and not in the repository.

**After the review (main session, 2026-12-22)**

- 2 changes to the search, each with a failing test first: the other seats that hold 14 cards call Tichu on the deal before a candidate is played (`SearchBot.rootOf`), and plays are one candidate only when they differ in their suits only (2 full houses with the same triple are 2 candidates now).
- `SearchBot.playOut` is public for the tests. A new test compares a playout from the real game state with the round as the table plays it, for every request in play of the 8 recorded matches (more than 1,500 requests).
- 200 matches `--team-a search:80 --team-b heuristic` (the same 4 parts) with the code after the review: `finished 50, failed 0` in each part; wins 37, 37, 36, 40 = 150 of 200, 75.0 %. Before the review: 151 of 200. The difference is far inside the noise of 200 matches (about 3 points).
- Before the changes the main session ran the same 4 parts again until they were stopped after 180 matches: all 180 match lines were the same as the lines of the implementer's run.
- The gate run of story 1 after the review: the same 1,002 lines as at the baseline. `search:10` against `heuristic`, 4 matches, 2 times: the same text. Crash gate: `finished 20, failed 0` in 35 s. 20 matches of 4 search bots (`search:8`): `finished 20, failed 0`.
- Tests after the review: `tichu_bots` 83, `tichu_table` 127, `app` 189, all pass.

**On GitHub (commit ddcf603, 2026-12-22)**

- CI of the pull request: `packages` (with the new step "The search bot finishes its matches"), `app` and `android` passed; `ios` was skipped as planned.
- OKR-2, ladder run 51153935640, started with the label `ladder` on pull request 8: all 20 parts and the summary passed. Heuristic against random: 1,000 matches, 1,000 wins, 0 failed, 100.0 %. `search:80` against heuristic: 1,000 matches, 736 wins, 264 losses, 0 failed, 73.6 % (Passable 55 %, Good 65 %, Excellent 75 %). A part took 8 to 15 minutes; the whole run about 17 minutes.

## Plan Change Log

- 2026-12-22, after the review: readings of 2 rows of the frozen matrix, taken over as built. The main session wrote the matrix and decides this under Q's "continue"; Q sees it in the pull request.
  - "One legal move" and "2 or more legal moves" count the moves besides a Tichu call. A Tichu call is a candidate of a search only when the heuristic bot wants it. Measured reason: with the call as a candidate of every search the bot called 308 times in 48 matches and made 47 % of its calls; a mean over few deals overrates a call.
  - A request that needs no answer is searched only when the seat holds a bomb for the trick of an opponent. Else the bot answers as the heuristic bot.
  - The gift of a Dragon trick is searched too, although the row "Search" names the phase `playing` only.

## Review Triage Log

Quick lens, one reviewer with no context, on the diff from the baseline. The reviewer found no breach of the Always and Never block.

| # | Finding | Verdict | Route | What happened |
| --- | --- | --- | --- | --- |
| 1 | No run on GitHub yet: the crash gate step, the ladder workflow and the 1,000 matches of OKR-2 | high | patch | Not a code change. The CI run of the pull request runs the crash gate; the label `ladder` on the pull request starts one ladder run. The story is not done before that run is green. |
| 2 | The code reads 2 rows of the frozen matrix in its own way (Tichu calls, requests that need no answer, Dragon gift) | medium | bad_plan | The readings stay; they are in the Plan Change Log with the measured reason. |
| 3 | The test of the recorded matches did not show that the Dragon gift, a bomb out of turn, an open wish and answers to the longer combinations occur | high | patch | The list of the test now names them. All of them occur in the 8 recorded matches. |
| 4 | Only a test for 2 seats in play guarded that a playout equals the round at the table; the check over 21,828 moves was a deleted script | high | patch | `playOut` is public, and a test compares it with the table order for every request in play of the recorded matches. |
| 5 | The other seats called Tichu in a playout only after the candidate, so a first lead of 5 or more cards switched their calls off | medium | patch | Test first (red: no call in the root state). The other seats with 14 cards now call on the deal before a candidate is played. Win rate after the change: see the notes. |
| 6 | `_representatives` put plays with different ranks into one candidate (full houses with the same triple, the place of the Phoenix), against its comment | medium | patch | Test first (red: the full house with the Kings was no candidate). The key is the type and the ranks of the cards. |
| 7 | The failure lines of the ladder summary stood right under the table and would show as table rows | low | patch | An empty line after the table and after the first failure line. |
| 8 | The table stops waiting for a bot after 10 s of real time, also in simulation: a stalled machine can fail a match of the ladder | low | defer | No change now. The longest measured move is 0.8 to 1.4 s; a failed match shows in the summary and fails the run, so it cannot pass unseen. Entry in `deferred-work.md` for story 4, which gives the search a time budget. |

## Design Notes

These notes are a starting point. The implementer owns the design; where the built design differs, say so in the Implementation Notes.

- Deal: the unseen cards are the 56 cards less the own hand, less every card in the open trick and the finished tricks. A card that the bot gave in the exchange and that was not played is in the hand of the seat that got it. Deal the rest at random so that each seat has its card count.
- Candidates: the move of the heuristic bot is always a candidate. Add a bounded number of other legal moves (a pass, the lowest plays of each kind, a bomb), not all of them: a lead can have hundreds of legal plays.
- Playout: build a `GameState` from the view and a deal, `apply` the candidate, then let `HeuristicBot.choose` play every seat until the round ends. Use the same deals for all candidates of a request, so that luck of the deal cancels out.
- Result of a playout: the round score of the own team less the round score of the other team, calls included. Near the end of a match the chance to win the match counts more than points; try it only if it pays.
- Random numbers: seed them from the seed of the specification and the content of the view (hand, plays, counts), with a mix that is stable from run to run. `Object.hash` is not specified as stable. A random generator that lives across requests would break E02-REQ-13.
- Meaning of the playout count: define it once (for example the number of deals for each request) and write the definition into the doc of `BotSpec.playouts` and the usage text. Story 4 replaces the count with a loop that runs until the time is up, so keep the loop "for each deal: play each candidate".
- Cost: a playout of a whole round with 4 heuristic players takes about 1.5 ms on the build machine (18 ms for a match of about 12 rounds). Measure before tuning. Tune with short runs (`--target 300`, few matches) and confirm with the 200 matches of the acceptance criterion. The build machine has 4 cores: run parts side by side as separate processes with different seeds.
- Ladder workflow: triggers `workflow_dispatch` and `pull_request` of type `labeled` with the label `ladder`. One matrix job for each part (`--seed` 1, 51, 101, ... with `--matches 100` covers 50 seeds each), each part writes its output as an artifact; a last job adds up the win lines, writes a table to the job summary and fails below 55 %. Pin the same Flutter version and setup steps as `ci.yml`. The adding step is shell text in the workflow: keep it short and test it locally on saved output files of 2 parts.
- If the search bot does not reach 58 % against the heuristic bot with a count that keeps a ladder part under 45 minutes: do not weaken a check. Report the best rate, the count and what was tried in the Implementation Notes, and stop.

## Verification

Environment: run `export PATH=/opt/flutter-sdk/flutter/bin:$PATH` in every shell call; resolve with `flutter pub get` at the repository root (plain `dart pub get` fails). Do not commit and do not push. Stage nothing with `git add .` or `git add -A`. Never run `git fetch --depth`. Long runs: a foreground command ends after 10 minutes at most, so start long simulation runs in the background and write their output to files under `/tmp`.

- `dart format --output=none --set-exit-if-changed packages app/lib app/test` -- 0 changed
- `dart analyze --fatal-infos` in each of `packages/tichu_engine`, `packages/tichu_bots`, `packages/tichu_table` -- no issues
- `dart test` in `packages/tichu_bots` and `packages/tichu_table` -- all pass (`packages/tichu_engine` only if a file of it changed)
- `flutter analyze` and `flutter test` in `app` -- no issues, all pass
- In `packages/tichu_table`: `dart run tichu_table:simulate --matches 1000 --seed 1 --team-a heuristic --team-b random --min-win-rate 55` -- `finished 1000, failed 0`, `team A (heuristic) won 1000`, exit code 0
- In `packages/tichu_table`: `dart run tichu_table:simulate --matches 4 --seed 1 --team-a search:10 --team-b heuristic` twice -- the same text
- In `packages/tichu_table`: 200 matches `--team-a search:<N> --team-b heuristic` (in parts, in the background) -- 0 failed, win rate 58.0 % or more
- In `packages/tichu_table`: `dart run tichu_table:simulate --matches 20 --seed 1 --team-a search:<n> --team-b search:<n>` -- `finished 20, failed 0`

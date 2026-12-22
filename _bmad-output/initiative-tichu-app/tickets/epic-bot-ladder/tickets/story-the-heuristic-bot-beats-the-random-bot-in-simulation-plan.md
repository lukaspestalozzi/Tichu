---
title: 'The heuristic bot beats the random bot in simulation'
type: feature
ticket: '1'
created: '2026-12-22'
status: built
baseline_revision: 'd077d05ec5cf642fa6410d87be208a9eab74f9ca'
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
  - _bmad-output/initiative-tichu-app/tickets/epic-bot-ladder/epic-bot-ladder.md
  - _bmad-output/initiative-tichu-app/tickets/epic-rules-engine-and-solo-match/tickets/story-four-random-bots-finish-1000-matches-with-no-crash-plan.md
---

<frozen-after-approval reason="human-owned intent — do not modify unless human renegotiates">

## Intent

**Traces:** E02-REQ-01 to E02-REQ-06, OKR-2, INV-1, INV-2, INV-5, INV-6, AD-3, AD-4, AD-7

**Problem:** The only bot plays random legal moves. The simulation runner seats 4 random bots and cannot compare 2 bots. A bot can call Tichu before the exchange only by luck of its seat.

**Approach:** Add a heuristic bot (bot id `heuristic`, level 1) to `tichu_bots`. Let the simulation runner seat one bot for each team, play each match seed 2 times with swapped seats, and print the wins and the win rate. Let the table ask every bot for a Tichu call before any seat gives its exchange cards. Add a CI step that fails below a win rate of 55 %.

## Boundaries & Constraints

**Always:** INV-1: the table checks each bot move with the rules engine; the heuristic bot proposes only moves of `legalMovesInView`. INV-2, AD-7: the bot reads the seat view of its request and nothing else. AD-3: the bot takes all randomness from the seed of its bot specification and reads no clock; the output of a simulation run holds no time, and the same arguments give the same output. INV-5: no package imports Flutter or a plugin. INV-6: the time limit and the fallback move of the table stay.

**Never:** No search and no playout (story 3). No change to the app code and to its texts (story 2); app tests change only where the new call request of the table changes a result. No change to the rules engine. No change to the JSON form of `BotSpec` or of the table snapshot: a saved match stays readable. No new package dependency.

## I/O & Edge-Case Matrix

| ID | Scenario | Input / State | Expected Output / Behavior | Error Handling |
|----|----------|--------------|---------------------------|----------------|
| E02-REQ-01 | Line-up | `simulate --matches 20 --seed 7 --team-a heuristic --team-b random` | 20 matches; both seats of a team have the bot of that team | An unknown bot id: a message, the usage text, exit code 64 |
| E02-REQ-01 | One team option only | `--team-a heuristic` | The other team has the random bot | none |
| E02-REQ-01 | No team option | `simulate --matches 20 --seed 7` | 4 random bots, one match for each seed, the same lines as before this story in the same format, no line about wins | none |
| E02-REQ-02 | Seat swap | `--matches 20` with a team option | 10 match seeds; each seed once with team A in seats 0 and 2 and once in seats 1 and 3; each match line says where team A sits | An odd number of matches: a message and exit code 64 |
| E02-REQ-03 | Win rate | The end of a run with a team option | After `finished N, failed M`: one line with the bot and the wins of each team and the win rate of team A in percent with 1 decimal place | A failed match counts for no team |
| E02-REQ-03, AD-3 | Repeatable | The same command twice | The same text line for line | none |
| E02-REQ-04 | Heuristic bot, legal | A request in each phase and situation: Grand Tichu, exchange, lead, answer to each combination type, open wish, Dragon gift, optional Tichu call, optional bomb, "next round" | A move of `legalMovesInView(view)`; null only when `mustAct` is false | none |
| E02-REQ-04, AD-3 | Heuristic bot, repeatable | 2 heuristic bots with the same seed and the same requests | The same answers | none |
| E02-REQ-04, INV-1 | No fault | 200 matches of 4 heuristic bots; 200 matches heuristic against random | 0 failed matches, 0 bot faults | none |
| E02-REQ-05 | Call before the exchange | The exchange starts and no seat has given cards | The table asks each bot seat one time with `mustAct` false before it asks any seat for exchange cards; a `CallTichu` answer is applied | Any other move as answer: bot fault, no move |
| E02-REQ-05 | With a human | A table with one human seat that has not given its cards; a test bot that answers the call request with `CallTichu` | The call is in the game state before the human gives cards | none |
| E02-REQ-06, OKR-2 | Gate | `--min-win-rate 55` with a team option | Exit code 0 when the win rate of team A is 55.0 or more and no match failed; else a message and exit code 1 | `--min-win-rate` with no team option: a message and exit code 64 |
| E02-REQ-06, OKR-2 | CI | A push that changes a package | A CI step runs 1,000 matches heuristic against random with `--min-win-rate 55` | none |

</frozen-after-approval>

## Code Map

- `packages/tichu_bots/lib/src/bot.dart` -- `BotSpec(botId, level, seed, information)`, `BotRequest(view, mustAct, budget)`, `Bot.chooseMove`. The doc of `mustAct` gets the call request of the exchange.
- `packages/tichu_bots/lib/src/random_bot.dart` -- on a request with `mustAct` false it picks 1 time in 4 any legal move. In the exchange that can be exchange cards: it must answer the call request with a call or null.
- `packages/tichu_bots/lib/src/create_bot.dart` -- `createBot` switch on the bot id; add `heuristic`.
- `packages/tichu_bots/lib/tichu_bots.dart` -- exports.
- `packages/tichu_engine/lib/src/engine.dart` -- `legalMovesInView(view)` (the exchange lists 2,184 moves: do not copy or scan the list for each request), `fallbackMove`. Line 115 to 154: when `CallTichu` is legal (`exchangeStarted`). Do not change this file.
- `packages/tichu_engine/lib/src/combination.dart` -- `classify`, `combinationsIn`, `Combination`; read before writing own hand analysis.
- `packages/tichu_engine/lib/src/seat_view.dart` -- what a bot may know: own hand, card counts, calls, open trick, passes, wish, finished tricks, won points, totals.
- `packages/tichu_table/lib/src/table.dart` -- `_step` near line 379: (1) optional moves of the bots, (2) `holdBots` and the requests to the seats that must act; `_handleBotAnswer` near line 445 (fault and fallback).
- `packages/tichu_table/lib/src/simulation.dart` -- `simulate`, `simulationUsage`, `_Options.parse` (whole numbers only today), match loop with `BotSpec(botId: RandomBot.id, seed: matchSeed * 4 + seat)`.
- `packages/tichu_table/test/` -- `simulation_test.dart`, `table_test.dart`, `helpers.dart` (fake bots and drivers).
- `app/test/` -- tests that run a real table with random bots (`solo_match_test.dart`, `saved_match_test.dart`); they can depend on the order of bot requests.
- `.github/workflows/ci.yml` -- job `packages`, step "Simulate 1,000 matches" (stays); add the gate step after it.
- `_bmad-output/initiative-tichu-app/deferred-work.md` -- the entry "a bot cannot call Tichu before the exchange": add a `resolved:` line.

## Tasks & Acceptance

**Execution:**
- [x] `packages/tichu_table/lib/src/table.dart` -- call request before the exchange for every bot seat, at tables with and with no human; tests in `table_test.dart` -- E02-REQ-05
- [x] `packages/tichu_bots/lib/src/random_bot.dart`, `bot.dart` -- the random bot answers the call request with a call or null; doc of `mustAct` -- E02-REQ-05
- [x] `packages/tichu_bots/lib/src/heuristic_bot.dart`, `create_bot.dart`, exports -- the heuristic bot; tests in `packages/tichu_bots/test/heuristic_bot_test.dart` -- E02-REQ-04
- [x] `packages/tichu_table/lib/src/simulation.dart` -- options `--team-a`, `--team-b`, `--min-win-rate`; seat swap; win line; usage text; tests in `simulation_test.dart` -- E02-REQ-01, 02, 03, 06
- [x] `.github/workflows/ci.yml` -- gate step -- E02-REQ-06
- [x] `app/test/` -- adapt only the expectations that the call request changes; say each one in the Implementation Notes
- [x] `deferred-work.md` -- `resolved:` line; this plan -- Implementation Notes with the measured numbers

**Acceptance Criteria:**
- OKR-2: WHEN `dart run tichu_table:simulate --matches 1000 --seed 1 --team-a heuristic --team-b random` runs, the runner shall print `finished 1000, failed 0` and a win rate of team A of 75.0 % or more.
- OKR-1: WHEN `dart run tichu_table:simulate --matches 1000 --seed 1` runs, the runner shall print `finished 1000, failed 0`.
- WHEN 200 matches of 4 heuristic bots run, the runner shall report 0 failed matches.
- The heuristic bot shall need less than 1 ms for a move on average over a simulated match on the build machine; the Implementation Notes give the measured number.
- The 1,000 matches of the gate step shall take less than 3 minutes on the build machine; the Implementation Notes give the measured time.

## Implementation Notes

All commands of the Verification section ran on the build machine with the final code on 2026-12-22. Nothing is committed and nothing is pushed, so the new CI step has not run on GitHub.

**Measured numbers (build machine)**

- OKR-2: `simulate --matches 1000 --seed 1 --team-a heuristic --team-b random --min-win-rate 55`: `finished 1000, failed 0`, `team A (heuristic) won 1000, team B (random) won 0, win rate of team A: 100.0 %`, exit code 0. The run takes 9.1 s (limit: 3 minutes). A second run gives the same text byte for byte.
- OKR-1: `simulate --matches 1000 --seed 1`: `finished 1000, failed 0`, exit code 0, 39.1 s.
- `simulate --matches 200 --seed 1 --team-a heuristic --team-b heuristic`: `finished 200, failed 0`, 100:100, 50.0 %, 3.6 s. The heuristic bot draws no random number, so the 2 matches of a seed with swapped seats are the same match and the rate is always 50.0 %.
- Time of the heuristic bot, measured with a temporary script around `HeuristicBot.choose` (not in the repository): 1,000 matches of 4 heuristic bots: 1,131,206 requests, 867,108 of them must-act; 3.8 µs for a request, 5.0 µs for a move (all bot time divided by the must-act moves); the longest single request 6.1 ms (the first calls before the JIT is warm). Against the random bot: 4.0 µs for a request, 5.3 µs for a move. Limit: 1 ms.
- Calls in 1,000 matches of 4 heuristic bots (11,780 rounds): 0.106 Tichu calls for each team and round, 68.4 % made; 0.083 Grand Tichu calls for each team and round, 68.3 % made. Against the random bot the heuristic bot makes 96.1 % of its Tichu calls and 94.4 % of its Grand Tichu calls.
- Tests: `tichu_engine` 253, `tichu_bots` 51, `tichu_table` 111, `app` 189, all pass. `dart format`: 0 changed. `dart analyze --fatal-infos` in the 3 packages and `flutter analyze`: no issues.

**Call request of the table (E02-REQ-05)**

- `Table._step`, step (1): while the phase is `exchange` and no seat has given cards, each bot seat with no call gets one request with `mustAct` false, in seat order, one open request at a time. The table keeps the seats that have answered in `_callAnswered` for the round `_callRound`. An answer or a timeout ends the call request of the seat. A request that an interrupt (stop, new driver) ended is asked again.
- The table takes `CallTichu` or null. Another move is a bot fault of the kind `illegalMove` with no move played. The fault holds the reject reason of the engine when the engine also rejects the move. For exchange cards the engine has no reason (it would accept them), so `BotFault.reason` is null there and the fault text says `no Tichu call`. This is the one case where `reason` is null with a move.
- A seat that called Grand Tichu or Tichu gets no call request. After the first exchange cards there is no call request (the engine allows no call then).
- The set of asked seats is not in the table snapshot (the JSON form did not change). A match that is resumed in an exchange where no seat has given cards asks its bots one more time. That changes no rule: a bot answers with a call or null.
- `BotRequest` has no new field: phase `exchange` with `mustAct` false is the call request.

**Random bot**

- On a request with `mustAct` false in the exchange it answers with `CallTichu` 1 time in 80 (the old draw of 1 in 4, then 1 in 20) when the call is legal, else null. It gives no exchange cards there. New constant `RandomBot.level`.
- The requests have a new order, so the matches of a seed differ from the ones before this story (first line now `match 0 seed 1: 810:1090 in 15 rounds`). The format with no team option is the same.

**Heuristic bot (E02-REQ-04)**

- `packages/tichu_bots/lib/src/heuristic_bot.dart`: `HeuristicBot`, id `heuristic`, level 1. The answer is a pure function of the seat view: no state between requests, no clock, no random number. The seed of the bot specification is not used. `chooseMove` wraps the synchronous `choose(BotRequest)`, which story 3 can call in a playout.
- Model: the hand without its bombs is split into groups (single, pair, triple, full house, straight, pair run). Each group costs `1.1 − 2 · strength`; the strength is the chance that no other seat beats the group, from the cards that the bot has not seen. A bomb is worth 1.6, the Dog costs 0.6. The cost of a hand is the cheapest split. An answer is the play with the lowest cost of the rest of the hand, less the chance of the play to win the trick times the worth of the trick; the bot passes when no play is better than the hand as it is.
- Grand Tichu: Dragon 3, Phoenix 2.5, Ace 1.5, King 0.5, four of a kind +3; call from 5.5. Tichu: no call when the partner has called, when a seat has finished or when another seat has fewer than 10 cards; else a call when the cost of the hand is at most −0.4, or at most −1.2 at the call request before the exchange and after the call of an opponent.
- Exchange: built directly from the hand, no scan of the 2,184 legal moves. The 2 cards that the hand misses least go to the opponents (a bomb stays whole; the Dog stays when the partner has called). The partner gets the Dragon or the Phoenix when it has called; the weakest card when the own hand is near a Tichu call or has called; else the highest card that is alone in its rank.
- Lead: when the hand goes out with one play, the bot plays it. Else the Dog first while the partner plays, then the groups that lose, the lowest first; no low single when an opponent has one card left. When at most one group that loses is left, the groups that win come first and a bomb last. The Mah Jong comes with a wish for the highest rank that the bot does not hold (the lowest such rank when the partner has called). While the call of the partner is open, the bot does not finish before the partner.
- Answer: the play with the best score, which is most often the lowest play that wins. A pass on the trick of the partner, except to finish. A trick is worth more when an opponent has 3 cards or fewer, when the seat that holds the trick has called, and with its points. Bomb: only when no other play is good, and never broken for another play; on a trick with 20 points or more, against an opponent that holds the trick with 1 or 2 cards, against an opponent that has called and has 7 cards or fewer, or when the rest of the hand is one play.
- Open wish: when the engine binds the seat to the wish, the bot chooses among `legalMovesInView`. Dragon gift: to the opponent with more hand cards; at a tie to the one with no call.
- Legality: the candidates are built at rank level and checked with `classify` and `beats` of the engine. `heuristic_bot_test.dart` records 100 matches (20 seeds of 4 heuristic bots, 40 seeds with 2 seatings against the random bot) and compares each answer with `legalMovesInView`. It checks that each situation of the matrix occurs.
- Tuning: the limits come from comparisons of 3,000 matches each between 2 settings of the same bot (temporary script, not in the repository). Grand Tichu limit 5.5 against 6: 51.2 %; 5 against 5.5: 51.2 %; Tichu limit ±0.6 and ±1.2: inside the noise. The effects are small; 5.5 is a careful value and no optimum.
- New in the public interface of `tichu_bots`: `HeuristicBot`, `botLevels` (bot id to level), `RandomBot.level`.

**Simulation runner (E02-REQ-01, 02, 03, 06)**

- As in the Design Notes. `_TeamBot` is the one place that reads the value of `--team-a` and `--team-b`.
- A failed match line with a team option: `failed seed N (A in 0+2): ...`. With no finished match the win rate is `0.0 %`.
- Gate: `gate failed: N failed matches` or `gate failed: the win rate of team A is below 55 %`, exit code 1. `--min-win-rate` takes a number from 0 to 100, also with a decimal point.
- Exit code 64 with a message and the usage text: an unknown bot id, an odd number of matches with a team option, `--min-win-rate` with no team option.
- The usage text names the bot ids in a constant. A test checks that it names each id of `botLevels`.

**CI**

- `.github/workflows/ci.yml`, job `packages`: the step "The heuristic bot beats the random bot" after "Simulate 1,000 matches". The YAML parses; the step has not run on GitHub.

**Tests that changed because of the call request**

- `packages/tichu_table/test/table_test.dart`, E01-REQ-20: a request with `mustAct` false to a seat that must act is now allowed when it is the call request.
- `packages/tichu_table/test/local_game_session_test.dart`, bot pace: the match of seed 12 now has 48 paced bot moves; the lower limit went from 50 to 40.
- `app/test/solo_match_test.dart` (the match of seed 26 is another match now): the 3 received cards are `Phx Ks As` (before `9p 2j 5p`), and with them the hand after the exchange and the marked cards; the third bot of the first trick plays (`Mah 5j Kj`) and does not pass, so the checks of `passed-seat-3` became checks of the plays of the seats 1, 2 and 3; the `passed` labels are now checked in the 3 passes after the Dragon; the won cards of seat 3 are `Mah 5j Kj Dra`; the taps of the illegal play are `5s`, `7s`.
- `app/test/saved_match_test.dart` (the same match): the saved trick has 3 plays and no pass; after the resume `passed-seat-3` is absent; the `passed` label is checked for seat 1 after the Dragon play.
- No file under `app/lib` changed.

## Plan Change Log

- 2026-12-22, after the review: the check "200 matches of 4 heuristic bots" now runs 400 matches. The heuristic bot draws no random number, so the 2 matches of a seed are the same match when all 4 seats hold it; 200 runs were only 100 different matches. The frozen block is unchanged.

## Review Triage Log

Quick lens, one reviewer with no context, on the diff from the baseline. The reviewer found no illegal-move path, no fault in the call request of the table and no broken "Never" boundary.

| # | Finding | Verdict | Route | What happened |
| --- | --- | --- | --- | --- |
| 1 | The check with 4 heuristic bots covers 100 different matches, not 200 | high | patch | The test and the Verification command run 400 matches (200 seeds). See the Plan Change Log. |
| 2 | The CI gate (E02-REQ-06, OKR-2) has no CI evidence yet | high | patch | Not a code change: the step runs for the first time in the CI run of the pull request. The story is not done before that run is green. |
| 3 | Exchange: a hand with fewer than 2 loose cards could give the partner's card (the Dragon) to an opponent | high | patch | Test first (red: the partner got `3j`). The opponents' cards and the partner's card are now kept apart, so the fill-up cannot shift them. |
| 4 | An open wish made the bot finish before a partner whose call is open | high | patch | Test first (red: pair of 9 instead of one 9). The play that ends the hand is now the last choice while the call of the partner is open; it is still played when it is the only play that fulfils the wish. |
| 5 | The lead of a hand that is one bomb breaks the bomb while the partner's call is open; the comments say "never"; one unreachable line | medium | patch | The behaviour stays: the other choice is to finish before the partner, which costs the team the call. The comments now name the exception, and the unreachable Dog line is gone. |
| 6 | The win line rounds to one decimal, the gate compares exactly: 1,099 of 2,000 would print 55.0 % and fail | low | rejected | The exact comparison is the right gate. The 2 lines can only differ when the match count is no multiple of 1,000; the CI run uses 1,000. |
| 7 | The resume test of E01-REQ-38 no longer showed a restored pass | high | patch | The test now stops and continues a second time, at state version 13 with the pass of seat 1 in the open trick, and checks the view, the trick and the label "passed". |
| 8 | The OKR-3 row of the epic still named a human partner | medium | patch | The row now says what Q decided on 2026-12-22: the strongest bot as partner; the measure with a human partner waits for E03. |
| 9 | 3 comments did not match the code (Grand Tichu, `illegalMove`, `exitFailed`) | low | patch | The 3 comments are corrected. |

## Design Notes

- The 75 % of the acceptance criteria is the Excellent band of OKR-2 against random play. Hand-written rules should pass it by far. If they do not, stop and report the rate and the reason; do not lower the number.
- Call request: at the start of the exchange (no seat has given cards) the table asks each bot seat one time for a call, in seat order, with `mustAct` false. Only then does it ask for exchange cards. The table accepts `CallTichu` or null as the answer; another move is a bot fault with no move, as for every optional request. Keep one open bot request at a time, as today, so that a match repeats. The request needs no new field in `BotRequest`: phase `exchange` with `mustAct` false says it. A bot that called Grand Tichu or Tichu has no call request.
- The call request changes the order of bot requests, so the random bot draws other numbers and the simulated matches of a seed differ from the ones before this story. That is accepted. The format of the output with no team option stays.
- Heuristic bot, a floor and not a design: the rules need the bot to act well enough in every phase.
  - Grand Tichu and Tichu: call from the strength of the hand (high cards, Dragon, Phoenix, bombs, few single low cards). Call rarely: a failed call costs 100 or 200 points.
  - Exchange: the weakest card to each opponent, a strong card to the partner; do not break a bomb. Build the 3 cards directly; do not scan the 2,184 legal exchange moves.
  - Lead: play out low combinations first; keep the Dragon, the Phoenix, Aces and bombs for the end; lead the Dog to a partner that called; play the Mah Jong early and wish a rank that fits.
  - Answer: the lowest play that wins; pass when the partner holds the trick, except to finish; play a high card when an opponent is close to finishing.
  - Bomb: on a trick with many points or against an opponent that is about to finish, and on a Tichu of an opponent.
  - Wish: fulfil it when the engine demands it (the legal moves then hold only plays with the wished rank).
  - Dragon gift: to the opponent that is less dangerous (more hand cards).
  - Finish: when the hand can go out with the next play, do it.
- The bot finds its candidate plays from its hand (`combinationsIn` or own code) and checks them against the open trick. The legal moves of the engine are the authority: a test compares the answers with `legalMovesInView` over many simulated states.
- The search bot of story 3 uses this bot as the player of each playout. So `chooseMove` must be cheap and must not keep state between requests that the seat view does not hold.
- Simulation, with a team option: match `i` uses the match seed `seed + i ~/ 2`; in match `2k` team A sits in seats 0 and 2, in match `2k + 1` in seats 1 and 3. The bot of seat `s` keeps the seed `matchSeed * 4 + s`. A match line names the seats of team A, for example `match 3 seed 2 (A in 1+3): 1040:860 in 17 rounds`. The win line, for example: `team A (heuristic) won 912, team B (random) won 88, win rate of team A: 91.2 %`. The win rate counts finished matches only. With no team option nothing of this applies.
- `--team-a` and `--team-b` take a bot id. Story 3 will add a playout count to the value; keep the parsing of the value in one place.

## Verification

Environment: run `export PATH=/opt/flutter-sdk/flutter/bin:$PATH` in every shell call; resolve with `flutter pub get` at the repository root (plain `dart pub get` fails). Do not commit and do not push.

- `dart format --output=none --set-exit-if-changed packages app/lib app/test` -- 0 changed
- `dart analyze --fatal-infos` in each of `packages/tichu_engine`, `packages/tichu_bots`, `packages/tichu_table` -- no issues
- `dart test` in each of the 3 packages -- all pass
- `flutter analyze` and `flutter test` in `app` -- no issues, all pass
- In `packages/tichu_table`: `dart run tichu_table:simulate --matches 1000 --seed 1` -- `finished 1000, failed 0`
- In `packages/tichu_table`: `dart run tichu_table:simulate --matches 1000 --seed 1 --team-a heuristic --team-b random --min-win-rate 55` -- `finished 1000, failed 0`, win rate 75.0 % or more, exit code 0
- In `packages/tichu_table`: `dart run tichu_table:simulate --matches 400 --seed 1 --team-a heuristic --team-b heuristic` -- `finished 400, failed 0` (200 different matches, each one 2 times)

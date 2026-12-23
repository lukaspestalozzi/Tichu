---
title: 'The search bots play on the phone within their time budget'
type: feature
ticket: '4'
created: '2026-12-23'
status: built
baseline_revision: '6d07f8232e16ee6e97c5dcd8ebceb1fda80c5d0f'
route: full
route_source: auto
risk: medium
review: quick
review_source: pinned
lenses_ran: [quick]
review_loop_iteration: 0
context:
  - _bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md
  - _bmad-output/initiative-tichu-app/tickets/epic-bot-ladder/epic-bot-ladder.md
  - _bmad-output/initiative-tichu-app/tickets/epic-bot-ladder/tickets/story-the-search-bots-play-on-the-phone-within-their-time-budget.md
---

<frozen-after-approval reason="human-owned intent — do not modify unless human renegotiates">

## Intent

**Traces:** E02-REQ-15, E02-REQ-16, E02-REQ-17, OKR-3, OKR-4, INV-2, INV-6, AD-3, AD-6, AD-7, AD-8

**Problem:** The search bot exists in simulation only. There it plays a fixed number of deals for each request and reads no clock, and it runs in the thread of its caller. On the phone a search of a second or more in the user-interface thread would freeze the screen, the app offers no search level, and nobody knows how many deals a phone reaches in a second.

**Approach:** A search bot whose bot specification holds no playout count deals until its time budget is nearly used, or until 200 deals. The budget is a new optional value of the bot specification, so the 2 search levels are one bot with 2 budgets: "Search" with 1 s and "Search, strong" with 4 s. The app offers both on the level screen, builds its search bots so that each search runs in another isolate, for a new match and for a saved match that goes on, and passes the whole bot specification of a level to the session. The bot report gets one more row: the fewest deals that each search bot played out for one move.

Q said "merge and continue" on 2026-12-23 and is away. The budgets (1 s, 4 s), the limit of 200 deals and the new row of the bot report are assumptions of the builder; Q tunes them after the first matches on the phone. The level screen with 4 cards is mock-up 5, which Q approved: `/mnt/project-files/tichu/story-2-2/5-v2-each-seat-its-level-4-levels-de.png`.

## Boundaries & Constraints

**Always:** AD-3: with a playout count the search bot reads no clock and gives the same move for the same seat view and seed as at the baseline revision; the simulation runner and the CI workflows give every search bot a count. AD-7: a bot gets its seat view and its budget, nothing else; a bot is built from its bot specification alone, also in another isolate. AD-6: the screens talk to the game session only; the deal count reaches the bot report through the game session. AD-8: a new value in a JSON form is optional, so every saved match of today still reads; no new schema version. INV-6: the time limit of the table (10 s) and its fallback move stay. INV-2: the cards of the 2 search levels say what the bots see, as the other cards do. Every text is in the English and the German ARB file (Swiss spelling, no "ß"). One `shall` requirement, one test at least. Match the style of the code around a change.

**Never:** No change to the choices of the search bot with a playout count, to the heuristic bot, to the random bot or to the rules engine. No search in the user-interface thread of the app, also not after "Continue". No trained model. No settings screen and no storage of the chosen levels (E04). No new package dependency. No change to the output of `simulate` for the runs of the Verification section. No isolate in `tichu_engine`, `tichu_bots` or `tichu_table`: where a bot runs is the business of `app` (spine, "bot execution in `app`").

## I/O & Edge-Case Matrix

| ID | Scenario | Input / State | Expected Output / Behavior | Error Handling |
|----|----------|--------------|---------------------------|----------------|
| E02-REQ-15 | Budget in the specification | A bot specification with a budget of 1 s | The JSON form holds the budget in whole milliseconds; a form with no budget reads as "no budget"; equality, hash code and text include it | A budget below 1 ms, or one that is no whole number, is malformed: `FormatException` |
| E02-REQ-15 | Search by time | A search bot with no playout count, a budget of 100 ms, and a test clock that moves 10 ms with each deal | The bot plays more than 1 deal and fewer than 10, stops before the clock passes the budget, and gives a legal move | The first deal alone is longer than the budget: the bot gives its move after that one deal |
| E02-REQ-15 | Budget of the request | The specification holds a budget of 4 s and the request one of 1 s, or the specification holds none | The bot uses the shorter one; with none in the specification the budget of the request | none |
| E02-REQ-15 | Deal limit | A search by time with a clock that never moves | The bot stops at 200 deals | none |
| E02-REQ-13 | Search by count | A bot specification with a playout count, with or without a budget | The same moves as at the baseline revision; the bot reads no clock | none |
| E02-REQ-13 | Simulation | `--team-a search` with no count | The runner gives the bot the count 80, as before: the run prints the same lines as at the baseline | none |
| E02-REQ-16 | Levels of the app | The level screen | 4 cards: "Random", "Rules", "Search" ("... Up to 1 s per move."), "Search, strong" ("As "Search", up to 4 s per move."); the seconds in both texts come from the budgets of the levels | none |
| E02-REQ-16 | Start | "Start match" with Left "Search", Partner "Search, strong", Right "Rules" | The session seats at seat 3 the search bot with level 2 and a budget of 1 s, at seat 2 the search bot with level 3 and a budget of 4 s, at seat 1 the heuristic bot; no specification holds a playout count; the bot of seat `s` has the seed `seed * 4 + s` | none |
| E02-REQ-16 | Names | The match result and the bot report of that match | "Search" for seat 3 and "Search, strong" for seat 2 | none |
| E02-REQ-16, AD-8 | Saved match | "Continue" of a match that was saved with these bots | The same levels and budgets as before the save | A saved match of an older build (no budget in its forms): still reads |
| E02-REQ-17 | Other isolate | The bot that the app builds for a search specification, asked with a real request | The search runs in another isolate; the answer is a legal move; with a playout count it is the move that the search bot gives in the thread of the caller | An error in the other isolate reaches the caller as an error of the request |
| E02-REQ-17 | Which bots | The bots that the app builds for a new match and for a saved match that goes on | Search bots run in another isolate; the random bot and the heuristic bot run as before | none |
| OKR-4 | Deals in the report | The bot report of a session with a search bot at seat 3 that has searched | The seat has the fewest deals of one of its searches; a seat with another bot, or with a search bot that has not searched, has none | none |
| OKR-4 | Row in the dialog | The bot report dialog | One more row "Fewest deals" with the number, or "–" for a seat that has none; with no number at any seat the row is not shown | none |
| E02-REQ-16 | Fits | The level screen with the 4 levels of the app and the bot report with the new row, 568 x 320 and 800 x 360, English and German | No overflow; every text is whole | none |

</frozen-after-approval>

## Code Map

- `packages/tichu_bots/lib/src/bot.dart` -- `BotSpec` (optional `playouts`, written to JSON only when set: do the same for the budget), `BotRequest.budget`, `Bot`.
- `packages/tichu_bots/lib/src/search_bot.dart` -- `SearchBot`: `search(request)` returns a `SearchReport` (candidates, means, `deals`, `best`) or null when the bot answers as the heuristic bot; the loop over `playouts` deals; `defaultPlayouts` (80), today the count of a specification with none.
- `packages/tichu_bots/lib/src/create_bot.dart` -- `createBot`, `botLevels` (`search` has level 2; the level of a holder is `spec.level`, and level 3 is the same bot id).
- `packages/tichu_bots/test/search_bot_test.dart`, `bot_spec_test.dart`, `support.dart` -- the tests to extend; `searchSpec(seed, playouts: 4)`.
- `packages/tichu_table/lib/src/simulation.dart` -- `_TeamBot.spec` (plain `search` passes no count today, so the bot takes `defaultPlayouts`).
- `packages/tichu_table/lib/src/game_session.dart` -- `BotSeatReport`, `BotReport`. `local_game_session.dart` -- the constructors take `botFactory` (default `createBot`), also `resume`; `botReport`; `_PacedBotDriver(BotDriver(botFactory(spec)), this)`; the budget of the table is 5 s (`Table.defaultBotBudget`); `solo(botIds:)` names a bot by its id only (the tests use it).
- `app/lib/bot_levels.dart` -- `BotLevel`, `appBotLevels` (2 levels today), `defaultBotLevel`. `app/lib/solo.dart` -- `newSoloSession` (passes bot ids to `LocalGameSession.solo`), `resumeSoloSession` (default bot factory). `app/lib/match/bot_report.dart` -- the dialog (rows "Level", "Longest move", "Faults"). `app/lib/match/texts.dart` -- `botLevelName` knows the levels 0 to 3.
- `app/lib/l10n/app_en.arb`, `app_de.arb` -- `levelSearch`, `levelSearchStrong` exist; the 2 sentences on how the search levels play do not. Run `flutter gen-l10n` after a change.
- `app/test/layout_test.dart` -- `ladderLevels`: 4 test levels with the texts of the mock-up; with this story the app has the 4 levels itself. `app/test/level_screen_test.dart`, `bot_report_test.dart`, `saved_match_test.dart`, `support.dart` (`FakeGameSession`, `botReportOf`).
- `_bmad-output/initiative-tichu-app/deferred-work.md` -- 3 open entries for this story: the app passes only the bot id of a level; few deals make the search bot weak; the 10 s real-time limit in a simulation run.

## Tasks & Acceptance

**Execution:**
- [x] `packages/tichu_bots` -- the budget in `BotSpec` and its JSON form; the search by time with a clock that a test can replace, the deal limit; the deal count of a search for the bot report; tests -- E02-REQ-15, E02-REQ-13
- [x] `packages/tichu_table` -- plain `search` in the simulation runner keeps the count 80; the fewest deals of each bot seat in the bot report of the session; tests -- E02-REQ-13, OKR-4
- [x] `app/lib` -- the 2 search levels with their budgets and texts; the session of a new match gets the whole bot specification of each level; the bot factory of the app (search in another isolate) for a new match and for "Continue"; the new row of the bot report -- E02-REQ-16, E02-REQ-17
- [x] `app/test` -- tests for every row of the matrix; layout tests of the level screen with the 4 levels of the app and of the bot report with the new row
- [x] `deferred-work.md` -- `resolved:` lines for what this story closes; this plan -- Implementation Notes with the measured numbers

**Acceptance Criteria:**
- WHEN the player starts a match with "Search" or "Search, strong" at a bot seat, the match shall run to its end, and the screen shall answer taps while a bot searches.
- WHILE a bot specification holds no playout count, the search bot shall give its move within its time budget.
- The simulation runs of the Verification section shall print the same lines as at the baseline revision.
- The level screen with 4 cards and the bot report with the new row shall fit 568 x 320 logical pixels in English and German.

## Implementation Notes

Built on 2026-12-23 by the implementer, nothing committed. The design follows the Design Notes; the differences are marked "Differs".

**What was built**

- `packages/tichu_bots/lib/src/bot.dart`: `BotSpec.budget` (`Duration?`), JSON key `budgetMs`, written only when set; part of `==`, `hashCode` and `toString`. `BotSpec.isWholeBudget`. The new interface `DealCounter` (`int? get fewestDeals`).
- Differs: a `const` constructor cannot check a `Duration`, so a bad budget (below 1 ms, or with parts of a millisecond) is caught in 3 other places: `BotSpec.fromJson` throws a `FormatException`, `BotSpec.toJson` throws an `ArgumentError` (the form would not come back equal), and the constructor of `SearchBot` throws an `ArgumentError`, as it does for a playout count below 1.
- `packages/tichu_bots/lib/src/search_bot.dart`: the 2 modes. With a playout count: the loop of the baseline, no clock. With no count: the rule of the Design Notes (first deal always, then while fewer than `SearchBot.maxDeals` = 200 deals and time used + longest deal <= 9/10 of the budget). The budget is the shorter one of `spec.budget` and `request.budget`. The clock is the constructor argument `startClock` (`SearchClock`: a function that returns the function "time used"); the default is a `Stopwatch`. Deal `n` of a search by time is the deal `n` of a search by count, so a search by time with `n` deals gives the move of the count `n` (a test compares them over the requests of 8 recorded matches).
- Differs: the clock starts before the candidates are listed, not at the first deal, so that work is part of the time used. `SearchBot.playouts` is now `int?` (null: search by time). `SearchBot` is a `DealCounter` and notes the fewest deals in `search`.
- `packages/tichu_table`: `_TeamBot.parse` gives plain `search` the count `SearchBot.defaultPlayouts` (80). `BotSeatReport.fewestDeals` (nullable, part of the value). `LocalGameSession` keeps the bot of each seat and asks a `DealCounter` for the number when it builds the report.
- A side effect that no run of the Verification section shows: the line of a failed match prints the bot specifications, and the specification of plain `search` now ends with `, 80 playouts`.
- `app/lib/app_bots.dart` (new): `createAppBot` and `BackgroundSearchBot implements Bot, DealCounter`. `chooseMove` calls a top-level function that calls `Isolate.run` with the specification and the request only. The constructor builds one `SearchBot(spec)` in the thread of the caller and drops it: a bad specification fails at the start of the match. Every request of a search bot goes to a new isolate, also a request that needs no search (Grand Tichu, exchange).
- `app/lib/bot_levels.dart`: `BotLevel.budget`, `BotLevel.spec(seed)`, `searchBotLevel` (level 2, 1 s), `searchStrongBotLevel` (level 3, 4 s), 4 entries in `appBotLevels`. The seconds of the 2 texts come from the budgets. `app/lib/solo.dart`: `newSoloSession` calls the main constructor of `LocalGameSession` with the specifications and `createAppBot`; `resumeSoloSession` passes `createAppBot`. `app/lib/match/bot_report.dart`: the row "Fewest deals".
- Texts: as in the Design Notes, in both ARB files. "Wenigste Verteilungen" fits in one line at 568 x 320, so no shorter text. The sentence of "Search, strong" breaks between "4" and "s" at 568 x 320, as on mock-up 5; a no-break space would move "4 s" to the second line.
- Not changed: the heuristic bot, the random bot, the rules engine, the table loop, the CI workflows (they name `search:8` and `search:80`), the schema versions, `pubspec` files.

**Tests** (one or more for each row of the matrix)

- `packages/tichu_bots/test/bot_spec_test.dart`: the budget in the value, in the JSON form, a form with no budget, malformed budgets. `search_bot_test.dart`: group "E02-REQ-15 search by time" (100 ms with 10 ms for each deal: 9 deals; a first deal longer than the budget; the longest deal; the shorter budget; 200 deals with a clock that stands still; the clock of the machine), "with a count the bot reads no clock" (a clock that fails the test when it is started, with the golden means of the baseline), group "OKR-4 the deals of a search bot".
- `packages/tichu_table/test/simulation_test.dart`: plain `search` gets the count 80. `local_game_session_test.dart`: group "OKR-4 the deals of the search bots in the bot report".
- `app/test/app_bots_test.dart` (new, plain tests with real isolates): the bots that `createAppBot` builds; the move from the other isolate is the move of the search bot in the thread of the caller; a timer of 5 ms ticks while the bot of the app searches for 0.36 s, and it does not tick once while `SearchBot` does the same in the thread of the caller; an error in the other isolate; `newSoloSession` and `resumeSoloSession`: after the microtasks alone the heuristic bot has answered "Grand Tichu?" and the 2 search bots have not, and they answer when the event loop runs; one whole match on `LocalGameSession` with `createAppBot`, budgets of 10 ms and 40 ms and no bot pace.
- `app/test/level_screen_test.dart`, `bot_report_test.dart`, `saved_match_test.dart`, `layout_test.dart`: the 4 cards and their texts, the start with the 2 search levels, the names, "Continue" with budgets and with a form of an older build, the new row, and the fit of both screens at 568 x 320 and 800 x 360 in both languages. `layout_test.dart` now uses the levels of the app; its list `ladderLevels` is gone.

**Measured numbers** (build machine, 4 cores, 2026-12-23; code not committed)

The request is the first play of a round: 14 cards in every hand, 7 to 14 candidates. 6 match seeds. "AOT" is `dart compile exe`, which is near a release build; "JIT" is `dart run`.

| Budget | Where | Deals, JIT | Deals, AOT | Time until the answer |
|--------|-------|------------|------------|-----------------------|
| 1 s | thread of the caller | 61 to 200 | 119 to 200 | 0.55 to 0.90 s |
| 1 s | other isolate | 92 to 200 | 94 to 200 | 0.88 to 0.91 s |
| 4 s | thread of the caller | 200 | 200 | 0.71 to 1.63 s |
| 4 s | other isolate | 200 | 200 | 0.66 to 1.75 s |

- The 61 deals are the first search of the JIT process, before the code was warm. A search that does not reach 200 deals ends after 0.83 to 0.91 s of its 1 s.
- The way to the other isolate and back, for a request with no search (20 requests): median 0.15 ms and longest 0.22 ms (AOT), median 0.47 ms and longest 0.97 ms (JIT).
- On the build machine "Search, strong" always stops at the limit of 200 deals, after less than 2 s, so its 4 s are not used there. A phone that is 3 times slower would reach about 30 to 70 deals in 1 s for this request. It would need 2 to 5 s for the 200 deals, so the budget of 4 s would end some of these searches first. With 20 deals the search bot wins about 54 % against the heuristic bot, with 40 about 70 %, with 80 about 75 % (`deferred-work.md`). The row "Fewest deals" of the bot report gives Q the real number.

**Verification, 2026-12-23**

- `dart format --output=none --set-exit-if-changed packages app/lib app/test`: 78 files, 0 changed.
- `dart analyze --fatal-infos` in `packages/tichu_bots` and `packages/tichu_table`: no issues. `flutter analyze` in `app`: no issues.
- `dart test`: `tichu_bots` 104 tests pass, `tichu_table` 140 tests pass. `flutter test` in `app`: 258 tests pass. `app/test/app_bots_test.dart` passed 8 times in a row. The tests of `tichu_engine` were not run: the package is not changed.
- The 3 simulation runs, saved before the first change and run again after the last change: `cmp` finds no difference, exit code 0 each. Run 3 (`--team-a search`, plain): `finished 20, failed 0`, team A won 16.
- `--matches 20 --seed 1 --team-a search:8 --team-b heuristic`: `finished 20, failed 0`, exit code 0.
- Rendered images of the level screen (default, and with a seat at each search level) and of the bot report with the new row, 568 x 320 and 800 x 360, English and German: looked at, nothing is cut. The 16 images are in `/mnt/project-files/tichu/story-2-4/built/`.

- After the review patches (main session): `tichu_bots` 105 tests pass, `tichu_table` 140, `app` 258; format and analyze clean. The runs with the random bot and the gate run of the heuristic bot print the same lines as on master. Plain `search` over 20 matches prints the same lines as a run of the baseline revision in a second work tree (`cmp`); that run used the code before the 2 review patches, which do not touch the search by count. `search:8` against `heuristic`: `finished 20, failed 0` on the final code.

**Open, for Q on the phone** (the story is `hitl`)

- No test here runs on a phone. The first acceptance criterion (a match to its end, taps answered while a bot searches) is shown by tests on the build machine only.
- On a fast machine both search levels reach the limit of 200 deals and are then about equally strong. They differ only where 1 s is too short for 200 deals, as expected on a phone.
- The budgets (1 s, 4 s) and the limit of 200 deals are assumptions. If the phone reaches the 200 deals well inside 4 s, "Search, strong" does not use its budget: raise the limit or keep it.
- A search that the table cancels (the player bombs, or leaves the match) runs on in its isolate until its budget ends; its answer is dropped.

## Plan Change Log

- 2026-12-23, after the review and after PR 11 was ready: Q played a match on the phone. Every search reached the limit of 200 deals, and the longest move took 1.2 s, so the budgets of 1 s and 4 s gave the same play. Q then asked: "Make it configurable. Add it to the game setup workflow. allow both, deals and time, to be configured as joint upper limits. the selected bot strenght are then only preselected numbers that can be edited." New requirements E02-REQ-21 and E02-REQ-22; E02-REQ-13, E02-REQ-15 and E02-REQ-16 have new wording. The frozen block above does not hold them.
  - Built by the main session with no second reader. The bot test of the 2 limits was red before the change. The tests of the app were written before the code but first run with it.
  - `tichu_bots`: a specification with a playout count and a time budget is a search by time whose deal limit is the count (`search_bot.dart`). Before, a count made every search a search by count and the budget was not read. A count with no budget is as before: no clock, the same moves, so the simulation runs do not change.
  - `app`: `BotLevel.deals` and `BotLevel.withLimits`; "Search" starts with 40 deals and 1 s, "Search, strong" with 200 deals and 4 s (`bot_levels.dart`). Each search card of the level screen has the rows "Deals" and "Time"; a tap opens a menu whose first line says "per move, at most" (`level_screen.dart`, keys `level-<level>-deals` and `level-<level>-time`, with `-label`, `-value`, `-title` and `-<choice>`). The route ends with the levels as the player left them, and the home screen keeps them while the app runs (`home_screen.dart`).
  - The texts of the 2 search cards are shorter, so the cards still fit 568 x 320 with no scrolling. The deal choices start at 20: with 10 deals the search bot lost to the heuristic bot.
  - Tests: `search_bot_test.dart` (the 2 limits; the test "with a count the bot reads no clock" now holds for a count with no budget in the specification), `level_screen_test.dart` (the rows, the menus, the new match gets the chosen limits, remembered, "Back" keeps nothing, the saved match holds both limits), `layout_test.dart` (rows and menus fit 568 x 320 and 800 x 360 in both languages).

## Review Triage Log

Quick review by one reader with no context, on the diff from the baseline revision, 2026-12-23. 2 findings.

| # | Finding | Verdict | Route | What was done |
|---|---|---|---|---|
| 1 | A search bot that holds a bomb and is not on turn runs a whole search by time for its optional move. The table asks for optional moves before it asks the seat on turn, so the next mover, the human included, waits up to a whole budget, for each such seat and after each play of an opponent. The "Longest move" of the bot report does not show the sum. | high | patch | Test first (`search_bot_test.dart`, red: 36 deals in place of 9). A search by time for a request with no need to act gets a quarter of the budget: at most 0.25 s for "Search" and 1 s for "Search, strong". Such a search has 2 or 3 candidates, so a deal is cheap and a quarter still gives many deals. A search by count did not change. |
| 1b | The same finding, second part: a search for a Tichu call and then one for the play are 2 budgets between 2 plays, while the card says "per move". | medium | rejected | The call and the play are 2 moves of the rules and 2 requests of the table, and each one is within its budget. It happens at most once for each bot seat in a round. The search for the call has 2 candidates and so reaches the deal limit early. |
| 2 | A `budgetMs` too large for a `Duration` wraps to a negative time with no `FormatException`. A saved match with such a value then makes "Continue" throw on every tap. Reachable only with a broken or hand-edited save. | high | patch | Test first (`bot_spec_test.dart`). `BotSpec.maxBudget` is 1 hour: `fromJson` takes 1 ms to 1 hour, and `isWholeBudget`, `toJson` and the `SearchBot` constructor use the same bound. A saved match with a larger value is unreadable, as E01-REQ-39 handles it. |

Also after the review: the spine's deferred decision "How the app runs a bot outside the user-interface thread" now names what this story decided.

## Design Notes

A starting point; the implementer owns the design and says in the Implementation Notes where it differs.

- Budget in the specification: `BotSpec.budget`, a `Duration?`; JSON key `budgetMs`, written only when set, as `playouts` is.
- Two modes of the search bot. A specification with a playout count: as today, no clock. With no count: deal while fewer than 200 deals are played and the time used plus the longest deal so far is at most 9/10 of the budget; the first deal always runs. The tenth that stays is room for the way to the other isolate and back.
- The clock: a constructor argument of `SearchBot` that starts a stopwatch for one request (for example a function that returns a function that gives the time used). The default uses `Stopwatch`. `createBot` passes none. The clock is read in the search by time only; say in the doc comment of the bot that this mode is not repeatable.
- `defaultPlayouts` stays as the count of the simulation runner for plain `search`: the runner passes it in the specification. A specification with no count now means "search by time".
- The deal count: the search already reports its deals. One small interface in `tichu_bots`, for example `DealCounter` with `int? get fewestDeals`, that a bot can implement; the session asks the bot of each seat for it when it builds the bot report, and `BotSeatReport` gets a nullable `fewestDeals`. The count is a measurement: no decision reads it.
- Other isolate: one class in `app`, for example `BackgroundSearchBot implements Bot, DealCounter`, built from a `BotSpec`. `chooseMove` calls `Isolate.run` with a function that builds `SearchBot(spec)`, answers the request and returns the move and the deal count of the search. The function must take only the specification and the request (plain data): it must not capture `this`. One new isolate for each request is fine: the search bot keeps nothing between 2 requests. A request that the table cancels cannot be stopped; its answer is dropped, and it ends by itself within its budget.
- `Isolate.run` does not complete under the fake clock of `testWidgets`. Test the bot of the other isolate with a plain `test`, or inside `tester.runAsync`.
- App: `BotLevel` gets the budget of its level (null for "Random" and "Rules"). `newSoloSession` builds the `BotSpec` of each seat (bot id, level, seed `seed * 4 + s`, information, budget) and calls the main constructor of `LocalGameSession` with the bot factory of the app; `resumeSoloSession` passes the same factory. `LocalGameSession.solo(botIds:)` can stay for the tests.
- Texts (English / German). "Search": "Tries out how the cards could lie. Up to {seconds} s per move." / "Probiert mögliche Kartenverteilungen durch. Bis {seconds} s pro Zug.". "Search, strong": "As "Search", up to {seconds} s per move." / "Wie «Suche», bis {seconds} s pro Zug.". Row of the bot report: "Fewest deals" / "Wenigste Verteilungen" (a shorter German text if this one does not fit).
- The default of each seat stays "Rules".
- The 10 s real-time limit in a simulation run (entry in `deferred-work.md`): it stays. A simulation run uses counts, a failed match shows in the run, and an option to switch the limit off would be code for a case that has not happened. Write this as the `resolved:` line.
- Measure, with code that you do not commit, how many deals a search by time reaches in 1 s and in 4 s for the first play of a round on the build machine, in the thread of the caller and through the other isolate, and write the numbers into the Implementation Notes. A phone is slower; the numbers are a reference for Q's readings.

## Verification

Environment: run `export PATH=/opt/flutter-sdk/flutter/bin:$PATH` in every shell call; resolve with `flutter pub get` at the repository root (plain `dart pub get` fails). Do not commit and do not push. Stage nothing with `git add .` or `git add -A`. Never run `git fetch --depth`. Run one test file at a time while you work, and the whole suites at the end. A run that takes longer than 10 minutes: start it so that it survives the shell call, and wait for it.

- `dart format --output=none --set-exit-if-changed packages app/lib app/test` -- 0 changed
- `dart analyze --fatal-infos` in `packages/tichu_bots` and `packages/tichu_table` -- no issues
- `dart test` in `packages/tichu_bots` and in `packages/tichu_table` -- all pass
- `flutter analyze` and `flutter test` in `app` -- no issues, all pass
- Before the first change, in `packages/tichu_table`, save the output of these 3 runs; after the last change run them again and compare with `cmp`: `dart run tichu_table:simulate --matches 1000 --seed 1`; the same with `--team-a heuristic --team-b random --min-win-rate 55`; `dart run tichu_table:simulate --matches 20 --seed 1 --team-a search --team-b heuristic` (plain `search`, about 5 minutes) -- the same lines, exit code 0
- `dart run tichu_table:simulate --matches 20 --seed 1 --team-a search:8 --team-b heuristic` -- `finished 20, failed 0` (the crash gate of CI)
- Render the level screen with the 4 levels of the app and the bot report with the new row to images (a temporary test, not committed; `/mnt/project-files/tichu/story-2-2/built/` holds images of the screens before this story) and look at them

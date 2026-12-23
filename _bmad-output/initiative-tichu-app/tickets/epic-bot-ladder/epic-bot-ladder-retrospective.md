---
epic: epic-bot-ladder
date: 2026-12-23
verdict: accepted-with-open-items
criteria: declared
headless: true
---

# Retrospective: bot ladder (E02)

## Epic summary

The epic is `epic-bot-ladder`, the second of 5 epics. Its spec is [the epic file](epic-bot-ladder.md).

### Tickets

When the retrospective ran, `tickets.py status` gave 4 tickets, all with `status: built` and `state: review`. No ticket was unfinished. After Q accepted the epic on 2026-12-23 the 4 tickets were set to done.

| Ref | Ticket | Requirements | Range | Merged with |
|-----|--------|--------------|-------|-------------|
| 2.1 | [The heuristic bot beats the random bot in simulation](tickets/story-the-heuristic-bot-beats-the-random-bot-in-simulation.md) | E02-REQ-01 to 06 | `d077d05..417455e` (1 commit) | PR 7, merge `d858534` |
| 2.3 | [The search bot beats the heuristic bot in simulation](tickets/story-the-search-bot-beats-the-heuristic-bot-in-simulation.md) | E02-REQ-12 to 14, 18 | `417455e..fd37bbf` (2 commits and 2 merges) | PR 8, merge `fd37bbf` |
| 2.2 | [A player picks the bot level and plays against the heuristic bot](tickets/story-a-player-picks-the-bot-level-and-plays-against-the-heuristic-bot.md) | E02-REQ-07 to 11, 19, 20 | `fd37bbf..6d07f82` (2 commits and the merge) | PR 9, merge `6d07f82` |
| 2.4 | [The search bots play on the phone within their time budget](tickets/story-the-search-bots-play-on-the-phone-within-their-time-budget.md) | E02-REQ-15 to 17, 21, 22 | `6d07f82..373c203` (2 commits) | PR 11, merge `5d83044` |

The rows are in build order. Story 2.3 was built before story 2.2, because 2.2 waited for Q's answers on the mock-ups. Every baseline is on the history of `HEAD`, and the ranges do not overlap. The range of 2.4 ends at `373c203`, the head of PR 11: the merges of PR 10 and PR 12 after it belong to the UI overhaul (E05), not to this epic.

The epic changed 59 files with 11,716 added and 170 deleted lines; 43 of the files, with 10,438 added lines, are code, tests and workflows. It did not touch `packages/tichu_engine`.

### Trace

`tickets.py trace` at `5d83044`:

- 22 requirements declared (E02-REQ-01 to 22), 0 uncovered, 0 dangling.
- 4 invariants declared (INV-1, 2, 5, 6), 0 dangling.
- OKR-2 maps to E02-REQ-03, 06 and 14 (stories 2.1 and 2.3), OKR-3 to E02-REQ-19 (story 2.2, also claimed by 2.4), OKR-4 to E02-REQ-10, 11 and 15 (stories 2.2 and 2.4). No OKR is unmapped.
- Every ticket has a plan, and no plan misses a requirement id or a context file. `clean` is true.

### Evidence inventory

| Evidence | State |
|----------|-------|
| Epic file, 4 story files, 4 plans with triage logs and change logs | Read |
| Companions: [architecture spine](../../arch-spine-tichu-app/arch-spine-tichu-app.md), [rule reference](../epic-rules-engine-and-solo-match/rules-tichu.md) | Opened for the sections that tickets cite (AD-3, AD-7) |
| `git_evidence.py` for the 4 ranges | Run; 3 merges, all measured |
| [Deferred work](../../deferred-work.md) | Read: 10 entries, 8 resolved, 2 open (both for E03) |
| CI runs | Read through the GitHub API for PR 8 (ladder run 51153935640) and PR 11 (runs 51323585796 and 51339991982) |
| Run folders in the epic folder | None exist |
| [Previous retrospective](../epic-rules-engine-and-solo-match/epic-rules-engine-and-solo-match-retrospective.md) | Read |
| Session logs | Partly available. The project thread holds Q's messages in full. The record of the build sessions before the second commit of story 2.4 is a summary, not a log |

## Findings

### Architecture delta

Checked by a search over the imports and calls of every `lib/` file at `5d83044`. No dependency tool was run.

- **A1, clean.** The packages still depend in one direction: `tichu_engine` imports no other package, `tichu_bots` imports the engine, `tichu_table` imports both, the app imports all three. Disposition: accept.
- **A2, changed and accepted.** In E01 no bot called `apply`. The search bot now does (`packages/tichu_bots/lib/src/search_bot.dart:617`): a playout moves a game state that the bot built from its seat view and its own random deal. It never holds the state of the table, so AD-1 (the engine is the only writer) and AD-7 (a bot gets its seat view and nothing else) still hold. No file under `app/lib` calls `apply`. Disposition: accept.
- **A3, clean.** Only `app/lib/app_bots.dart` imports `dart:isolate` (line 64, `Isolate.run`). The spine places bot execution in `app`, and its deferred decision on that point now names the choice: a new isolate for each request. Disposition: accept.
- **A4, a known exception to AD-3.** AD-3 says that a bot takes all randomness from its seed. A search with a time budget reads a clock (`search_bot.dart:630`), so its answer depends on the speed of the machine. The epic file records this as a decision of 2026-12-22: a specification with a playout count and no budget reads no clock, and the simulation uses only such specifications. A test fails if a search by count starts a clock (`packages/tichu_bots/test/search_bot_test.dart`, group "E02-REQ-13"). Disposition: accept.
- **A5, clean.** No `lib/` file imports `dart:io`. INV-5 holds: the bots and the simulation run with no user interface (`dart run tichu_table:simulate`).

### Size growth

From the `files` sums of `git_evidence.py` and the line counts at `5d83044`.

- **G1.** `packages/tichu_bots/lib/src/heuristic_bot.dart` is the largest library file with 1,197 lines, all from story 2.1. It has one job, the hand-written rules, but every later change to how a bot plays lands there, and the search bot plays every playout with it. Disposition: accept for now. Lesson: split it by decision (exchange, calls, leads, answers) when the next story changes the rules of thumb.
- **G2.** `app/lib/level_screen.dart` has 576 lines after 3 rounds of changes: the level cards (2.2), the target points (second commit of 2.2) and the limits (second commit of 2.4). Disposition: defer to E05, which restyles every screen.
- **G3.** `search_bot.dart` has 827 lines and `local_game_session.dart` 610. Each has one job. Disposition: accept.
- **G4.** Tests are 18,586 lines against 11,869 lines of library code. 5 test files have more than 1,100 lines. Disposition: accept. The groups carry requirement ids.

### Duplication and pattern divergence

- **D1, narrowed.** I ran no duplication tool. One point is known: `_Limit` and `_TargetPoints` in `level_screen.dart` are 2 menu rows with the same structure. I left `_TargetPoints` as it was when I added `_Limit`. Disposition: defer to E05 with G2.
- **D2, narrowed.** Pattern divergence was not reviewed by hand. The automatic part is clean: `dart format` changes 0 files in the packages and the app, and `dart analyze --fatal-infos` and `flutter analyze` report nothing at `373c203`.

### Spec against implementation

- **S1. The epic grew by 4 requirements after its stories were sliced, all from Q.** E02-REQ-19 (a level for each seat) came from Q's answer on the mock-ups. E02-REQ-20 (target points) and E02-REQ-21 and 22 (the 2 limits) came after a pull request was open. The last 3 were built by the main session with no second reader (Plan Change Log of the plans of 2.2 and 2.4). The first commit of each story had a reader with no context. Disposition: accept the code as it is. Lesson: see action item 5.
- **S2. The first match on the phone made 2 of my numbers and one of Q's decisions obsolete.** Q decided on 2026-12-22 that the 2 search levels differ in their time budget. I set the budgets to 1 s and 4 s and added a limit of 200 deals, both as assumptions (story file of 2.4, Notes). On Q's phone every search reached 200 deals and the longest move took 1.2 s, so both levels played the same. The row "Fewest deals" in the bot report, also an assumption, showed this in one match. Q then asked for both limits as numbers on the level screen. Disposition: accept, the requirements are in the epic. Lesson: see action item 6.
- **S3. The ladder run does not measure the levels that the app ships.** `.github/workflows/ladder.yml:42` compares `search:80` with the heuristic bot. The app seats "Search" with 40 deals and "Search, strong" with 200 deals, each with a time limit (`app/lib/bot_levels.dart:135` and `:144`). What is measured: `search:80` against the heuristic bot, 736 of 1,000 (ladder run 51153935640); 40 deals against the heuristic bot, about 70 % in the tuning runs of story 2.3, which were shorter than 1,000 matches; 200 deals against 40 deals, 61 of 96 on the build machine on 2026-12-23. The pair "Search, strong" against "Search" has no run of 1,000 matches. Disposition: fix now or accept, Q decides (action item 2). Closed on 2026-12-23 by the run in "Ladder run after the retrospective".
- **S4. The match result and the bot report name a level, not its limits.** After a change on the level screen a bot "Search" can play with 800 deals and a bot "Search, strong" with 20. The report then shows the name and the fewest deals, not what was set (`app/lib/match/bot_report.dart`). OKR-3 speaks of "the strongest bot", which is now a setting and no longer one fixed bot. Disposition: defer the screen to E05; the question for OKR-3 is open question 2.
- **S5. E02-REQ-13 changed its meaning in the last commit.** Until `373c203` a playout count always meant "no clock". Now it means that only with no time budget in the specification. One test of story 2.3 was narrowed to match ("with a count and no time budget in its specification the bot reads no clock"). The simulation passes counts only, and 20 matches of `search` against `heuristic` print the same lines before and after the change. Disposition: accept.
- **S6. The app keeps levels, limits and target points only while it runs** (`app/lib/home_screen.dart:50` to `:57`). The epic names this as a touch point of E04. Disposition: defer to E04.
- **S7, clean.** INV-2: the level screen says in one line what all bots see (`app/lib/level_screen.dart:171`), in both languages, and a layout test demands the whole line on a 568 x 320 screen. INV-6: the table plays the fallback move after 10 s; the longest time limit that the level screen offers is 4 s.

### Review across the stories (narrowed)

`bmad-review` was not run over the whole epic diff. The first commit of each story had a quick review by a reader with no context. The 4 triage logs hold 30 rows: 18 with the verdict high (16 patched, 1 deferred, 1 rejected), 8 medium (6 patched, 1 sent back to the plan, 1 rejected) and 4 low. For this retrospective I looked only at the places where 2 stories meet and at the 2 commits that had no reader:

- **R1, checked and clean.** A bot specification with both limits goes from the level screen through `BotLevel.spec`, the table snapshot and `createAppBot` to the isolate. Tests cover each step: the new match gets the chosen limits (`app/test/level_screen_test.dart:637`), the saved match holds `playouts` and `budgetMs`, and the search stops at the first limit (`search_bot_test.dart:682`).
- **R2, checked and clean.** A match saved by the first APK of PR 11 has a budget and no count. It still reads: such a search stops at 200 deals (`search_bot.dart:179`).
- **R3, open, low.** A `BotLevel` with a deal limit and no time limit would search by count on the phone, with no clock. The app offers no such level, and the table would play the fallback move after 10 s. Disposition: accept.
- **R4, open, low.** The table asks a bot with a bomb for an optional move before it asks the seat on turn. Such a search gets a quarter of the time budget (`search_bot.dart:177`) but the whole deal limit. With 800 deals and 4 s the seat on turn can wait up to 1 s more for each such bot. The "Longest move" of the report does not add these waits up. Disposition: accept, and watch it in Q's matches.
- **R5, checked.** PR 12 of the UI overhaul changed the match screen and merged while PR 11 was open. Before I merged PR 11 I merged both locally: `flutter analyze` reports nothing and 270 app tests pass on the tree of `5d83044`.
- **R6, not checked.** The time path of the search bot runs in tests with a clock that the test moves, and in one test with the real clock. No simulation uses it. Its only run under load is on Q's phone.

## Behavior verification

- **Simulation.** The ladder run on PR 8 printed 1,000 of 1,000 for the heuristic bot against the random bot and 736 of 1,000 for `search:80` against the heuristic bot, with 0 failed matches. At `373c203`, 20 matches of `search` against `heuristic` printed the same lines as before the story (16 of 20). 96 matches of `search:200` against `search:40`: 61 wins, 0 failed.
- **Tests.** At `373c203`: 106 bot tests, 140 table tests and 261 app tests pass. On the tree of the merge `5d83044`: 270 app tests pass. In the CI run of `5d83044` on `master` the job `app` is green; the job `packages` was still going when this was written.
- **Screens.** I looked at images rendered from widget tests at 568 x 320 and 780 x 360, in English and German: the level screen with the limits, and both menus.
- **Phone.** Q installed the first APK of PR 11 and sent the bot report of one match with 3 bots "Search, strong": longest moves 1.2 s, 626 ms and 630 ms, 0 faults, 200 deals at each seat. Q's team lost 65:335 at 250 target points. Q decided later that this match does not count for OKR-3. When the APK with the limits was ready, Q wrote "merge and continue", with no numbers. I do not know whether Q played a match with it.
- **Not exercised.** I ran nothing on a device. No iPhone ran the app. Nobody has reported a match with other limits than the starting ones.

## Previous-retro follow-through

From the [E01 retrospective](../epic-rules-engine-and-solo-match/epic-rules-engine-and-solo-match-retrospective.md), Action items:

| # | Item and owner | Landed |
|---|----------------|--------|
| 1 | Merge PR 6 when its CI is green (Claude) | Yes: merge `d077d05` |
| 2 | Close the epic: set the 5 tickets from `review` to done (Q confirms, Sofia writes) | No: `tickets.py status epic-rules-engine-and-solo-match` still gives `built` and `review` for all 5 |
| 3 | Carry R2, R3 and S3 into the stories of E02 (Sofia) | Yes: E02-REQ-05, 09, 10 and 11, and 3 `resolved` lines in the deferred work file |
| 4 | Carry R1 and S5 into E03 (Sofia) | Not yet: E03 is not sliced. Both entries are open in the deferred work file |
| 5 | iOS compile check only when `app/ios` or a pubspec changes (Q) | Closed in E01. The job was skipped in both runs of PR 11 |
| 6 | Show Q the screen states as rendered images before a UI story is built (Claude) | Yes for story 2.2: Q answered on the mock-ups and wrote "mockups look good" before the build. No for the 2 later additions: Q saw the target points and the limits as images of the built screen |
| 7 | The stable APK signing key stays in E04 (Q) | Closed in E01; still true, each APK of E02 needed an uninstall |
| 8 | Play one solo match on the phone to the match result screen (Q) | Yes in substance: Q's screenshot of 2026-12-23 shows the match result of a solo match on the Android phone. The 3 bots were search bots, not random bots |

## Action items

| # | Action | Owner | Kind |
|---|--------|-------|------|
| 1 | Play the 10 matches of OKR-3 and count the wins of the bot pair: 1,000 target points, "Search, strong" with 800 deals and 4 s at the partner seat and at both opponent seats. No match counts yet (Q, 2026-12-23) | Q | Open step |
| 2 | Decided by Q on 2026-12-23 and done in `.github/workflows/ladder.yml`: the ladder run compares `search:40` with the heuristic bot over 1,000 matches and `search:200` with `search:40` over 200 matches. Before: decide how to measure the levels that the app ships (S3) | Q decided, Claude built | Closed |
| 3 | Done on 2026-12-23 with `tickets.py mark`, after Q accepted E02: the 9 tickets of E01 and E02 are done. Before: close E01 and E02 | Claude | Closed |
| 4 | Carry S4, S6, G2 and D1 into E04 and E05: the limits on the match result or the bot report, the stored choice of levels, limits and target points, the size of the level screen | Sofia, when the epics are sliced | Proposed |
| 5 | Give an addition that comes after the review its own quick review when it changes a package. The limits changed `tichu_bots` with no second reader; the target points changed only the app | Claude | Process, proposed |
| 6 | When a number depends on the speed of the phone, ship it as a setting with a measure beside it, and fix it only after a run on the phone. The budgets of 1 s and 4 s and the limit of 200 deals were guesses, and one match replaced them | Claude | Process |
| 7 | Carry R1 and S5 of the E01 retrospective into E03 (the interrupt window in the table loop, the snapshot size) | Sofia, when E03 is sliced | Proposed, from E01 |

## Decision records

No decision passes the test for a new record. The choice of a new isolate for each search is in the spine (deferred decision "How the app runs a bot outside the user-interface thread"). The meaning of a playout count with and without a time budget is easy to reverse and stands in the epic file, in the doc of `BotSpec` and in the tests. The search method itself (deals of the unseen cards, each candidate played out by the heuristic bot) is Q's decision of 2026-12-22 in the epic file.

## Acceptance verdict

**accepted-with-open-items**, against declared criteria (`Done when` of the epic file), by Q's decision of 2026-12-23 ("1 accept, but the match does not count, as it was only to 250 points").

Read by the criteria alone, the epic was not accepted when the retrospective ran: the second criterion is not shown. Q knows this and accepted the epic with the matches open.

| Done when | Evidence | Met |
|-----------|----------|-----|
| Each bot level beats the level below in at least 55 % of 1,000 simulated matches | Heuristic against random: 1,000 of 1,000. `search:80` against heuristic: 736 of 1,000. For the levels as the app offers them: `search:40` against heuristic 640 of 1,000, and `search:200` against `search:40` 139 of 200 (see "Ladder run after the retrospective") | Yes. The pair of the 2 search levels has 200 matches, as Q decided |
| The strongest bot pair wins at least 4 of 10 matches against Q with the strongest bot as partner | No match counts yet. The one match that Q played went to 250 target points | Not shown yet |
| No bot move on a phone takes longer than 10 s | Q's bot report of one match: 1.2 s at most. The longest time limit on the level screen is 4 s, and the table stops waiting at 10 s | Yes, on one match |
| The app shows the declared information of each bot level | One line on the level screen in both languages, with tests | Yes |

No blocking finding is open. Open items that stay tracked: action item 1 and the findings S4, S6, G2, R4 and R6.

### Ladder run after the retrospective

[Ladder run 51356794192](https://github.com/lukaspestalozzi/Tichu/actions/runs/51356794192) on commit `c4c89ce` of pull request 13, 2026-12-23. It ran 20 parts side by side and took 18 minutes.

| Level against the level below | Matches | Wins | Losses | Failed matches | Win rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| heuristic against random | 1000 | 1000 | 0 | 0 | 100.0 % |
| search:40 against heuristic | 1000 | 640 | 360 | 0 | 64.0 % |
| search:200 against search:40 | 200 | 139 | 61 | 0 | 69.5 % |

What the numbers say:

- Each level beats the level below above the Passable band of OKR-2 (55 %). No match failed.
- "Search" as the app seats it, with 40 deals, wins 64.0 % against "Rules". That is 1 point under the Good band of 65 %. With 80 deals the same pair had 73.6 %.
- "Search, strong" with 200 deals wins 69.5 % against "Search". With 200 matches the true rate lies between about 63 % and 76 % (2 standard errors), so the 2 levels do differ in strength. The 96 matches on the build machine gave 63.5 %.
- The run measures deal counts with no clock. On a phone the time limit can end a search before the deal limit; Q's bot report of one match showed 200 deals within 1.2 s.

## Open questions

None is open. Q answered on 2026-12-23:

1. E02 is accepted. The match of that day does not count for OKR-3, because it went to 250 target points (action item 1).
2. "The strongest bot" for OKR-3 is "Search, strong" with the highest limits of the menus: 800 deals and 4 s.
3. Q asked for the run of "Search, strong" against "Search" on the faster machine. That is CI, with 20 runners side by side against 4 cores on the build machine, so the run has 200 matches there (action item 2).

## Assumptions

- The epic reference resolved from the slug `epic-bot-ladder` in the invocation.
- All 4 tickets count as finished: each plan is `built` and each pull request is merged.
- The verdict was a machine verdict when the run ended: "rejected", because the second criterion was not shown. Q's answers arrived after it; the sections Acceptance verdict, Action items and Open questions hold them.
- The review across the whole epic diff was narrowed to the 6 points under "Review across the stories". The duplication and pattern views were narrowed as stated there.
- Action items 4, 5 and 7 are proposals. The run itself applied nothing. After Q's answers the ladder workflow changed, the 9 tickets were set to done, and the epic file got Q's 2 decisions in its Notes.
- No decision record was proposed.

---
epic: epic-rules-engine-and-solo-match
date: 2026-12-22
verdict: accepted-with-open-items
criteria: declared
headless: true
---

# Retrospective: rules engine and solo match (E01)

## Epic summary

The epic is `epic-rules-engine-and-solo-match`, the first of 4 epics. Its spec is [the epic file](epic-rules-engine-and-solo-match.md).

### Tickets

`tickets.py status` gives 5 tickets, all with `status: built` and `state: review`. No ticket is unfinished. All 5 are still at `built`: nobody has marked them done.

| Ref | Ticket | Requirements | Range | Merged with |
|-----|--------|--------------|-------|-------------|
| 1.1 | [A round of Tichu plays out under the rules](tickets/story-a-round-of-tichu-plays-out-under-the-rules.md) | E01-REQ-01 to 17 | `708aee6..ec94927` (1 commit) | PR 3, merge `4ab35ea` |
| 1.2 | [Four random bots finish 1,000 matches with no crash](tickets/story-four-random-bots-finish-1000-matches-with-no-crash.md) | E01-REQ-18 to 27 | `ec94927..4ab35ea` (5 commits and the merge) | PR 3, merge `4ab35ea` |
| 1.3 | [A player plays a solo match on a phone](tickets/story-a-player-plays-a-solo-match-on-a-phone.md) | E01-REQ-28 to 36 | `4ab35ea..7250b1c` (3 commits and the merge) | PR 4, merge `7250b1c` |
| 1.4 | [A solo match resumes after the app closes](tickets/story-a-solo-match-resumes-after-the-app-closes.md) | E01-REQ-37 to 40 | `7250b1c..01bc82c` (2 commits and the merge) | PR 5, merge `01bc82c` |
| 1.5 | [The match screen shows who played what](tickets/story-the-match-screen-shows-who-played-what.md) | E01-REQ-41 to 46 | `01bc82c..ebee780` (2 commits, range end inferred) | PR 6, open when this was written |

Every baseline is on the history of `HEAD`. The ranges do not overlap.

### Trace

`tickets.py trace` at `ebee780`:

- 46 requirements declared (E01-REQ-01 to 46), 0 uncovered, 0 dangling.
- 6 invariants declared (INV-1, 2, 3, 5, 6, 7), 0 dangling.
- OKR-1 (simulated matches with no crash) maps to E01-REQ-24, 25 and 27 in story 1.2. No OKR is unmapped.
- Every ticket has a plan and no plan misses a requirement id.
- `clean` is false for one reason: the plans of 1.4 and 1.5 do not list the rule reference `rules-tichu.md` in their context. See finding S2.

### Evidence inventory

| Evidence | State |
|----------|-------|
| Epic file, 5 story files, 5 plans with triage logs | Read |
| Companions: [architecture spine](../../arch-spine-tichu-app/arch-spine-tichu-app.md), [rule reference](rules-tichu.md) | Opened for the sections that tickets cite |
| `git_evidence.py` for the 5 ranges | Run; 3 merges, all measured |
| [Deferred work](../../deferred-work.md) | Read: 7 entries, 2 resolved, 5 open |
| CI runs | Read through the GitHub API for PR 4 and PR 6 |
| Run folders in the epic folder | None exist |
| Previous retrospective | None: this is the first epic |
| Session logs | Partly available. The project thread holds Q's messages in full. The record of the build sessions before story 1.5 is a summary, not a log |

## Findings

### Architecture delta

Checked by a search over the imports of every `lib/` file at `ebee780`. No dependency tool was run.

- **A1, clean.** The packages depend in one direction: `tichu_engine` imports no other package, `tichu_bots` imports the engine, `tichu_table` imports both, the app imports all three. No cycle. Disposition: accept.
- **A2, clean.** No file under `app/lib` or `packages/tichu_bots/lib` calls `apply(`. Only the table calls `legalMoves(` outside the engine (`packages/tichu_table/lib/src/table.dart:382`). This is what AD-1 and AD-6 of the spine demand. Disposition: accept.
- **A3, clean.** No `lib/` file imports `dart:io`, an HTTP package or a socket. CI checks that the release APK asks for no INTERNET permission (`.github/workflows/ci.yml:125`). INV-3 holds. Disposition: accept.

### Size growth

From the `files` sums of `git_evidence.py` and the line counts at `ebee780`.

- **G1.** `app/lib/match/match_screen.dart` has 626 lines. Story 1.3 added 595 of them and story 1.5 changed it again. It holds the screen, the action bar and the dialogs. It is no god-class yet, but it is the file that every UI story touches. Disposition: defer to E04, which restyles the screens. Lesson: split by region (score line, table, action bar) when E04 opens the file.
- **G2.** The 5 largest library files are `table.dart` (765), `engine.dart` (691), `match_screen.dart` (626), `combination.dart` (621) and `game_state.dart` (574). Each has one job. Disposition: accept.
- **G3.** 5 test files have more than 1,000 lines; `app/test/match_screen_test.dart` has 1,538. Tests are 11,288 lines against 8,014 lines of library code. Disposition: accept. The groups carry requirement ids, so a reader finds a test from its requirement.

### Duplication and pattern divergence

- **D1, narrowed.** I ran no duplication tool. One search shows that card texts are parsed in one place (`parseCards`, `packages/tichu_engine/lib/src/card.dart:126`) and the app tests reuse it. The two `test/helpers.dart` files of `tichu_bots` and `tichu_table` were not compared line by line. Disposition: not checked beyond that search.
- **D2, narrowed.** Pattern divergence was not reviewed by hand. The automatic part is clean: `dart format` changes 0 files and `dart analyze --fatal-infos` reports nothing in all 4 packages at `ebee780`.

### Spec against implementation

- **S1.** The epic grew after the build started. Stories 1.1 to 1.4 covered E01-REQ-01 to 40. Q's first match on a phone added story 1.5 with E01-REQ-41 to 45 (epic file, Notes, decision of 2026-12-22). Q's test of that APK changed E01-REQ-44 and added E01-REQ-46 (commit `ebee780`). No test and no review had found these 6 points; a person at the phone found them in minutes. Disposition: accept, the requirements are in the epic. Lesson: see action item 6.
- **S2.** `tickets.py trace` reports the rule reference as missing context for the plans of 1.4 and 1.5. Neither story changes a rule: 1.4 saves and resumes, 1.5 changes the screen and keeps the finished tricks. The 300-match simulation gives the same text before and after story 1.5 (plan of 1.5, Review Triage Log). Disposition: accept as a deviation. No rule work was done without the rule reference.
- **S3.** INV-6 (a bot that takes too long gets a legal fallback move) is in the table loop (`packages/tichu_table/lib/src/table.dart:445` to `473`) and has tests from story 1.2. The app does not show bot faults, and the solo table cannot measure bot move time, because the measured time includes the pause that makes bots readable (deferred work, entry from the plan of 1.3). Disposition: defer to E02, which owns OKR-4.
- **S4.** The JSON forms went from schema version 1 to 2 within the epic (story 1.5). A match saved by the build of story 1.4 is reported as unreadable, and a test covers this (`app/test/saved_match_test.dart:511`). No migration exists, by design of story 1.4. Disposition: accept.
- **S5.** The spine assumed 2 kB for a table snapshot. With the finished tricks it is 3,779 characters in the tests, and no upper bound is proven (spine, "Snapshot size"). Disposition: defer to E03, which sends snapshots over Bluetooth.

### Review across the stories (narrowed)

`bmad-review` was not run over the whole epic diff. Each story had its own quick-lens review by a reader with no context, and the plans hold the triage tables: 11 medium and 17 low findings in total, 0 high. All medium findings were patched or deferred with a reason. For this retrospective I looked only at the places where two stories meet:

- **R1, open.** After `_nextEvent` returns, `Table._step` does not read `_interrupted` again, so a move can be applied one microtask after `replaceDriver` or `stop` (deferred work, entry from the plan of 1.2). Story 1.4 added a second writer path (`SavedMatchStore.sink()` keeps an old session from saving) but did not close this window. Solo play has no `replaceDriver`. Disposition: defer to E03, where a bot takes over a dropped player.
- **R2, open.** At a table with a human, a bot cannot call Tichu before the exchange (deferred work, entry from the plan of 1.2). The random bot hides this. Disposition: defer to E02; a bot that calls Tichu on purpose needs the fix.
- **R3, open.** A saved match that names an unknown bot id makes "Continue" throw (deferred work, entry from the plan of 1.4). Only the id `random` exists today. Disposition: defer to E02, which adds bot ids.
- **R4, checked and clean.** The screen computes the dim cards from the list of legal moves on every view. I measured the list itself: over 8 random matches (2.8 million calls, every seat in every state) the slowest call took 7.7 ms on the build container. The dim set took about 35 microseconds for 7,508 plays (plan of 1.5, Implementation Notes). Neither was measured on a phone.

## Behavior verification

- **Simulation.** `simulate --matches 1000 --seed 1` printed `finished 1000, failed 0` on the build container at `5afab6f`. The packages did not change after that commit. The CI job `packages` ran the same 1,000 matches and passed on `ebee780` (run 51091855308).
- **Tests.** 253 engine, 13 bot, 78 table and 189 app tests pass at `ebee780`.
- **Screens.** I looked at images rendered from widget tests at 800 x 360 and 568 x 320: the table with plays at every seat, the dimming with a wish, the memory helper, seats that passed, and the hand when the player can only pass.
- **Phone.** Q installed the APK of each of PR 4, PR 5 and PR 6 on an Android phone. Q's words: "works, merge", "good. merge and continue", then the two feedback messages that became story 1.5 and E01-REQ-46.
- **Not exercised.** I ran nothing on a device. No iPhone ran the app; the epic names that as a non-goal. Q did not test the APK of `ebee780` before the merge approval ("merge when fixed and continue").

## Previous-retro follow-through

Nothing to follow through on: no previous retrospective file exists, because this is the first epic of the initiative.

## Action items

| # | Action | Owner | Kind |
|---|--------|-------|------|
| 1 | Merge PR 6 when its CI is green | Claude; Q approved on 2026-12-22 | Open step |
| 2 | Close the epic: set the 5 tickets from `review` to done with `bmad-agent-po` | Q confirms, Sofia writes | Open step |
| 3 | Carry R2, R3 and S3 into the stories of E02 (Tichu call before the exchange, unknown bot id, bot faults and move time) | Sofia, when E02 is sliced | Proposed |
| 4 | Carry R1 and S5 into E03 (interrupt window in the table loop, snapshot size) | Sofia, when E03 is sliced | Proposed |
| 5 | Decided by Q on 2026-12-22 and done in `.github/workflows/ci.yml`: the iOS compile check runs only when `app/ios` or a pubspec file changes, and on a manual run. Before: decide if the iOS compile check may block a merge. In 3 runs the job waited for a macOS runner until GitHub cancelled it or for longer than all other jobs together (PR 4 run 51033259238; PR 6 runs 51079372525 and 51091855308). Option: run it only when `app/ios` or a `pubspec` changes | Q | Closed |
| 6 | Before a UI story is built, show Q the list of screen states with one rendered image each, and include the states where nothing is possible. The render step from the widget tests exists | Claude | Process |
| 7 | Decided by Q on 2026-12-22: the stable APK signing key stays in E04. Until then each update needs an uninstall, which deletes the saved match | Q | Closed |
| 8 | Play one solo match on the phone to the match result screen and tell Claude the result. This shows the first `Done when` | Q | Open step |

## Decision records

No decision passes the test for a new record. The decisions that are hard to reverse are already in the architecture spine: the engine as the only writer (AD-1), one table loop (AD-4), full snapshots with the finished tricks in the game state (AD-5), the session interface for screens (AD-6), and the JSON forms with schema versions (AD-8). The screen decisions of story 1.5 are easy to reverse and stay in the plan.

## Acceptance verdict

**accepted-with-open-items**, against declared criteria (`Done when` of the epic file), by Q's decision.

Read by the criteria alone, the epic is not accepted yet: the first criterion is not shown. Q knows this, answered the open question below with "not yet", and decided on 2026-12-22 to go on with E02 ("merge when fixed and continue", then the answers for E02). Action item 8 tracks the missing match.

| Done when | Evidence | Met |
|-----------|----------|-----|
| A player finishes a solo match against 3 random bots on an Android phone | Q played the APKs of PR 4, 5 and 6 and wrote "works" and "good". Q on 2026-12-22: no match has reached the result screen yet | Not shown yet |
| The simulation runs 1,000 bot-only matches with no crash, in CI on each change to a package | `.github/workflows/ci.yml:71`; job `packages` green on `ebee780` | Yes |
| The tests of the rules engine cover each section of the rule reference | Test groups E01-REQ-01 to 18 in `round_test.dart`, `combination_test.dart` and `match_test.dart`; the review of 1.1 added the two rules that were missing in the reference | Yes |
| A solo match continues after the app was closed | Tests of story 1.4; Q's test of the APK of PR 5 | Yes |
| Every text of the screens exists in English and in German | `app/test/l10n_test.dart`; CI fails when `l10n_untranslated.json` names a key (`ci.yml:93`) | Yes |

Open items that stay tracked: R1, R2, R3, S3 and S5 in the deferred work file, and action items 1, 2 and 8.

## Open questions

None is open. Q answered on 2026-12-22:

- No match on the phone has run to the result screen yet (action item 8).
- The iOS compile check runs only when the iOS project or a pubspec file changes (action item 5).
- The stable APK signing key stays in E04 (action item 7).

## Assumptions

- The epic reference resolved from the slug `epic-rules-engine-and-solo-match` in the invocation.
- Story 1.5 counts as finished: its plan is `built`, and Q approved the merge of PR 6 for the moment CI is green. PR 6 was open when this was written, and its iOS compile check was still waiting for a runner.
- The verdict was a machine verdict when the run ended. Q's answers arrived after it; the sections Acceptance verdict, Action items and Open questions hold them.
- The review across the whole epic diff was narrowed to the 4 points under "Review across the stories", because each story already had a review by a reader with no context. The duplication and pattern views were narrowed as stated there.
- Action items 3 to 7 are proposals. Nothing was applied: no ticket status changed and no tree file was edited besides this document.

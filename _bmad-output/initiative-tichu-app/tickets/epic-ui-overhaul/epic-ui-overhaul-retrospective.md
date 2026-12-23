---
epic: epic-ui-overhaul
date: 2026-12-23
verdict: accepted-with-open-items
criteria: declared
headless: true
---

# Retrospective: UI and UX overhaul (E05)

## Epic summary

The spec is [the epic file](epic-ui-overhaul.md) with [DESIGN.md](design/DESIGN.md) and [EXPERIENCE.md](design/EXPERIENCE.md). All 7 stories are on master (`201da81`). Q tried the APK of PR 20 on the phone and wrote on 2026-12-23: "looks and feels good. merge".

### Tickets

When the retrospective ran, `tickets.py status` gave 7 tickets with `status: built` and `state: review`. None was unfinished. They were set to done after it.

| Ref | Ticket | Requirements | Range | Merged with |
|-----|--------|--------------|-------|-------------|
| 5.1 | [The app has its own cards on a wooden table](tickets/story-the-app-has-its-own-cards-on-a-wooden-table.md) | E05-REQ-21 to 24 | `5d83044..8576850` | PR 14, `772f19a` |
| 5.2 | [The match screen shows the whole trick](tickets/story-the-match-screen-shows-the-whole-trick.md) | E05-REQ-25 to 30 | `8576850..24dc61e` | PR 15, `0705f76` |
| 5.3 | [Questions and big moments happen on the table](tickets/story-questions-and-big-moments-happen-on-the-table.md) | E05-REQ-31 to 34 | `24dc61e..87a538f` | PR 16, `5a947ba` |
| 5.4 | [Cards move and the phone vibrates at the player's turn](tickets/story-cards-move-and-the-phone-vibrates-at-the-players-turn.md) | E05-REQ-35 to 38 | `87a538f..a93d944` | PR 17, `c604d1b` |
| 5.5 | [The player looks up tricks and scores and plays again](tickets/story-the-player-looks-up-tricks-and-scores-and-plays-again.md) | E05-REQ-39 to 43 | `a93d944..622ac02` | PR 18, `59e5558` |
| 5.6 | [Home, the choice of the bots and the reports have the new look](tickets/story-home-the-choice-of-the-bots-and-the-reports-have-the-new-look.md) | E05-REQ-44 | `622ac02..50ea3e4` | PR 19, `270e3a0` |
| 5.7 | [The player sorts the hand](tickets/story-the-player-sorts-the-hand.md) | E05-REQ-45 | `50ea3e4..c838c2b` | PR 20, `201da81` |

Each range is one commit, except the first, which also holds the commit of the design. The plans of 5.5 to 5.7 name a branch as `baseline_revision`, not a commit. Their ranges come from the order of the commits on master. The epic changed 58 files under `app/` and `packages/`, with 7,096 added and 3,360 deleted lines.

### Trace

`tickets.py trace` at `201da81`:

- 25 requirements declared (E05-REQ-21 to 45), 0 uncovered, 0 dangling.
- 4 invariants declared (INV-1, 2, 3, 7), 0 dangling. The epic declares no OKR.
- `clean` is false. The plans of 5.2, 5.4 and 5.5 do not name E05-REQ-26, 28, 29, 37 and 40, and the plans of 5.4 and 5.7 do not name DESIGN.md. See S1.

### Evidence inventory

| Evidence | State |
|----------|-------|
| Epic file, 7 story files, 7 plans with their review triage | Available. For this document the epic file, the triages and the verification sections were read again |
| `git_evidence.py` for the 7 ranges | Run; no merge inside a range |
| CI runs of the 7 stories | Read through the GitHub API |
| CI run of master after the merges (51417181599) | Still running when this was written |
| Previous retrospective (E02) | Read on the branch of PR 13, which is not merged yet |
| Session logs | Partly available: Q's messages in full, the build of the stories as a summary |

## Findings

### Architecture delta

Checked with a search over the imports in `app/lib` and the diff of `packages/`. No dependency tool was run.

- **A1, clean.** The same 5 files of the app import `tichu_bots` as before the epic. No screen got a new way around the session (AD-6). Accept.
- **A2, changed.** The epic changed `packages/` only for the scores of each round: `GameState.rounds` and `SeatView.rounds`, with the engine schema raised from 2 to 3 (`packages/tichu_engine/lib/src/json.dart:9`). AD-8 has no migration, so the app deletes a match that an older build saved and tells the player. Accept.

### Size growth

- **G1.** `app/lib/match/match_screen.dart` grew from 626 to 842 lines over 5 stories. It holds the buttons, the exchange, the questions and the messages; the method `_buttons` alone has about 110 lines. E03 adds its own states to this screen. Defer to E03: split it when the first table story touches it.
- **G2.** `app/lib/level_screen.dart` went from 576 to 545 lines. The retrospective of E02 named it as too large. Accept.

### Duplication and pattern divergence

- **D1, solved.** The doubled menus for limits and target points (D1 of the E02 retrospective) are now one widget, `_Choice`, in `level_screen.dart`.
- **D2, clean.** The colours are in `app/lib/look.dart`. The one colour outside it is a fully transparent barrier (`app/lib/match/seat_panel.dart:259`). All sheets open through `showPaper`, except the bot information, which opens beside its seat (`seat_panel.dart:257`). Accept.

This was a search for colours, fonts and sheets. Nobody read the whole diff for doubled logic.

### Spec against implementation

- **S1.** Each of the 5 requirement ids that a plan leaves out has a test that names it (`who_played_what_test.dart`, `match_screen_test.dart`, `motion_test.dart`, `scores_test.dart`). The gap is in the plans only. Accept.
- **S2.** No test names E05-REQ-24 (landscape) or E05-REQ-34 (questions on paper). Landscape is set in `app/lib/main.dart`, the Android manifest and `Info.plist`. The 3 questions open through `showPaper` (`match_screen.dart:139`, `170`, `200`). Accept.
- **S3.** While the last trick of a round lies on the table, for 1.3 s, "Scores" already holds the new round and the line at the top does not (triage of 5.5). Accept.
- **S4.** The row "Search, strong" says "Like Search, with more time". The player can change the limits so that this is false (triage of 5.6). The match result and the bot report also still name a level without its limits, as S4 of the E02 retrospective says. Defer to E04.
- **S5.** The app does not save the own order of the hand, and no button sorts the hand again. E05-REQ-45 asks for neither. Accept.
- **S6.** A screen reader cannot move a hand card (triage of 5.7). The sorted hand stays usable without it. Defer.

### Review across the stories

Each story had one quick review by a second reader, 59 findings in all: 10, 8, 11, 9, 8, 7 and 6. The triages say which were fixed and which were left. No story had a thorough review, and nobody reviewed the 7 stories as one change.

The most serious finding of story 5.7: a card fell out of the finger when the buttons above the hand changed, for example at the player's own turn. The reviewer found it, not a test. It has a test now (`hand_order_test.dart`).

### Process

- **P1.** The first round of mock-ups showed 4 finished styles with no talk before them, and Q rejected all 4. The second round asked one short question at a time, showed small sketches and offered options to pick from. Q approved it with one change: the word "Bomb" stands close to its player.
- **P2.** One branch for each story, stacked on the one before, let the build go on while Q was away. Q then tested one APK with all 7 stories. The merges went in order, and the tree of master is the tested tree.
- **P3.** The iOS job of CI ended as "cancelled" for PR 16, 18, 19 and 20, after 15 minutes with no free Mac runner. It last passed on PR 17.
- **P4.** `layout_test.dart` alone takes about 110 s, because of the tests at the largest text size.

## Behavior verification

- App tests: 332 pass on the branch of story 5.7, and `flutter analyze` is clean. Package tests at story 5.5, the last one to change a package: engine 255, bots 106, table 140, all pass.
- CI passed `packages`, `app` and `android` for all 7 PRs. The `android` job builds the release APK and fails when it asks for the INTERNET permission.
- Q used the APK on an Android phone.
- Not exercised: the app on an iPhone. The iOS build of stories 5.5 to 5.7 was not compiled either. No file in `app/ios` and no pubspec changed in them.

## Previous-retro follow-through

From the retrospective of E02 (`epic-bot-ladder-retrospective.md`, in PR 13), Action items:

| # | Item and owner | Landed |
|---|----------------|--------|
| 1 | Play the 10 matches of OKR-3 and count the wins of the bot pair (Q) | No evidence found |
| 2 | Ladder run for the levels of the app (Claude) | Closed in E02, in PR 13 |
| 3 | Set the 9 tickets of E01 and E02 to done (Claude) | In PR 13, not on master yet |
| 4 | Carry S4, S6, G2 and D1 into E04 and E05 (Sofia) | Partly. D1 is solved and G2 is smaller (story 5.6). The epic file of E04 names the target points and the bot choice, but not the limits, so S4 and a part of S6 are still open |
| 5 | A quick review for an addition that comes after the review, when it changes a package (Claude) | No such addition in this epic |
| 6 | Ship a number that depends on the speed of the phone as a setting (Claude) | No such number in this epic |
| 7 | Carry R1 and S5 of the E01 retrospective into E03 (Sofia) | Not checked here: the plan of E03 is in another branch |

## Action items

| # | Action | Owner | Kind |
|---|--------|-------|------|
| 1 | Split `match_screen.dart` before or with the first story of E03 that changes it (G1) | Claude, in E03 | Proposed |
| 2 | Carry into E04: the limits beside the level on the result and the report, and the text "with more time" (S4), and the stored choice of levels, limits and target points (S6 of E02) | Sofia, when E04 is sliced | Proposed |
| 3 | Get one green iOS build of master when a Mac runner is free (P3) | Claude | Open step |
| 4 | Start the design of a new screen with short questions and small sketches, not with finished pictures (P1) | Claude | Process |
| 5 | Write the commit into `baseline_revision` of a plan, not the branch | Claude | Process |

## Decision records

None proposed. The epic file and the 2 design files already hold Q's choices, and AD-8 covers the new schema version.

## Acceptance verdict

**Accepted with open items.** The criteria are declared in the epic file, and no ticket is unfinished.

| Done when | Evidence |
|-----------|----------|
| Q has approved the design of every screen before the first story | Met: "I like. only: put the "Bomb" words close to the playing player. build now" |
| Q plays one solo match on the phone and can name each play of the trick from the screen | Met as far as recorded: Q tried the APK and wrote "looks and feels good". Q did not speak about this point. Tests cover it (E05-REQ-25) |
| No result screen shows played cards | Met: tests of E05-REQ-42 |
| Q sees which seat gave each exchange card | Met by tests (E01-REQ-47); Q did not speak about it |
| The app selects the other cards of the only legal play | Met: tests of E01-REQ-48 |
| Q accepts images of every screen in both languages, on a small and a large phone | Partly recorded: images were rendered in English at 800 x 360 and in German at 568 x 320, and Q accepted the app on their own phone. Q did not speak about the German images. No image shows a phone larger than 800 x 360. Only the tests of the pile and of the bomb moment use a larger size (915 x 412); the layout tests stop at 800 x 360 |
| The release APK asks for no INTERNET permission | Met: the `android` job of CI |

The open items are the iOS build and the points for E03 and E04. None of them blocks the epic.

## Open questions

- None that would change the verdict.

## Assumptions

- "looks and feels good. merge" counts as Q's acceptance of the look on the phone. The verdict itself is a proposal by Claude, and Q can change it.
- The 5 action items are proposals. No other ticket or epic file was changed.
- The 7 tickets were set to done as at the end of E01 and E02.

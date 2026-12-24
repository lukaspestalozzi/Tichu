---
epic: epic-app-shell
date: 2026-12-24
verdict: rejected
criteria: declared
headless: true
---

# Retrospective: App shell (E04)

## Epic summary

The spec is [the epic file](epic-app-shell.md). All 3 stories are on master (`cf4dbc0`). Nothing of this epic has run on a phone. Q wrote on 2026-12-24: "cant test yet. but merge and continue. i will test everything at the end".

The verdict in the frontmatter reads `rejected`. It means "not accepted yet": no check failed, but 5 of the 6 lines of "Done when" need a phone and nobody has held one. See [Acceptance verdict](#acceptance-verdict).

### Tickets

`tickets.py status` gives 3 tickets with `status: built` and `state: review`. None is unfinished (`pending_tickets` is empty). They stay at `built` until Q's phone tests.

| Ref | Ticket | Requirements | Range | Merged with |
|-----|--------|--------------|-------|-------------|
| 4.1 | [The app remembers the match choices and the player after a restart](tickets/story-the-app-remembers-the-match-choices-and-the-player-after-a-restart.md) | E04-REQ-01 to 08 | `53546d0..64f1ad3` | PR 27, `b248d81` |
| 4.2 | [A player sets the language, the memory helper and the name, and reads the app log](tickets/story-a-player-sets-the-language-the-memory-helper-and-the-name-an.md) | E04-REQ-09 to 20, 26 to 28 | `64f1ad3..ed834cd` | PR 28, `4880e56` |
| 4.3 | [An update installs over the old app](tickets/story-an-update-installs-over-the-old-app.md) | E04-REQ-21 to 25 | `ed834cd..cf4dbc0` | PR 30, `cf4dbc0` |

Each range runs from the baseline of its plan to the baseline of the next plan. The last range ends at the merge of PR 30 and is inferred. Each range holds the plan commit, one commit of code (story 3 has a second one for the CI step) and the merge. The epic changed 47 files under `app/`, `.github/` and `docs/`, with 3,924 added and 211 deleted lines. 2,477 of the added lines are tests. No file under `packages/` changed.

### Trace

`tickets.py trace` at `cf4dbc0`:

- 28 requirements declared (E04-REQ-01 to 28), 0 uncovered, 0 dangling.
- 2 invariants declared (INV-2, INV-7), 0 dangling. The epic declares no OKR.
- `clean` is true. Each plan names all requirements and all context files of its story.

### Evidence inventory

| Evidence | State |
|----------|-------|
| Epic file, 3 story files, 3 plans with their review triage | Available and read |
| `git_evidence.py` for the 3 ranges | Run. 3 merges, all measured. One binary file (`sideload.jks`) has no line count |
| CI runs of the 3 pull requests | Read through the GitHub API, with the log of the `android` job of PR 30 |
| CI run 65 of master after the merge of PR 30 | All jobs passed; `ios` did not run |
| Previous retrospective (E03) | None. It waits for Q's device tests. The points that the retrospectives of E02 and E05 handed to this epic are checked below |
| Entries of `deferred-work.md` that name E04 | Read: 3 entries, all marked resolved |
| Session logs | Partly available: Q's messages in full, the build of the stories as a summary |
| Anything on a phone | Missing |

## Findings

### Architecture delta

Checked with a search over the imports in `app/lib`. No dependency tool was run.

- **A1, clean.** No file in `app/lib/match/` imports the settings or the storage (AD-6). The match screen gets the switch of the memory helper as a value from the home screen (`MatchScreen(memoryHelper:)`). A test reads the imports of `lib/match` (`app/test/settings_app_test.dart:549`). Accept.
- **A2, clean.** `shared_preferences` is still imported by `app/lib/storage.dart` only. The settings and the player record are JSON with schema 1 (AD-8). The old keys `player_id` and `player_name` are not moved, as the Boundaries of the epic say. Accept.
- **A3.** The test of A1 looks for the names `settings.dart` and `storage.dart` only. A match file that imported `player.dart` or `saved_match.dart` would pass it. No match file does today. Defer.

### Size growth

- **G1.** `app/lib/home_screen.dart` grew from 457 to 559 lines. It now waits for the stores, opens the settings and passes the memory helper to 3 kinds of match. It is still readable. Accept.
- **G2.** `app/lib/match/match_screen.dart` has 960 lines, 8 more than before the epic. The retrospective of E05 asked for a split in E03 (its action item 1). The file is larger than then. This is a point for the E03 retrospective. Defer.
- **G3.** The new files are small: `settings.dart` 312 lines, `settings_screen.dart` 357, `log_screen.dart` 148, `build_number.dart` 13.

### Duplication and pattern divergence

- **D1, clean.** The settings screen reuses the name sheet of the tables (`showNameSheet(context, initial:)`) and the sheet and text styles of `look.dart` and `match/styles.dart`. The reviewer of the whole epic found no text outside the 2 arb files and no key that exists in one language only.
- **D2.** The link test keeps its own log and its own entry on the home screen beside the new app log. The epic file says so on purpose, until Q's device tests. Accept.

Nobody read the whole diff for doubled logic line by line. The review across the stories looked at the boundaries.

### Spec against implementation

- **S1.** The match choices are stored and shown on "Who sits where?" and not on the settings screen. The Outcome of the epic and the PRD say "in one place". Q was asked on 2026-12-24 (question 3) and did not answer. The build follows the assumption in the epic file. Open question for Q.
- **S2.** With the memory helper off, the sheet "Tricks" shows the last trick only and has no "What is still out?" (E04-REQ-15). Q was asked (question 4) and did not answer. Open question for Q.
- **S3.** E04-REQ-23 holds with no change of code: Q chose to keep the app ids. CI checks the Android id in the APK. Nothing checks the iPhone id, which stands in `app/ios/Runner.xcodeproj/project.pbxproj:386`. An iPhone build for friends is a non-goal. Accept.
- **S4.** E04-REQ-24: CI proves that the APK sets `allowBackup` to false and names a file of rules. It does not prove what the rules say. The file has 29 lines and 2 reviews read it. Accept.
- **S5.** E04-REQ-22 (an update keeps every stored value) has no proof. CI proves its 2 conditions: the same key and a version code that rises with each run. The rest needs a phone.

### Review across the stories

Each story had one quick review by a second reader, 21 findings in all: 8, 5 and 8. Of these, 14 were fixed, 6 rejected and 1 deferred. For this retrospective one more reader reviewed the 3 stories as one change, with weight on the places where 2 stories meet. That reader found no serious defect. Each point below was checked again against the file it names.

- **R1.** No test proves that "Start match" keeps the stored language. `Settings.withMatchChoices` copies the language (`app/lib/settings.dart:155`). The reviewer set it to null in a copy of the repository, and 118 tests of the settings still passed. The behaviour is right today. Fix now: one test.
- **R2.** When the read of the settings fails or takes longer than 5 s, the app uses the first-start values. One tap on a switch of the settings screen then stores them over the old language and the old match choices (`app/lib/settings.dart:294`). The triage of story 1 accepted this for "Start match"; story 2 added a second place to write. No screen says that the values are not the stored ones. Defer.
- **R3.** An unreadable player record is deleted, and the phone gets a new player id with no name (`app/lib/player.dart:108`). The record for the rejoin offer stays. The home screen then offers "Back to the table", the join does not start without a name, and the host does not know the new id. This also happens on every phone at the first change of the schema of the player record. Defer: delete the rejoin record together with the player record.
- **R4.** The build number is the run number of GitHub, which counts for each workflow file. If `ci.yml` is renamed or the `android` job moves to another file, the count starts at 1 again and Android refuses each later APK as older. The CI check compares the APK with the same number and cannot see it. Fix now: a comment in `ci.yml` at the build step.
- **R5.** E04-REQ-17 says "creates or joins". The test covers "creates". Both use `TableController.open`, which reads the name each time. Accept.

Checked and clean, by the same reader: 2 writers of the settings record (each save starts from the newest value, and the writes keep their order); the memory helper for a new match, a continued match, "Play again", the host and the joiner of a table; the name on the settings screen against the name a table holds; the language change with the home screen under the settings screen; the buttons of the home screen while a store still loads.

### Process

- **P1.** The new CI step of story 3 could not run before the pull request: the build machine has no Android SDK. Its check of the certificate looked for a line form that `apksigner` does not print for this APK (`Signer #1 certificate SHA-256 digest:` against `V2 Signer: certificate SHA-256 digest:`). The APK was signed with the right key, and the step failed all the same. The form was written from memory. One more CI round, commit `2a33212`.
- **P2.** The first run of the `android` job of PR 30 failed before Gradle read the app: Maven Central answered "429 Too Many Requests". The one re-run got through. The job has no cache for Gradle.
- **P3.** Q got 4 questions in one batch and answered the 2 that blocked story 3. Stories 1 and 2 were built on the assumptions for the other 2 (S1, S2), as the story files say. No work waited.
- **P4.** The commits of story 2 were moved onto master after PR 27 merged, and the `baseline_revision` of its plan named a commit that no longer existed. The commit of story 3 corrected it.
- **P5.** The full app suite has 958 tests and takes about 6.5 minutes on the build machine.

## Behavior verification

- App tests: 958 pass on the branch of story 3 before its review patches, and the files of the patches pass after them. `flutter analyze` is clean. The `app`, `packages` and `android` jobs of CI passed on the head of each pull request and on master after the merge (run 65).
- The `android` job built the release APK of PR 30 (run 64) and read it back: the certificate is `87a398ee…2004c`, the one of `sideload.jks`; the package is `dev.tichu.tichu_app` with version code 64; `allowBackup` is false and the manifest names the rules.
- Not exercised: the app on any phone. That covers the install of a later APK over an earlier one, the settings and the language on a real phone, the clipboard, and the backup of the phone.
- Not exercised: an iPhone build. The `ios` job did not run for any of the 3 pull requests, because no file under `app/ios` and no pubspec changed.

## Previous-retro follow-through

The previous epic in the build order is E03, and it has no retrospective file yet: it waits for Q's device tests. So there is no list to follow from it. The items that the retrospectives of E02 and E05 addressed to E04:

| Item and owner | Landed |
|----------------|--------|
| E05, action item 2: the limits beside the level on the result and the report, and the text "with more time" (Sofia, when E04 is sliced) | Yes. E04-REQ-27 and 28, story 2 (`app/lib/match/texts.dart`, `bot_report.dart`; tests in `bot_report_test.dart`) |
| E05, action item 2, second half, from S6 of E02: the stored choice of levels, limits and target points | Yes. E04-REQ-01 and 02, story 1 (`app/lib/settings.dart`; `settings_app_test.dart`) |
| E05, action item 5: write the commit into `baseline_revision`, not the branch (Claude) | Yes, in all 3 plans. One went stale after a rebase, see P4 |
| E05, action item 1: split `match_screen.dart` in E03 (Claude) | No. 960 lines today, see G2 |
| E05, action item 3: one green iOS build of master (Claude) | No evidence found in this epic |

## Action items

| # | Action | Owner | Kind |
|---|--------|-------|------|
| 1 | Phone round for this epic: the 5 lines of "Done when" that need a phone. One uninstall before the first APK with the new key, then a later APK over it | Q | Open step |
| 2 | Add a test: the stored language is still there after "Start match" (R1) | Claude | Proposed |
| 3 | Add a comment at the build step of `ci.yml`: the build number is the run number of this workflow file, so a rename needs an offset (R4) | Claude | Proposed |
| 4 | Put R2 and R3 into `deferred-work.md` | Sofia | Proposed |
| 5 | Answer questions 3 and 4 of 2026-12-24 (S1, S2), best after the phone round | Q | Open question |
| 6 | Print the raw output of a tool in CI and read it before a check depends on its form (P1) | Claude | Process |
| 7 | Set the 3 tickets to done after the phone round | Sofia | Open step |

## Decision records

One proposed, not written:

- **The key that signs the release APK is public.** Plan of story 3, commit `65e82db`, E04-REQ-21. Q chose on 2026-12-24 ("1a") a key file in the public repository with its password beside it, over 3 secrets in the settings of the repository. The reason in the plan: an update shall install over the old app, and the key proves nothing about who built an APK. It is hard to reverse, because every installed app needs an uninstall when the key changes. It surprises a reader, because a key with its password in a public repository looks like a leak. The comment in `app/android/app/build.gradle.kts` and the Notes of the epic file say the same. A record `adr-public-sideload-key.md` beside the key would add the trade-off in one place. Q decides.

No other decision passes the test. AD-8 covers the old keys that are not moved, and the epic file holds the choice of the app ids.

## Acceptance verdict

**Rejected, in the sense of "not accepted yet".** The criteria are declared in the epic file, and no ticket is unfinished. No check failed. The rule of this workflow is that an epic counts as accepted only when the evidence shows its criteria, or when a person decides. 5 of the 6 criteria name a player with a phone, and the fifth has no other proof at all.

| Done when | Evidence |
|-----------|----------|
| A player sets up a solo match, closes the app, opens it again and finds the same bot levels, limits and target points | By widget tests with a new app on the same storage (`settings_app_test.dart`). Not on a phone |
| A player changes the language: every screen shows it at once and after a restart | By widget tests (E04-REQ-12, 26). One gap: R1. Not on a phone |
| A player switches the memory helper off, and "Tricks" of the next match shows the last trick only | By widget tests (E04-REQ-15). Not on a phone |
| A player reads the app log on the phone and pastes its copy into another app | By widget tests with a test clipboard (E04-REQ-18 to 20). Not on a phone |
| Q installs the APK of a later CI run over an earlier one with no uninstall, and the saved match is still there | Not shown. CI proves the same key and a rising version code |
| No screen shows a text that exists in only one language | Met: `l10n_test.dart`, and both arb files hold the same keys |

After the phone round, Q's word decides. If the 5 lines hold on the phone, the verdict becomes accepted with open items (R2, R3, the 2 open questions).

## Open questions

- Do the match choices also belong on the settings screen (S1)? A yes adds a story.
- With the memory helper off, shall "Tricks" show the last trick or nothing (S2)?
- Does Q want the decision record on the public key?

## Assumptions

- The epic of the invocation, "epic-app-shell (E04)", is the folder `tickets/epic-app-shell`.
- The retrospective ran before the phone round, because Q tests everything at the end. The retrospective of E03 still waits for the device tests, because nearly all of its criteria are device tests.
- The machine verdict `rejected` was rendered with no decision of Q. It names missing evidence, not a failure.
- The review across the stories was one reader with the 3 code lenses in one pass, not the full `bmad-review` with one reader for each lens. The stakes are a hobby app and each story had its own review.
- The 7 action items and the decision record are proposals. No ticket, plan, story or epic file was changed, and no status was set.

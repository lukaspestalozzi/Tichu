---
type: epic
title: "E04: App shell"
parent: initiative-tichu-app
covers: [CAP-7]
okrs: []
invariants: [INV-2, INV-7]
sources:
  - _bmad-output/initiative-tichu-app/initiative-tichu-app.md
  - _bmad-output/initiative-tichu-app/prd-tichu-app/prd-tichu-app.md
  - _bmad-output/initiative-tichu-app/deferred-work.md
  - _bmad-output/initiative-tichu-app/tickets/epic-bot-ladder/epic-bot-ladder-retrospective.md
  - _bmad-output/initiative-tichu-app/tickets/epic-ui-overhaul/epic-ui-overhaul-retrospective.md
companions:
  - _bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md
  - _bmad-output/initiative-tichu-app/tickets/epic-ui-overhaul/design/DESIGN.md
  - _bmad-output/initiative-tichu-app/tickets/epic-ui-overhaul/design/EXPERIENCE.md
after: []
refined: true
risk: medium
---

# E04: App shell

## Description

The settings and the two languages. The epic builds on the screens of E01 and E03, in the look of E05.

## Outcome

A player sets target points, bot choice and language in one place.

## Invariants

- **INV-2 — Declared bot information:** The app shall show to the players which information each bot can access.
- **INV-7 — Two languages:** The app shall show every user-visible text in English and in German.

## Requirements

The words of this section: the match choices are what the player chooses on "Who sits where?": the bot level of each bot seat, the deal limit and the time limit of each search level, and the target points. The settings are the language, the switch of the memory helper and the match choices. The first-start values are the phone language, the memory helper switched on, "Rules" at each bot seat, the preset limits of the search levels and 1,000 target points. The stored values of the app are the settings, the player record, the saved match and the record for the rejoin offer. A stored value is unreadable when it is no JSON of its form, carries another schema version or holds a value outside its range. The player record is the player id and the player name. The app log is the list of log lines that the app keeps in memory.

Story 1 stores what the app forgets today when it closes. Story 2 builds the settings screen and the screen of the app log. Story 3 makes an update install over the old app, and waits for 2 answers of Q.

- **E04-REQ-01 — Stored match choices:** WHEN the player taps "Start match" on "Who sits where?", the app shall store the match choices of the screen.
- **E04-REQ-02 — Match choices after a restart:** WHEN the player opens "Who sits where?", the app shall show the stored match choices.
- **E04-REQ-03 — First start:** WHILE the storage holds no settings, the app shall use the first-start values.
- **E04-REQ-04 — Limits at a table:** WHEN the host player opens a Bluetooth table, the app shall offer the bot levels with the stored limits.
- **E04-REQ-05 — Schema version:** The app shall store the settings and the player record as JSON with a schema version.
- **E04-REQ-06 — Unreadable settings:** IF the stored settings are unreadable, THEN the app shall delete them and use the first-start values.
- **E04-REQ-07 — Unknown level:** IF the stored match choices names a bot level that the app does not offer, THEN the app shall use "Rules" for that seat.
- **E04-REQ-08 — Unreadable player record:** IF the stored player record is unreadable, THEN the app shall delete it and make a new player id with no name.
- **E04-REQ-09 — Stored at the change:** WHEN the player changes a setting on the settings screen, the app shall store the settings.
- **E04-REQ-10 — Way to the settings:** The home screen shall offer a way to the settings screen.
- **E04-REQ-11 — Language choice:** The settings screen shall let the player choose between the phone language, English and German.
- **E04-REQ-12 — Language at once:** WHEN the player chooses a language, the app shall show every text in that language from the next frame on.
- **E04-REQ-13 — Phone language:** WHILE the choice is the phone language, the app shall show German on a phone set to German and English on every other phone.
- **E04-REQ-14 — Memory helper switch:** The settings screen shall let the player switch the memory helper on and off.
- **E04-REQ-15 — Memory helper off:** WHILE the memory helper is off, the sheet "Tricks" shall show the last finished trick only.
- **E04-REQ-16 — Player name:** The settings screen shall let the player change the player name under the rules of the name sheet.
- **E04-REQ-17 — New name at a table:** WHEN the player creates or joins a table after a change of the name, the app shall use the new name.
- **E04-REQ-18 — App log:** The settings screen shall lead to a screen that shows the lines of the app log with the newest line in view.
- **E04-REQ-19 — Copy log:** WHEN the player taps "Copy log", the app shall put every line of the app log on the clipboard and say that it did.
- **E04-REQ-20 — Copy fails:** IF the clipboard refuses the text, THEN the app shall say that the log was not copied.
- **E04-REQ-21 — One signing key:** The CI shall sign the release APK of every run with the same key.
- **E04-REQ-22 — Update in place:** WHEN a player installs the APK of a later CI run over an earlier one, the phone shall keep every stored value of the app.
- **E04-REQ-23 — App id:** The Android app and the iPhone app shall carry the app id that Q names.
- **E04-REQ-24 — No phone backup:** The Android app shall keep its stored values out of the backup of the phone.
- **E04-REQ-25 — Build number:** The settings screen shall show the number of the CI run that built the app.
- **E04-REQ-26 — Settings at the start:** WHEN the app starts, the app shall use the stored language and the stored switch of the memory helper.
- **E04-REQ-27 — Limits on the result:** The match result and the bot report shall name the deal limit and the time limit of each search bot beside its level.
- **E04-REQ-28 — True level text:** The line of a search level on "Who sits where?" shall hold for every pair of limits that the player can choose.

## Story Coverage Matrix

| Story | Chunky Vertical Slice | Requirements Covered | Binding Invariants | OKRs Moved |
| --- | --- | --- | --- | --- |
| **S1** | The app remembers the match choices and the player after a restart | E04-REQ-01 to E04-REQ-08 | INV-7 | none |
| **S2** | A player sets the language, the memory helper and the name, and reads the app log | E04-REQ-09 to E04-REQ-20, E04-REQ-26 to E04-REQ-28 | INV-2, INV-7 | none |
| **S3** | An update installs over the old app | E04-REQ-21 to E04-REQ-25 | INV-7 | none |

## Done when

- A player sets up a solo match, closes the app, opens it again and finds the same bot levels, limits and target points on "Who sits where?".
- A player changes the language on the settings screen: every screen shows the new language at once and after a restart.
- A player switches the memory helper off, and the sheet "Tricks" of the next match shows the last trick only.
- A player reads the app log on the phone and pastes its copy into another app.
- Q installs the APK of a later CI run over the one of an earlier run with no uninstall, and the saved match is still there.
- No screen shows a text that exists in only one language.

## Boundaries

- Non-goal: statistics, match history, tutorial, hints.
- Non-goal: a release in a store, and an iPhone build that a friend can install. Both need the Apple Developer Program or a store account, which Q has not decided.
- Non-goal: settings that change inside a running match. The settings screen opens from the home screen.
- Non-goal: the backup of an iPhone. No friend can install the iPhone app yet, so only the Android backup is closed (E04-REQ-24).
- Non-goal: a move of the old stored player id and player name into the new record. The first APK with the stable key needs one uninstall, which deletes them.
- Touch point: solo screens and match choices — owner: epic-rules-engine-and-solo-match.
- Touch point: table screens — owner: epic-bluetooth-table.
- Touch point: the look of the app and the card faces — used; owner: epic-ui-overhaul.

## References

- parent — _bmad-output/initiative-tichu-app/initiative-tichu-app.md, section Capabilities
- prd — _bmad-output/initiative-tichu-app/prd-tichu-app/prd-tichu-app.md, section Epic map (E04)
- architecture — _bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md, section Consistency conventions (User-visible text, Storage, Logging, Match setup), AD-6, AD-8
- design — _bmad-output/initiative-tichu-app/tickets/epic-ui-overhaul/design/DESIGN.md
- design — _bmad-output/initiative-tichu-app/tickets/epic-ui-overhaul/design/EXPERIENCE.md, sections Screens and Words
- retrospectives — _bmad-output/initiative-tichu-app/tickets/epic-bot-ladder/epic-bot-ladder-retrospective.md (findings S4, S6) and _bmad-output/initiative-tichu-app/tickets/epic-ui-overhaul/epic-ui-overhaul-retrospective.md (finding S4, action item 2)
- deferred work — _bmad-output/initiative-tichu-app/deferred-work.md, the entries that name E04 (the app log with no screen, the stored player id in a phone backup, the player id and name with no schema version)

## Notes

- Decision: 2026-12-23. The look of the app and the card faces moved to epic-ui-overhaul (E05), which Q asked for on that day.
- Decision: 2026-12-22. Q: the settings screen of this epic gets the switch for the memory helper of the match screen (finished tricks and played cards, E01-REQ-43). Until the settings screen exists, the memory helper is always on.
- Decision: 2026-12-24. The epic is refined with no epic PRD and no own UX design, at hobby stakes: the PRD, the spine, the design files of E05 and the items that E01, E02, E03 and E05 handed over settle what the app shell does. Q is away and said on that day "merge and continue. i will test everything at the end".
- Decision: 2026-12-24. Three stories in one lane: the stored settings, the settings screen with the app log, the update in place. Story 3 shares only the line with the build number (E04-REQ-25) with the settings screen of story 2, so it comes last.
- Decision: 2026-12-24. The 2 points that the retrospectives of E02 and E05 handed to this epic (finding S4: the limits beside the level on the match result and the bot report, and the text "Like Search, with more time") are E04-REQ-27 and E04-REQ-28 of story 2.
- Source conflict: the Outcome and the PRD say "in one place" for target points, bot choice and language. Q put the target points (2026-12-23: "add the possibility to set the target points when creating a new match") and the limits (2026-12-23: "Add it to the game setup workflow") on "Who sits where?". The spine says the same as the PRD (convention "Match setup": "The settings screen writes the defaults"), and its word "match setup" means the engine object with the seed and the target points, so this epic says "match choices". This refinement keeps the match choices on "Who sits where?" and stores them; the settings screen gets the language, the memory helper and the name. Asked of Q on 2026-12-24. Story 1 holds under both answers: the app stores the match choices and "Who sits where?" shows them in either case; the answer decides only whether story 2 shows them on the settings screen too.
- Assumption: the match choices are stored at "Start match", as the app remembers them today while it runs, and not at each tap on "Who sits where?" (E04-REQ-01). "Play again" stores nothing: its match has the bots and the target points of the match that ended.
- Assumption: the lines of the app log are English on every phone. They come from the packages and are for the person who reads a fault; the title and the buttons of the log screen are in both languages (INV-7).
- Assumption: unreadable settings are replaced with no text for the player; a line in the app log says it (E04-REQ-06). With the memory helper off, the sheet "Tricks" has no way to an earlier trick and no "What is still out?" (E04-REQ-15). A player with a new player record is asked for the name at the next table (E04-REQ-08). A saved match that is dropped still tells the player, as E01 built it.
- Assumption: with the memory helper off the player still looks back at the last trick, which Q chose for E05; the earlier tricks and "What is still out?" go (E04-REQ-15). Asked of Q on 2026-12-24.
- Assumption: the setting of the memory helper is that of the phone, also at a Bluetooth table: each player decides for the own screen.
- Assumption: the app log has its screen in every build, not only in a debug build as the spine says: Q and friends test with the release APK. The log holds player names and Bluetooth ids and leaves the phone only when the player copies it.
- Assumption: the link test keeps its own log and its entry on the home screen until Q's device tests (docs/link-test.md names the place).
- Assumption: the target points of a Bluetooth table do not come from the stored match choices; the host player picks them at the open table as today.
- Decision: 2026-12-24. Q: "1a". The key that signs the release APK is a key file in the public repository, with its password beside it (E04-REQ-21). It makes an update install over the old app; it proves nothing about who built an APK. A store release needs another key.
- Decision: 2026-12-24. Q: "2b". The app keeps the app id `dev.tichu.tichu_app` on Android and `dev.tichu.tichuApp` on the iPhone (E04-REQ-23). Q asked what the own domain would bring and got the answer: it matters for a store release only, where the id must be unique and cannot change.


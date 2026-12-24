---
id: 2
type: story
title: "A player sets the language, the memory helper and the name, and reads the app log"
parent: epic-app-shell
covers: [E04-REQ-09, E04-REQ-10, E04-REQ-11, E04-REQ-12, E04-REQ-13, E04-REQ-14, E04-REQ-15, E04-REQ-16, E04-REQ-17, E04-REQ-18, E04-REQ-19, E04-REQ-20, E04-REQ-26, E04-REQ-27, E04-REQ-28]
okrs: []
invariants: [INV-2, INV-7]
context: [_bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md, _bmad-output/initiative-tichu-app/tickets/epic-ui-overhaul/design/DESIGN.md, _bmad-output/initiative-tichu-app/tickets/epic-ui-overhaul/design/EXPERIENCE.md, _bmad-output/initiative-tichu-app/deferred-work.md]
after: [1, "epic-ui-overhaul"]
refined: true
hitl: true
risk: medium
---

# A player sets the language, the memory helper and the name, and reads the app log

## Description

The home screen leads to a settings screen. There the player chooses the language, switches the memory helper and changes the player name, and opens the app log to copy it. The match result and the bot report name the limits of each search bot, and the line of "Search, strong" on "Who sits where?" is true for every pair of limits.

## Requirements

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
- **E04-REQ-26 — Settings at the start:** WHEN the app starts, the app shall use the stored language and the stored switch of the memory helper.
- **E04-REQ-27 — Limits on the result:** The match result and the bot report shall name the deal limit and the time limit of each search bot beside its level.
- **E04-REQ-28 — True level text:** The line of a search level on "Who sits where?" shall hold for every pair of limits that the player can choose.

## Invariants & Boundaries

- Binding invariants: `INV-7` (Two languages): every new text is in `app_en.arb` and `app_de.arb`. `INV-2` (Declared bot information): the line on what the bots see stays on "Who sits where?" and on the bot report, and the new level texts say nothing false about a bot.
- The look follows `DESIGN.md`: wood and white paper, one ochre button at most on a screen, no icon next to a word, text of 16 or larger on a phone 360 high and 14 or larger on a phone 320 high. Both new screens fit a phone of 568 x 320 in German.
- Must not change: the match choices on "Who sits where?" and when they are stored (story 1); the stored form of the settings and of the player record (schema 1 of each); the rules of a player name; the name sheet at the first table; the link test and its own log; the language rule of a phone (German for a phone set to German, English for every other).
- Must not change: the match screen imports no storage (AD-6). It gets the switch of the memory helper as a value.
- The lines of the app log are English on every phone. The log screen shows them as they are.
- Story 3 adds the build number to the settings screen. This story leaves room for one more line.

## Verification

| Case / ID | Input / Condition | Expected Observable Output | Check Method |
| --- | --- | --- | --- |
| E04-REQ-10 | The home screen, with and without a saved match, a table entry and the link test, on 800 x 360 and 568 x 320 in both languages | A button "Settings" that opens the settings screen; no text is cut and no button overlaps another | Widget test, layout test |
| E04-REQ-11, E04-REQ-12 | An English phone; the player chooses "Deutsch" on the settings screen | The settings screen is German in the next frame; "Back" leads to a German home screen | Widget test |
| E04-REQ-09, E04-REQ-26 | The player chooses "Deutsch", then a new app on the same storage starts on an English phone | The home screen is German; the settings screen shows "Deutsch" as chosen | Widget test with a second app on the same storage |
| E04-REQ-13 | The choice "Phone language" on a phone set to German, to English and to French | German, English, English | Widget test |
| E04-REQ-11 | The player chooses "Phone language" after "Deutsch" on an English phone | English in the next frame, and the stored language is null | Widget test |
| E04-REQ-14, E04-REQ-09 | The player switches the memory helper off; a new app on the same storage opens the settings screen | The switch is off | Widget test |
| E04-REQ-15 | The memory helper is off; a solo match with 2 finished tricks; the player taps "Tricks" | The sheet shows the last finished trick; it has no button to an earlier trick and no "What is still out?" | Widget test |
| E04-REQ-15 | The memory helper is off; a match at a Bluetooth table; the player taps "Tricks" | As in the solo match | Widget test on the fake radio |
| E04-REQ-15 | The memory helper is on | The sheet "Tricks" as before this story | The tests of E05 that exist, unchanged |
| E04-REQ-16 | No stored name; the settings screen | The line of the name says that the player has none yet; "Change" opens the name sheet | Widget test |
| E04-REQ-16 | The player types a name of 0 or 17 characters in the name sheet | The button of the sheet is off, as at a table | Widget test |
| E04-REQ-16, E04-REQ-17 | The player changes the name from "Anna" to "Berta" on the settings screen and then creates a table | The settings screen shows "Berta"; the table has "Berta" at the seat of the host; the player id is the one before the change | Widget test on the fake radio |
| Assumption on a storage that fails | The storage throws at the write of the name or of the settings | The screen keeps the choice for this run of the app, and the app log has a line | Widget test |
| E04-REQ-18 | An app log with 200 lines; the player opens "App log" | The screen shows the lines oldest first, and the last line is in view | Widget test |
| E04-REQ-18 | An empty app log | The screen says that the log has no lines; "Copy log" is off | Widget test |
| E04-REQ-19 | The player taps "Copy log" | The clipboard holds every line, one per row, oldest first; the screen says that the log is copied | Widget test with a fake clipboard |
| E04-REQ-20 | The clipboard throws | The screen says that the log was not copied | Widget test with a fake clipboard that throws |
| E04-REQ-27 | A match with "Search" at 80 deals and 2 s at one seat and "Rules" at another ends | The line of the bot levels on the match result and the row "Level" of the bot report name 80 deals and 2 s beside "Search", and nothing beside "Rules", in both languages; both fit 568 x 320 | Widget test, layout test |
| E04-REQ-28 | "Who sits where?" with "Search, strong" set to fewer deals and less time than "Search" | The line of "Search, strong" is still true: it no longer says "with more time" | Widget test on the text, in both languages |
| Screens | The settings screen and the log screen on 800 x 360 and 568 x 320, in both languages | No overflow; every text of 14 or larger; one ochre button at most | Layout test |
| Older tests | Every test of the app that exists before this story | Passes with no change of an expectation, apart from the text of "Search, strong" and the 2 level lines of E04-REQ-27 | `flutter test` |

Verify: Q opens the settings, chooses German on an English phone and sees every screen in German at once and after a restart; switches the memory helper off and finds only the last trick on "Tricks"; changes the name and sees it at the next table; copies the app log into another app.

## References

- parent — _bmad-output/initiative-tichu-app/tickets/epic-app-shell/epic-app-shell.md, section Requirements and the Assumptions in the Notes
- architecture — _bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md (AD-6; conventions User-visible text, Storage, Logging)
- design — _bmad-output/initiative-tichu-app/tickets/epic-ui-overhaul/design/DESIGN.md (wood, paper, buttons, text sizes)
- design — _bmad-output/initiative-tichu-app/tickets/epic-ui-overhaul/design/EXPERIENCE.md, sections Screens and Words
- deferred work — _bmad-output/initiative-tichu-app/deferred-work.md, the entry on the app log with no screen
- retrospective — _bmad-output/initiative-tichu-app/tickets/epic-ui-overhaul/epic-ui-overhaul-retrospective.md, finding S4
- story 1 — _bmad-output/initiative-tichu-app/tickets/epic-app-shell/tickets/story-the-app-remembers-the-match-choices-and-the-player-after-a-restart-plan.md (`Settings`, `SettingsStore`, the player record)

## Notes

- Assumption: Q has not seen the 2 new screens. Q said on 2026-12-24 "merge and continue. i will test everything at the end", so the rendered images go to Q with the pull request and not before the build.
- Assumption: the way to the settings is a text button "Settings" at the top of the home screen, on the wood: in the right corner on a phone 800 wide or wider, and directly left of the menu on a narrower one, where the corner has no room. It costs no line of the menu, which is full on a small phone.
- Assumption: the settings screen is one sheet of paper like "Who sits where?", with "Back" and 4 lines: the language as 3 choices in a row ("Phone language", "English", "Deutsch"), the memory helper as a switch with one line that says what "Tricks" shows, the player name with a button "Change", and a button "App log".
- Assumption: the names of the 2 languages are not translated: "English" and "Deutsch" in both languages.
- Assumption: the match choices are not on the settings screen (question 3 of 2026-12-24 to Q, no answer yet; the pick is "they stay on Who sits where?").
- Assumption: with the memory helper off, "Tricks" shows the last finished trick only (question 4 of 2026-12-24 to Q, no answer yet).
- Assumption: a match takes the switch of the memory helper when its screen opens. The settings are reachable from the home screen only, so the switch cannot change during a match.
- Assumption: until the settings are read at the start, the app shows the phone language. The storage of a phone answers within the first frames; a storage that fails leaves the phone language (E04-REQ-26).
- Assumption: "Change" opens the name sheet of the first table, with the stored name in the field. A name that is changed while the phone sits at a table counts from the next table on (E04-REQ-17); the settings are not reachable from a table.
- Assumption: the limits beside a level read "Search (80 deals, 2 s)", in German "Suche (80 Verteilungen, 2 s)", with the words that "Who sits where?" uses for the 2 limits.
- Assumption: the line of "Search, strong" becomes "A second search level with its own limits", in German "Zweite Suchstufe mit eigenen Grenzen" (short enough for one line).
- Assumption: the log screen shows the lines in the text font at the smallest size the design allows, wrapped, on paper. After "Copy log" one line under the buttons says "Log copied" or "The log was not copied"; no extra sheet.

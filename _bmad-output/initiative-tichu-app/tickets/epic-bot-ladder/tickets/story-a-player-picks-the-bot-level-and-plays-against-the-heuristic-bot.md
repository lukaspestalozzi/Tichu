---
id: 2
type: story
title: "A player picks the bot level and plays against the heuristic bot"
parent: epic-bot-ladder
covers: [E02-REQ-07, E02-REQ-08, E02-REQ-09, E02-REQ-10, E02-REQ-11, E02-REQ-19, E02-REQ-20]
okrs: [OKR-3, OKR-4]
invariants: [INV-2, INV-6]
context: [_bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md]
after: [1, '1.5']
refined: true
hitl: true
risk: low
---

# A player picks the bot level and plays against the heuristic bot

## Description

At the start of a solo match the player chooses a bot level for each of the 3 bot seats and sees what the bots may know. The match result names the level of each bot, and a bot report shows the longest thinking time and the faults of each bot.

## Requirements

- **E02-REQ-07 — Level choice:** WHEN the player starts a new solo match, the app shall let the player choose a bot level for each of the 3 bot seats.
- **E02-REQ-08 — Level information:** The app shall show the name and the declared information of each bot level that the player can choose.
- **E02-REQ-09 — Unknown bot:** IF a saved match names a bot that the app does not know, THEN the app shall report the saved match as unreadable.
- **E02-REQ-10 (OKR-4) — Thinking time:** The table shall measure the time that each bot takes for a move with no bot pace in it.
- **E02-REQ-11 (OKR-4) — Bot report:** WHEN a match ends, the app shall offer a bot report with the longest thinking time and the fault count of each bot seat.
- **E02-REQ-19 (OKR-3) — Levels on the result:** WHEN a match ends, the app shall show the bot level of each bot seat with the winning team.
- **E02-REQ-20 — Target points:** WHEN the player starts a new solo match, the app shall let the player choose the target points of the match.

## Invariants & Boundaries

- Binding invariants: `INV-2` (Declared bot information), `INV-6` (Bot time limit)
- Must not change: the rules engine, the choices of the bots, and the format of a saved match (no new schema version).
- The levels of this story are "Random" and "Rules". The 2 search levels come with story 4; the level screen must have room for 4 levels.
- The screens talk to the game session only (AD-6). The bot report reaches the screen through the game session.
- Q approved the screens as mock-ups on 2026-12-23: images 5 to 8 in the project files, folder `tichu/story-2-2/`.

## Verification

| Case / ID | Input / Condition | Expected Observable Output | Check Method |
| --- | --- | --- | --- |
| E02-REQ-07 | "New match" on the home screen | The level screen: one card for each level, in each card the 3 seats "Left", "Partner", "Right"; each seat is chosen in exactly one card | Widget test |
| E02-REQ-07 | "Start match" with Left "Random", Partner "Rules", Right "Rules" | The match starts with these bots in these seats | Widget test |
| E02-REQ-07 | "Back" on the level screen, with a saved match | The home screen; the saved match is still there | Widget test |
| E02-REQ-08 | The level screen in English and German | Each card names the level and how it plays; one line says what all bots see; the screen fits a small phone with 2 and with 4 levels | Widget test, rendered images |
| E02-REQ-09 | A saved match with a bot id that the app does not know | The message of E01-REQ-39; the saved match is deleted; no "Continue" | Widget test |
| E02-REQ-10 | A bot that answers at once at a table with a bot pace of 1 s | The longest thinking time of the seat is far below 1 s | Table test |
| E02-REQ-11 | The end of a match | A button "Bot report" on the match result; it opens the level, the longest thinking time and the fault count of each bot seat | Widget test |
| E02-REQ-11 | A match that went on after "Continue" | The bot report says that it counts from "Continue" | Widget test |
| E02-REQ-19 | The end of a match | One line under the winning team names the level of the left bot, the partner and the right bot | Widget test |
| E02-REQ-20 | The level screen; a tap on the target points, then "500", then "Start match" | The menu offers 250, 500, 1000, 1500 and 2000; the match has 500 target points; the next "New match" starts with 500 | Widget test, rendered images |
| OKR-4 | Q plays a match against "Rules" on the phone | Q reads the longest thinking time of each bot in the bot report | Q, on the phone |

Verify: Q installs the APK from the CI run, starts a match with a level for each bot seat, sees what the bots may know, and reads the thinking times in the bot report at the end of the match.

## References

- parent — _bmad-output/initiative-tichu-app/tickets/epic-bot-ladder/epic-bot-ladder.md, sections Requirements and Notes
- architecture — _bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md (AD-6, AD-7, AD-8)
- mock-ups — project files `tichu/story-2-2/`, images 5 to 8 (approved by Q on 2026-12-23)

## Notes

- Decision: 2026-12-22, Q: each bot seat can have its own level; the level names are "Random", "Rules", "Search", "Search, strong" ("Zufall", "Regeln", "Suche", "Suche, stark"); the bot report is not on the match result screen; bot move times are read in the release build.
- Decision: 2026-12-23, Q approved the mock-ups ("mockups look good").
- Assumption: the default is "Rules" for all 3 seats, and the app remembers the last choice while it runs.
- Decision: 2026-12-23, Q asked for the target points on the screen of a new match (E02-REQ-20), after the first build of this story. Assumption: the choices are 250, 500, 1000, 1500 and 2000, with 1000 at the start.
- Assumption: the thinking times are not in a saved match. After "Continue" the bot report counts from there and says so.

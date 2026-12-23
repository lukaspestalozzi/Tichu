---
id: 4
type: story
title: "The search bots play on the phone within their time budget"
parent: epic-bot-ladder
covers: [E02-REQ-15, E02-REQ-16, E02-REQ-17, E02-REQ-21, E02-REQ-22]
okrs: [OKR-3, OKR-4]
invariants: [INV-2, INV-6]
context: [_bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md]
after: [2, 3]
refined: true
hitl: true
risk: medium
---

# The search bots play on the phone within their time budget

## Description

The player chooses the search bot at 2 levels. Each level has 2 limits for one move, a number of card distributions (deals) and a time, and the player can change both on the level screen. The search runs outside the user-interface thread, and no bot move takes longer than 10 s on Q's phone. The bot report also says how many deals a search bot played out, so that the limits can be tuned on Q's phone.

## Requirements

- **E02-REQ-15 (OKR-4) — Time budget:** WHILE its specification holds a budget or no playout count, the search bot shall give its move within the time budget of the request.
- **E02-REQ-16 — Two search levels:** The app shall offer the search bot at 2 levels that differ only in their deal limit and their time limit.
- **E02-REQ-17 — Responsive screen:** The app shall run each search bot outside the user-interface thread.
- **E02-REQ-21 — Two limits:** WHILE its specification holds a playout count and a budget, the search bot shall end its search at the first of the 2 limits.
- **E02-REQ-22 — Limits of a level:** WHEN the player starts a new solo match, the app shall let the player change the deal limit and time limit of each search level.

## Invariants & Boundaries

- Binding invariants: `INV-2` (Declared bot information), `INV-6` (Bot time limit)
- Must not change: the moves of the search bot with a playout count (E02-REQ-13), the output of the simulation runs and of the ladder run, the rules engine, the heuristic bot.
- A saved match with a search bot goes on with the same level and the same 2 limits, and its search runs outside the user-interface thread too.
- The level screen with 4 levels is the one of mock-up 5 that Q approved on 2026-12-23 (project files, folder `tichu/story-2-2/`).

## Verification

| Case / ID | Input / Condition | Expected Observable Output | Check Method |
| --- | --- | --- | --- |
| E02-REQ-15 | A search bot with no playout count, a time budget of 100 ms and a clock that a test moves | The bot stops dealing before the budget ends and gives a legal move | Bot test |
| E02-REQ-15 | A search bot with a playout count and no time budget | The same move as before this story for the same seat view and seed; no clock is read | Bot test, simulation runs compared with the baseline |
| E02-REQ-16 | The level screen | 4 cards: "Random", "Rules", "Search" (40 deals, 1 s), "Search, strong" (200 deals, 4 s) | Widget test, rendered images |
| E02-REQ-16 | "Start match" with "Search" at the left seat and "Search, strong" at the partner seat | The session seats the search bot with level 2 and with level 3, each with the 2 limits of its level; the match result names both levels | Widget test |
| E02-REQ-21 | A search bot with a playout count of 5, a time budget of 100 ms and a clock that a test moves by 10 ms for each deal; then with a count of 50 | 5 deals; then 9 deals | Bot test |
| E02-REQ-22 | The level screen, a tap on "Deals" of "Search" and on 80, a tap on "Time" and on 2 s, "Start match" with "Search" at the left seat | The card shows 80 and 2 s; the bot of the left seat has a playout count of 80 and a budget of 2 s; the next new match shows the same limits | Widget test, rendered images |
| E02-REQ-17 | A new match and a saved match that goes on, each with a search bot | The app builds a bot that runs its search in another isolate; the answer is the one of the search bot | App test |
| OKR-4 | Q plays a match against "Search, strong" on the phone | The longest thinking time of each bot in the bot report is at most 5 s, and the report shows the fewest deals of each search bot | Q, on the phone |
| OKR-3 | Q plays 10 matches with "Search, strong" as partner against 2 bots "Search, strong" | Q counts the matches that the bot pair wins | Q, on the phone |

Verify: Q plays 10 matches with the strongest bot as partner against the strongest bot pair, counts the matches that the bot pair wins, and reads the longest thinking time in the bot report of each match.

## References

- parent — _bmad-output/initiative-tichu-app/tickets/epic-bot-ladder/epic-bot-ladder.md, sections Requirements and Notes
- architecture — _bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md (AD-3, AD-7, AD-8)
- mock-ups — project files `tichu/story-2-2/`, image 5 (the level screen with 4 levels, approved by Q on 2026-12-23)

## Notes

- 2026-12-23, Q's phone: with budgets of 1 s and 4 s and a limit of 200 deals, every search of 3 bots "Search, strong" reached 200 deals, and the longest move took 1.2 s. The 2 levels so played the same. Q then asked for both limits on the level screen (E02-REQ-21, E02-REQ-22; Q's words and the assumptions are in the Notes of the epic).
- Assumption: the bot report gets one more row, the fewest deals that each search bot played out for one move. Q has not seen this row as a mock-up. Without it nobody can tell on the phone why a search level is weak.
- A search with a time budget and no playout count still stops at 200 deals. The app no longer seats such a bot: each search level has both limits.
- From `deferred-work.md`: the app passes only the bot id of a level to the session; few deals make the search bot weak (about 54 % against the heuristic bot with 20 deals, about 75 % with 80).

---
type: epic
title: "E02: Bot ladder"
parent: initiative-tichu-app
covers: [CAP-3, CAP-4]
okrs: [OKR-2, OKR-3, OKR-4]
invariants: [INV-1, INV-2, INV-5, INV-6]
sources:
  - _bmad-output/initiative-tichu-app/initiative-tichu-app.md
  - _bmad-output/initiative-tichu-app/prd-tichu-app/prd-tichu-app.md
companions:
  - _bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md
  - _bmad-output/initiative-tichu-app/tickets/epic-rules-engine-and-solo-match/rules-tichu.md
after: []
refined: true
risk: medium
---

# E02: Bot ladder

## Description

Stronger bots, the difficulty levels and the simulation runs that compare them. The epic builds on the bot interface, the random bot and the simulation runner of E01. Bot strength is a goal of its own: Q wants to find out how strong a Tichu bot the project can create.

## Outcome

A player chooses between bots of different strength, and the strongest bot pair is a real opponent for Q and a human partner.

## OKRs

| ID | Measure | Baseline | Passable | Good | Excellent | How Measured | Owning Stories |
| --- | --- | --- | --- | --- | --- | --- | --- |
| OKR-2 | Match win rate of each difficulty level against the level below (lowest level against random legal play), over 1,000 simulated matches | none | 55 % | 65 % | 75 % | Headless simulation, read when a bot changes | S1, S3 |
| OKR-3 | Matches the strongest bot pair wins against Q with the strongest bot as partner (the measure with a human partner waits for E03); the bots see only what a human in the same seat sees | none | 4 of 10 | 6 of 10 | 8 of 10 | Q counts 10 matches by hand | S2, S4 |
| OKR-4 | Longest time a bot takes for one move on a phone | none | 10 s | 5 s | 2 s | Bot report in the app, in the release build | S2, S4 |

## Invariants

- **INV-1 — Legal moves only:** The rules engine shall reject every move that violates the Tichu rules, from a human or from a bot.
- **INV-2 — Declared bot information:** The app shall show to the players which information each bot can access.
- **INV-5 — Headless engine:** The rules engine and the bots shall run with no user interface.
- **INV-6 — Bot time limit:** IF a bot exceeds the Passable band of bot move time (OKR-4), THEN the app shall play a legal fallback move for the bot.

## Requirements

The ladder has 5 bot levels: level 0 is the random bot of E01, level 1 the heuristic bot, levels 2 and 3 the search bot with low and with high limits for the deals and the time of one move, and level 4 the expert bot, a search in which a trained network plays.

- **E02-REQ-01 — Line-up:** The simulation runner shall accept one bot specification for each of the 2 teams of a run.
- **E02-REQ-02 — Seat swap:** The simulation runner shall play each match seed 2 times, with the teams in swapped seats.
- **E02-REQ-03 (OKR-2) — Win rate:** WHEN a simulation run ends, the simulation runner shall print the number of matches that each team won.
- **E02-REQ-04 — Heuristic bot:** The heuristic bot shall choose each move with hand-written rules from the seat view of its seat.
- **E02-REQ-05 — Early Tichu call:** WHILE a bot seat holds 14 cards and has played no card, the table shall accept a Tichu call from that bot.
- **E02-REQ-06 (OKR-2) — Gate for the heuristic bot:** IF the heuristic bot wins fewer than 55 % of 1,000 matches against the random bot, THEN the CI workflow shall fail.
- **E02-REQ-07 — Level choice:** WHEN the player starts a new solo match, the app shall let the player choose a bot level for each of the 3 bot seats.
- **E02-REQ-08 — Level information:** The app shall show the name and the declared information of each bot level that the player can choose.
- **E02-REQ-09 — Unknown bot:** IF a saved match names a bot that the app does not know, THEN the app shall report the saved match as unreadable.
- **E02-REQ-10 (OKR-4) — Thinking time:** The table shall measure the time that each bot takes for a move with no bot pace in it.
- **E02-REQ-11 (OKR-4) — Bot report:** WHEN a match ends, the app shall offer a bot report with the longest thinking time and the fault count of each bot seat.
- **E02-REQ-19 (OKR-3) — Levels on the result:** WHEN a match ends, the app shall show the bot level of each bot seat with the winning team.
- **E02-REQ-20 — Target points:** WHEN the player starts a new solo match, the app shall let the player choose the target points of the match.
- **E02-REQ-12 — Search bot:** The search bot shall choose each move by playing out card distributions that fit the seat view of its seat.
- **E02-REQ-13 — Repeatable search:** WHILE its specification holds a playout count and no budget, the search bot shall choose the same move for the same seat view and seed.
- **E02-REQ-14 (OKR-2) — Ladder run:** WHEN a person starts the ladder run, the CI workflow shall report the win rate of each bot level against the level below.
- **E02-REQ-15 (OKR-4) — Time budget:** WHILE its specification holds a budget or no playout count, the search bot shall give its move within the time budget of the request.
- **E02-REQ-16 — Two search levels:** The app shall offer the search bot at 2 levels that differ only in their deal limit and their time limit.
- **E02-REQ-17 — Responsive screen:** The app shall run each search bot and each expert bot outside the user-interface thread.
- **E02-REQ-21 — Two limits:** WHILE its specification holds a playout count and a budget, the search bot shall end its search at the first of the 2 limits.
- **E02-REQ-22 — Limits of a level:** WHEN the player starts a new solo match, the app shall let the player change the deal limit and time limit of each search level and of the expert level.
- **E02-REQ-23 — Expert level:** The app shall offer the expert bot as the level above the 2 search levels, with a deal limit and a time limit of its own.
- **E02-REQ-24 — Expert bot:** The expert bot shall choose each move by playing out card distributions that fit the seat view of its seat, with its trained network as the player of every seat.
- **E02-REQ-25 — Network in the build:** The bots package shall hold the trained network of the expert bot, so that the bot is built from its bot specification alone.
- **E02-REQ-26 (OKR-4) — Report statistics:** The bot report shall also show for each bot seat the number of its moves and their mean thinking time, for a search bot the mean and the fewest deals of a search and the number of searches that the time limit ended, and from the rounds of the match the Tichu and Grand Tichu calls that the seat made of those it called and the rounds in which it finished first.
- **E02-REQ-18 — Search crash gate:** WHEN a commit changes a package, the CI workflow shall run simulated matches with the search bot and fail on a failed match.

## Story Coverage Matrix

| Story | Chunky Vertical Slice | Requirements Covered | Binding Invariants | OKRs Moved |
| --- | --- | --- | --- | --- |
| **S1** | The heuristic bot beats the random bot in simulation | E02-REQ-01 to E02-REQ-06 | INV-1, INV-2, INV-5, INV-6 | OKR-2 |
| **S2** | A player picks the bot level and plays against the heuristic bot | E02-REQ-07 to E02-REQ-11, E02-REQ-19, E02-REQ-20 | INV-2, INV-6 | OKR-3, OKR-4 |
| **S3** | The search bot beats the heuristic bot in simulation | E02-REQ-12 to E02-REQ-14, E02-REQ-18 | INV-1, INV-2, INV-5 | OKR-2 |
| **S4** | The search bots play on the phone within their time budget | E02-REQ-15 to E02-REQ-17, E02-REQ-21, E02-REQ-22 | INV-2, INV-6 | OKR-3, OKR-4 |
| **S5** | A player picks the expert bot, a search with a trained network | E02-REQ-23 to E02-REQ-26 | INV-1, INV-2, INV-5, INV-6 | OKR-3, OKR-4 |

## Done when

- Each bot level beats the level below in at least 55 % of 1,000 simulated matches (OKR-2 Passable).
- The strongest bot pair wins at least 4 of 10 matches against Q with the strongest bot as partner (OKR-3 Passable, measured as Q decided on 2026-12-22).
- No bot move on a phone takes longer than 10 s (OKR-4 Passable).
- The app shows the declared information of each bot level.

## Boundaries

- Non-goal: unfair bots (PRD scope "Later").
- Touch point: rules engine, table loop and simulation runner — used and extended; owner: epic-rules-engine-and-solo-match.
- Touch point: bot choice and target points in the settings — owner: epic-app-shell. E02 adds a plain choice of both at the start of a match; E04 keeps them with the settings.
- A trained model was a non-goal of the first 4 stories. Since 2026-12-24 it is in scope: see the notes on S5.
- Non-goal: OKR-3 with a human partner. It needs the Bluetooth table; owner: epic-bluetooth-table.

## References

- parent — _bmad-output/initiative-tichu-app/initiative-tichu-app.md, section Capabilities
- prd — _bmad-output/initiative-tichu-app/prd-tichu-app/prd-tichu-app.md, section Epic map (E02)
- architecture — _bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md (AD-3, AD-4, AD-7)
- rules — _bmad-output/initiative-tichu-app/tickets/epic-rules-engine-and-solo-match/rules-tichu.md, sections Tichu calls and Scoring of a round

## Notes

- Decision: 2026-12-22, Q on the number of levels (PRD OQ-3): "heuristic, and 2 search with different timebudget". Reading: the ladder is the random bot of E01, one heuristic bot, and 2 levels of one search bot that differ in their time budget.
- Decision: 2026-12-22, Q on the algorithms: hand-written heuristics first, then a search bot that plays out many possible card distributions with the heuristic bot. A trained model comes only if the search bot misses 4 of 10 matches against Q (OKR-3 Passable).
- Decision: 2026-12-22, Q on OKR-3: in E02 Q plays with the strongest bot as partner against the strongest bot pair. The measure with a human partner waits for the Bluetooth table of E03.
- Decision: 2026-12-22. How a bot with a time budget stays repeatable in simulation (spine AD-3): the bot specification of the search bot can hold a playout count. With a count and no time budget the bot reads no clock (E02-REQ-13); the simulation uses counts, the phone uses a count and a time budget as 2 limits (E02-REQ-21).
- Decision: 2026-12-22. No epic PRD and no UX design at hobby stakes. The PRD, the spine and Q's answers settle the epic. Before the build of S2, Q sees the level choice and the bot report as rendered images (lesson of the E01 retrospective).
- Decision: 2026-12-22. Four stories in one ordered lane: the heuristic bot in simulation, then the level choice on the phone so that Q plays against it early, then the search bot in simulation, then the search bot on the phone.
- Decision: 2026-12-22, Q on OKR-4: the bot move time is measured in the normal release APK, not in a debug build, which runs Dart code several times slower. "How Measured" of OKR-4 now says so in the PRD, the initiative, the spine and this epic.
- Decision: 2026-12-22, Q on the level choice: "each player bot may be a different level". Each of the 3 bot seats gets its own level (E02-REQ-07, E02-REQ-19).
- Decision: 2026-12-23, Q: "add the possibility to set the target points when creating a new match" (E02-REQ-20). It is part of S2 because S2 builds the screen of a new match. Until then every solo match had 1,000 target points (assumption of E01).
- Assumption: the level screen offers 250, 500, 1000, 1500 and 2000 target points, 1000 at the start, and the app remembers the choice while it runs, as it does for the levels.
- Decision: 2026-12-23. E02-REQ-07 replaces the bot seats of E01-REQ-28 ("a random bot at each other seat"): the player chooses the bot of each seat, and "Rules" is the first choice of each seat. The player still sits at seat 0.
- Decision: 2026-12-22, Q: the bot report is not on the match result screen. 2026-12-23, Q approved the mock-ups: a button "Bot report" on the match result opens it; the match result names the level of each bot seat; the level screen has one card for each level with the 3 seats in it, and one line that says what all bots see.
- Decision: 2026-12-22, Q: the 4 levels have the names "Random", "Rules", "Search" and "Search, strong" (German: "Zufall", "Regeln", "Suche", "Suche, stark").
- Decision: 2026-12-23, Q, after a match on the phone in which every search reached 200 deals in at most 1.2 s, so that the 2 time budgets of 1 s and 4 s gave the same play: "Make it configurable. Add it to the game setup workflow. allow both, deals and time, to be configured as joint upper limits. the selected bot strenght are then only preselected numbers that can be edited." (E02-REQ-21, E02-REQ-22). This replaces Q's "2 search with different timebudget" of 2026-12-22 where the two differ.
- Assumption: the player changes the limits of a level, not of a seat: each search card of the level screen shows its 2 limits, and all seats of that card play with them. The level keeps its name when its limits change.
- Assumption: the limits are chosen from menus, with no free number: 20, 40, 80, 200, 400 or 800 deals and 0.5 s, 1 s, 2 s or 4 s. The table gives a request 5 s and stops waiting at 10 s (INV-6), so no time limit is longer. "Search" starts with 40 deals and 1 s, "Search, strong" with 200 deals and 4 s. The app remembers changed limits while it runs, as it does for the levels.
- Decision: 2026-12-23, Q on OKR-3: the match of that day does not count, "as it was only to 250 points". My reading: a match counts with 1,000 target points, the number a new match starts with. "The strongest bot" is "Search, strong" with the highest limits of the menus, 800 deals and 4 s, at the partner seat and at both opponent seats.
- Decision: 2026-12-23, Q on the ladder run: "Search, strong" against "Search" plays 200 matches in CI, not 1,000. The run uses the starting limits of the 2 levels, 200 and 40 deals. Assumption: the second pair is "Search" with 40 deals against the heuristic bot, in place of the 80 deals of story 3, so that the run measures the levels that the app offers.
- Decision: 2026-12-24, Q, in the thread "Create the strongest phone bot": the goal is "the strongest Bot possible on a phone", and "completely new approaches are in scope, probably even needed". Q chose "Smarter search, then a trained model" and added: "pretrain the heuristic somehow [...] and use it in montecarlo for example. alphazero style". This lifts the non-goal "a trained model" of 2026-12-22.
- Decision: 2026-12-25, Q on the card "Add the new bot to the app as a fourth level now?": "Add it as a fourth level", built on the draft pull request with a time limit per move, and Q tests the APK on the phone (S5, E02-REQ-23 to E02-REQ-25). The level is the fifth entry of the level screen, because the app counts the 2 search levels as levels 2 and 3. How the bot works: tools/train/README.md and the code comments of `ExpertBot`.
- Assumption: the level has the names "Expert" and "Experte" and starts with 80 deals and 4 s. The deal limit ends most searches, and the time limit only cuts the long ones: a search of a move with many candidates takes several times as long as one with few, so a time limit that ends most searches leaves the difficult moves with the fewest deals. In a duel the bot with 200 deals and 1 s lost 19.2 ± 4.5 points a round against the bot with 80 deals and no time limit.
- Decision: 2026-12-25, Q, before the phone test of the level "Expert": "Add more useful statistics to the bot report." (E02-REQ-26). Assumption: the statistics are the 7 new rows "Moves", "Average move", "Deals per search", "Ended by time", "Tichu made", "Grand Tichu made" and "Out first". A move is a request at the turn of the seat; a request for a move out of turn is in the longest time only. The deals of a search of the expert bot are its playouts by the number of its candidates, so they compare with the deal limit of the level. The 3 rows of the calls and the rounds come from the finished rounds of the match and count the whole match, also after "Continue". The report now has more rows than a phone is high: the rows scroll and the names of the seats stay in sight.
- Assumption: S5 has no story file and no ladder run of its own. It was built in the research thread, and its strength is measured there in duels of single rounds (table in the description of pull request 29). Q's phone test of S5 is open.
- Assumption: the ladder run of 1,000 matches per pair of levels takes too long for each commit, so a person starts it (E02-REQ-14). Each commit runs the gate of the heuristic bot and a short run of the search bot.
- Assumption: the app remembers the chosen levels while it runs. E04 keeps them with the settings.
- Assumption: the bot report counts from the last start of the session. After "Continue" it says so, because the snapshot of a saved match holds no thinking times.
- From the E01 retrospective, for the slicing: a bot cannot call Tichu before the exchange at a table with a human; a saved match with an unknown bot id makes "Continue" throw; the app shows no bot faults and cannot measure the bot move time of OKR-4. The entries are in `deferred-work.md`.

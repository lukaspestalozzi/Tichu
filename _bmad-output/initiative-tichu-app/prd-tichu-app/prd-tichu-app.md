---
title: "Tichu mobile app"
template: prd
label: "Initiative PRD"
version: 1.6.0
status: final
created: "2026-12-12"
updated: "2026-12-23"
sources:
  - "Q, project thread, 2026-12-12"
  - "https://developer.apple.com/support/compare-memberships"
---

# Tichu mobile app

## Table of Contents

- [Problem and users](#problem-and-users)
- [OKRs](#okrs)
- [Scope and non-goals](#scope-and-non-goals)
- [Invariants](#invariants)
- [Shared nouns and seams](#shared-nouns-and-seams)
- [Journeys](#journeys)
- [Capabilities Matrix](#capabilities-matrix)
- [Epic map](#epic-map)
- [Deferred decisions and risks](#deferred-decisions-and-risks)
- [Assumptions](#assumptions)

## Problem and users

Readers: Q and the coding agents that build the app. Input: Q's answers in the project thread on 2026-12-12.

This is a new product. The app lets a person play Tichu on an Android phone or an iPhone, with and against bots. It also lets players at the same place play one game together over Bluetooth, with no central server.

- **Users:** Q and friends. The app is installed by sideload (Android) or TestFlight (iOS). A public store release is not decided.
- **Second purpose:** the bots are a challenge in themselves. Q wants to find out how strong a Tichu bot the project can create.
- The players already know the Tichu rules. The app does not teach the game.

## OKRs

Proposed by the PM and agreed by Q on 2026-12-12, with Q's changes to OKR-1, OKR-3 and OKR-4.

**Objective 1: A complete, correct Tichu match runs on the phone.**
**Objective 2: The strongest bot is a real opponent.**
**Objective 3: Four phones play one match over Bluetooth with no server.**

| ID | Measure | Passable | Good | Excellent | How it is measured | Epics |
|----|---------|----------|------|-----------|--------------------|-------|
| OKR-1 — Crash-free matches | Simulated bot-only matches in a row with no crash | 1,000 | 10,000 | 100,000 | Headless simulation run in CI, read at each release | E01 |
| OKR-2 — Bot ladder | Match win rate of each difficulty level against the level below (lowest level against random legal play), over 1,000 simulated matches | 55 % | 65 % | 75 % | Headless simulation, read when a bot changes | E02 |
| OKR-3 — Bot against humans | Matches the strongest bot pair wins against Q and a human partner. The bots see only what a human in the same seat sees. | 4 of 10 | 6 of 10 | 8 of 10 | Q counts 10 matches by hand | E02 |
| OKR-4 — Bot move time | Longest time a bot takes for one move on a phone | 10 s | 5 s | 2 s | Bot report in the app, in the release build (Q, 2026-12-22: a debug build is several times slower) | E02 |
| OKR-5 — Bluetooth match completion | Matches with 4 phones (iPhone and Android mixed) that finish with no unrecovered drop | 3 of 5 | 5 of 5 | 10 of 10 | Q counts test matches with friends | E03 |
| OKR-6 — Time to table | Time from "create game" until 4 players are seated | 60 s | 30 s | 15 s | Stopwatch during the same test matches | E03 |

Counter-metric: OKR-4 keeps OKR-2 and OKR-3 honest. A stronger bot that makes players wait is not a win.

## Scope and non-goals

**In now**
- Standard Tichu rules: 4 players, 2 teams.
- Configurable target points for a match.
- Bots with multiple difficulty levels.
- Solo play with and against bots.
- Bluetooth multiplayer where humans and bots can share one table. Every human player has the app installed.
- iPhones and Android phones at the same Bluetooth table.
- The host assigns seats and teams at a Bluetooth table.
- A bot takes over the seat of a player who drops out of a Bluetooth game. The player can rejoin.
- A solo game is saved when the app closes and resumes later.
- English and German user interface.

**Later**
- Bots that openly use more information than a human player in the same seat ("unfair bots"). Q thinks they can be fun. Declared bot information (INV-2) keeps them honest.
- A Bluetooth game that survives the loss of the host's phone. In v1 the game ends when the host drops.
- A phone as a stand-in in a game with real cards. Q's idea for v2: "one (or multiple) phones could participate as standins in a real game with real cards."
- Extras such as statistics, match history, tutorial or hints. None are in v1; Q may add some later.
- Public release on the app stores. Q decides after the first version is in use.

**Never**
- A central server. Q does not want one.
- Protection against a tampered app. The app is for friends, so each phone may receive the full game state.

## Invariants

INV-1 and INV-2 are Q's own rules. Q accepted INV-3 to INV-7 from the PM's proposal on 2026-12-12 and dropped two others (fair bots, hidden cards between phones).

- **INV-1 — Legal moves only:** The rules engine shall reject every move that violates the Tichu rules, from a human or from a bot.
- **INV-2 — Declared bot information:** The app shall show to the players which information each bot can access.
- **INV-3 — No server:** The app shall run a complete match with no internet connection.
- **INV-4 — One game state:** All phones at a Bluetooth table shall show the same game state after each move.
- **INV-5 — Headless engine:** The rules engine and the bots shall run with no user interface.
- **INV-6 — Bot time limit:** IF a bot exceeds the Passable band of bot move time (OKR-4), THEN the app shall play a legal fallback move for the bot.
- **INV-7 — Two languages:** The app shall show every user-visible text in English and in German.

## Shared nouns and seams

| Noun | What it is | Major states | Record held by |
|------|------------|--------------|----------------|
| Match | A series of rounds between 2 teams, played to the target points | set up, running, finished | Rules engine |
| Target points | The score that ends a match; set before the match starts | n/a | Rules engine |
| Round | One deal, from dealing the cards to scoring | dealing, card exchange, playing, scored | Rules engine |
| Seat | One of 4 places at the table; a human or a bot holds it | held by a human, held by a bot | Rules engine |
| Team | 2 seats that sit opposite and score together | n/a | Rules engine |
| Bot | A program that plays a seat; has a difficulty level and declared information | n/a | Bot code |
| Game state | Everything the rules engine knows about a match | n/a | Solo: the player's phone. Bluetooth: the host's phone. |
| Table | A Bluetooth game that players nearby can join | open, seating, playing, ended | Host's phone |
| Host | The phone that creates the table and runs the rules engine | n/a | n/a |
| Move | One action of a seat (play cards, pass, call Tichu, exchange cards, give the Dragon trick, make a wish) | proposed, accepted, rejected | Rules engine |

**Seams**

| Outside system | What crosses | Owner of the other side |
|----------------|--------------|-------------------------|
| Bluetooth on iOS and Android | Moves and game state between phones; Bluetooth permission prompts | Apple, Google |
| Phone storage | The saved solo game and the settings | The phone's operating system |
| TestFlight (iOS) and sideload (Android) | App builds for Q and friends | Apple; Q for the Android file |

## Journeys

- **UJ-1 — Solo game:** A player opens the app, sets target points and bot difficulty, plays a match with a bot partner against two bots, and sees the result.
- **UJ-2 — Bluetooth table:** The host creates a game. Other players nearby join over Bluetooth, on iPhone or Android. The host assigns seats and teams. Bots fill the empty seats. The players play a match to the target points.
- **UJ-3 — Drop and rejoin:** A player drops out of a Bluetooth game. A bot takes over the seat. The player rejoins and takes the seat back.

## Capabilities Matrix

| ID | Capability | Owning Epics | OKRs Moved |
|----|------------|--------------|------------|
| CAP-1 — Rule-correct match | Run a complete Tichu match under the standard rules to the target points | E01 | OKR-1 |
| CAP-2 — Solo play | Play a match on one phone with bots in the other 3 seats; save and resume | E01, E05 | OKR-1 |
| CAP-3 — Simulation | Run bot-only matches with no user interface and report the results | E01, E02 | OKR-1, OKR-2 |
| CAP-4 — Graded bots | Bots of different strength that state what they can see | E01, E02 | OKR-2, OKR-3, OKR-4 |
| CAP-5 — Bluetooth table | Create a table, join it, seat humans and bots, play a match | E03 | OKR-5, OKR-6 |
| CAP-6 — Drop and rejoin | A bot holds the seat of a dropped player until the player rejoins | E03 | OKR-5 |
| CAP-7 — Settings and languages | Target points, bot choice, English and German | E04, E05 | none |

## Epic map

Q agreed the split and the first epic on 2026-12-12. Q asked for E05 on 2026-12-23.

### E01: Rules engine and solo match
Owns CAP-1 and CAP-2, and the first part of CAP-3 and CAP-4. It delivers a complete match on one phone against a simple bot that plays random legal moves. Check: a player finishes a match against 3 bots, and 1,000 simulated matches run with no crash. Moves OKR-1. Needs nothing from another epic.

Saved for this epic:
- Solo game: "the game is saved and resumes" when the app closes.

### E02: Bot ladder
Owns the rest of CAP-3 and CAP-4. It delivers stronger bots, the difficulty levels and the simulation runs that compare them. Check: each level beats the level below at the agreed rate. Moves OKR-2, OKR-3, OKR-4. Needs the rules engine and the simulation runner from E01.

Saved for this epic:
- "multiple difficulty levels. this is also a challenge how good a bot we can create."
- The number of levels stays open "until we see what the bot work produces" (OQ-3).
- "explicit unfair bots, which might be fun. But the Bots always declare what information the have access to."

### E03: Bluetooth table
Owns CAP-5 and CAP-6. It delivers one match on 4 phones, iPhone and Android mixed, with bots in empty seats. Check: 4 phones finish a match, and a dropped player rejoins. Moves OKR-5, OKR-6. Needs the rules engine from E01.

Saved for this epic:
- Host drop: "4a with later expansion to b" (the game ends in v1; a game that survives comes later).
- The host assigns seats and teams.

### E04: App shell
Owns CAP-7. It delivers the settings and the two languages. Check: a player changes the language and the target points, and the next match uses them. Moves no OKR. Needs the screens from E01 and E03.

### E05: UI and UX overhaul
Owns the look of every screen and the display of a trick. It delivers one designed style, a match screen that shows every play of the open trick, and result screens with no played cards. Check: Q plays a match and can name each play of the current trick from the screen. Moves no OKR. Needs the screens from E01 and E02.

Saved for this epic:
- "see all played combinations on the table, even if they are 'overplayed'."
- "create multiple styles, ideas, designs as mockups to be discussed and refined interactively"
- "the last move on the game finished screen is not relevant. remove it."

**First epic: E01.** Every other epic needs the rules engine.

## Deferred decisions and risks

| ID | Decision | Settled by | Needed |
|----|----------|------------|--------|
| OQ-1 — App stack | Cross-platform stack (Flutter, Kotlin Multiplatform, React Native). Q deferred it until requirements exist. | Q, in the architecture document | Before E01 starts |
| OQ-2 — Bluetooth approach | How 4 phones (iOS and Android mixed) connect without a server. Mixed tables are required in v1, and the design must leave room for a game that survives a host drop. Q deferred the choice until requirements exist. | Q, in the architecture document | Before E03 starts |
| OQ-3 — Bot levels | The number of difficulty levels. Q left it open until the bot work shows what is possible. | Q, in E02 | Before E02 ends |
| OQ-4 — Public release | Whether the app goes to the app stores. A public release reopens the non-goal on tampered apps. | Q | After the first version is in use |
| OQ-5 — Apple Developer Program | Q has a Mac and no paid Apple Developer account. A free account installs the app from Xcode on up to 3 registered iPhones, and each install expires after 7 days. TestFlight needs the paid program. Q decides when to buy it. | Q | Before friends with iPhones test E03 |

**Risks**

| Risk | What is being done |
|------|--------------------|
| Bluetooth between 4 mixed iPhone and Android phones is not proven for this app. | The architecture work tests it with a small prototype before E03 is planned. |
| Bot strength is research; the Good band of bot against humans (OKR-3) may be out of reach. | E02 measures each bot in simulation first. The bands are graded, so a Passable result still ships. |
| Without the paid Apple program, each iPhone install expires after 7 days (OQ-5). | Development and the first Bluetooth tests use the free account. Q buys the program when the weekly reinstall costs too much time. |

## Assumptions

Q has not confirmed these items. Each one stands until Q changes it.

- OKR-1 (crash-free matches): Q set the Good band. The Passable and Excellent bands are the PM's.
- Journeys UJ-1 to UJ-3: the PM structured them from Q's short answers.
- Shared nouns and seams: the PM drafted both tables.

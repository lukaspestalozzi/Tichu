---
title: "Tichu mobile app"
template: prd
label: "Initiative PRD"
version: 1.5.0
status: draft
created: "2026-12-12"
updated: "2026-12-12"
sources:
  - "Q, project thread, 2026-12-12"
---

# Tichu mobile app

## Table of Contents

## Problem and users
<!-- open -->

Readers: Q and the coding agents that build the app. Input: Q's answers in the project thread on 2026-12-12.

This is a new product. The app lets a person play Tichu on an Android phone or an iPhone, with and against bots. It also lets players at the same place play one game together over Bluetooth, with no central server.

- **Users:** Q and friends. The app is installed by sideload (Android) or TestFlight (iOS). A public store release is not decided.
- **Second purpose:** the bots are a challenge in themselves. Q wants to find out how strong a Tichu bot the project can create.
- [ASSUMPTION: the players already know the Tichu rules; the app does not teach the game.]
<!-- Half a page at most. One line on who reads this and the inputs it builds on, with where they live. Then the problem and who has it, what this is, why it matters, and why now when timing matters; and who it serves, with their jobs, and the non-users when the boundary is not obvious. Ask who has the problem worst and what it costs them. -->

## OKRs
<!-- open -->

Proposed by the PM and agreed by Q on 2026-12-12, with Q's changes to OKR-1, OKR-3 and OKR-4. [ASSUMPTION: the Passable and Excellent bands of OKR-1 and the Excellent band of OKR-3 are the PM's; Q has not confirmed them.]

**Objective 1: A complete, correct Tichu match runs on the phone.**
**Objective 2: The strongest bot is a real opponent.**
**Objective 3: Four phones play one match over Bluetooth with no server.**

| ID | Measure | Passable | Good | Excellent | How it is measured | Epics |
|----|---------|----------|------|-----------|--------------------|-------|
| OKR-1 — Crash-free matches | Simulated bot-only matches in a row with no crash | 1,000 | 10,000 | 100,000 | Headless simulation run in CI, read at each release | E01 |
| OKR-2 — Bot ladder | Match win rate of each difficulty level against the level below (lowest level against random legal play), over 1,000 simulated matches | 55 % | 65 % | 75 % | Headless simulation, read when a bot changes | E02 |
| OKR-3 — Bot against humans | Matches the strongest bot pair wins against Q and a human partner | 4 of 10 | 6 of 10 | 8 of 10 | Q counts 10 matches by hand | E02 |
| OKR-4 — Bot move time | Longest time a bot takes for one move on a phone | 10 s | 5 s | 2 s | Timing log in a debug build | E02 |
| OKR-5 — Bluetooth match completion | Matches with 4 phones (iPhone and Android mixed) that finish with no unrecovered drop | 3 of 5 | 5 of 5 | 10 of 10 | Q counts test matches with friends | E03 |
| OKR-6 — Time to table | Time from "create game" until 4 players are seated | 60 s | 30 s | 15 s | Stopwatch during the same test matches | E03 |

Counter-metric: OKR-4 keeps OKR-2 and OKR-3 honest. A stronger bot that makes players wait is not a win.
<!-- What the delivery must prove, graded before anything is built. Ask what the user wants shown or proven when this ships, and who will judge it, in a message that proposes nothing, so their answer is not anchored on yours. Once they have answered, propose the key results with all three bands filled in, grounded in this domain and in what the journeys and epics suggest, each marked as your proposal for the user to react to and sharpen: most people freeze when asked for graded numbers from a blank page. A key result is a business outcome, or a quality the product must show, such as speed, reliability, accuracy, cost or adoption. One to three objectives, each an outcome in a sentence, with its key results in a table: OKR-N, the measure, where it stands today when known, then a column for each of three bands, Passable (the floor to ship: below it the release is held or rolled back), Good (the target for this delivery) and Excellent (the long-horizon stretch, which shows where the design must leave room), how production will measure it and when it is read, and the epics that move it. No key result stands until it names how it will be measured; one nobody can measure is cut or becomes an open question. A band the user has not reacted to stays tagged as yours. Press when the three sit so close they are one target, when Passable is where things already stand, or when every key result counts output shipped and none counts what changed for the user. Then the counter-metrics, each naming the key result it keeps honest. Done when the user could grade the finished delivery Passable, Good or Excellent from this table alone. -->

## Scope and non-goals
<!-- open -->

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
- A Bluetooth game that survives the loss of the host's phone. In v1 the game ends when the host drops.
- Extras such as statistics, match history, tutorial or hints. None are in v1; Q may add some later.
- Public release on the app stores. Q decides after the first version is in use.

**Never**
- A central server. Q does not want one.
<!-- Crisp bullets, settled before the metrics and seams drift: in now; later, each with what would bring it in; and never, what this is not and will not become, so no epic adds the nearby thing. Ask what a builder or a stakeholder would assume is in and is not, and which request the user expects in the first review and will turn down. When the work changes an existing product, add a table of what stays as it is, what changes, what is added and what must not change, and ask what users of the current product rely on that nobody wrote down. Then weigh the epic map against the team and the date: when it looks ambitious, say so in your own words, name the epics that could wait and why, and make the case for a first release small enough to finish, test fully and win with. Press hardest on an idea being tested and ease off where a mandate or regulation fixes the scope. The call is the user's: what they keep stays. Headless, list the candidates as an open question and cut nothing. -->

## Invariants
<!-- open -->

[ASSUMPTION: INV-2 to INV-8 are the PM's proposal of 2026-12-12. Q asked for a proposal and has not reacted. INV-1 is Q's own rule.]

- **INV-1 — Legal moves only:** The rules engine shall reject every move that violates the Tichu rules, from a human or from a bot.
- **INV-2 — Fair bots:** A bot shall decide with only the information that a human player in the same seat can see.
- **INV-3 — Hidden cards stay hidden:** The host shall send to each phone only the cards that the seat of that phone may see.
- **INV-4 — No server:** The app shall run a complete match with no internet connection.
- **INV-5 — One game state:** All phones at a Bluetooth table shall show the same game state after each move.
- **INV-6 — Headless engine:** The rules engine and the bots shall run with no user interface.
- **INV-7 — Bot time limit:** IF a bot has not moved within the Passable time of bot move time (OKR-4), THEN the app shall play a legal fallback move for the bot.
- **INV-8 — Two languages:** The app shall show every user-visible text in English and in German.
<!-- Binary pass or fail rules inherited by every epic, written in EARS Ubiquitous or Unwanted syntax: `- **INV-N — <short handle>:** <Subject> shall <rule>.` or `- **INV-N — <short handle>:** IF <unwanted condition>, THEN <Subject> shall <response>.` Coach it as a workout: ask what must always or never hold before you propose any, and never open with a drafted list. A quality that can be better or worse is an OKR, not an invariant: when it also needs a floor, the invariant cites the OKR by handle and id and takes its Passable band, so each number lives in one place. No generic non-functional list. A rule from a `brd` or a parent document keeps its id. -->

## Shared nouns and seams
<!-- open -->
<!-- A table of the five to fifteen nouns more than one epic touches: what each is, its major states, and which system holds its record. Draft it from what the user has said and ask which are wrong, missing or owned elsewhere; a noun only one epic uses is left to that epic. diagram: er, when three or more of the nouns relate; state, for a noun whose lifecycle several epics move. Then the seams: each system or contract outside this work that it touches, what crosses, and who owns the other side. diagram: flowchart of those systems and what moves between them. -->

## Journeys
<!-- open -->

[ASSUMPTION: drafts structured from Q's short answers; Q has not narrated them yet.]

- **UJ-1 — Solo game:** A player opens the app, sets target points and bot difficulty, plays a match with a bot partner against two bots, and sees the result.
- **UJ-2 — Bluetooth table:** The host creates a game. Other players nearby join over Bluetooth, on iPhone or Android. The host assigns seats and teams. Bots fill the empty seats. The players play a match to the target points.
- **UJ-3 — Drop and rejoin:** A player drops out of a Bluetooth game. A bot takes over the seat. The player rejoins and takes the seat back.
<!-- The few end-to-end flows, UJ-N, each with a named person, where they start, what they get, and the steps between at the level of capabilities, with the epic that carries each step. No screens, filters or error messages, which belong to the epics. Structure them from the user's own telling and confirm. diagram: a flowchart for a journey that branches or passes between people or systems, in place of walking it in prose. -->

## Capabilities Matrix
<!-- open -->
<!-- Map durable product capabilities (`CAP-1`, `CAP-2`, ...) to shippable delivery epics (`E01`..) and `OKR-N` targets using table columns `| ID | Capability | Owning Epics | OKRs Moved |`. Support 1:1, 1:many (e.g., an MVP epic plus a later hardening epic sharing one `CAP-N`), and many:1 mappings so epics stay shippable while capabilities stay durable. -->

## Epic map
<!-- open -->

Provisional, proposed by the PM on 2026-12-12; Q has not confirmed the split.

### E01: Rules engine and solo game
### E02: Bot AI
Saved for this epic:
- "multiple difficulty levels. this is also a challenge how good a bot we can create."
### E03: Bluetooth table
Saved for this epic:
- Host drop: "4a with later expansion to b" (game ends in v1; surviving it comes later).
### E04: App shell
<!-- Proposed provisionally in the read-back and confirmed here once scope, OKRs, invariants, seams, and Capabilities Matrix settle. The epics are this initiative's shippable vertical slices, taken from the journey the user walked: each is something a person could see working by itself. When describing one takes an "and" that joins two things which each stand alone, it is two. Put a split the user brings to the same test. Each gets a `### E01: <Name>` heading, then three to five lines: the `CAP-N` IDs it owns, what it delivers and for whom, one outcome someone could check when it is done, the `OKR-N` IDs it moves, and what it needs from another epic. No requirement list. Under it, `Saved for this epic:` holds the single-epic details the user gave, in their words, one line each. Name the epic to take up first and why, and ask which the user is least sure of. Done when the user would defend the split and the first epic is chosen. -->

## Deferred decisions and risks
<!-- open -->

| ID | Decision | Settled by | Needed |
|----|----------|------------|--------|
| OQ-1 — App stack | Cross-platform stack (Flutter, Kotlin Multiplatform, React Native). Q deferred it until requirements exist. | Q, in the architecture document | Before E01 starts |
| OQ-2 — Bluetooth approach | How 4 phones (iOS and Android mixed) connect without a server. Mixed tables are required in v1, and the design must leave room for host migration later. Q deferred the choice until requirements exist. | Q, in the architecture document | Before E03 starts |
| OQ-4 — Bot levels | The number of difficulty levels. Q left it open until the bot work shows what is possible. | Q, in E02 | Before E02 ends |
| OQ-3 — Public release | Whether the app goes to the app stores. | Q | After the first version is in use |
<!-- This is the section for open questions. A table of what is deliberately not decided here: each decision or question (OQ-N), the epic that will settle it or the person who owns it, and when it is needed. Then the risks to the whole, each with what is being done; a risk inside one epic is saved for that epic. When several teams, a dated launch or users who must move are involved, the gates, each with an owner and a needed-by date. diagram: gantt, when the user gave the dates. -->

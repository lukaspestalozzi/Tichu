---
type: epic
title: "E01: Rules engine and solo match"
parent: initiative-tichu-app
covers: [CAP-1, CAP-2, CAP-3, CAP-4]
okrs: [OKR-1]
invariants: [INV-1, INV-2, INV-3, INV-5, INV-6, INV-7]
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

# E01: Rules engine and solo match

## Description

A complete Tichu match on one phone against 3 bots that play random legal moves. The epic builds the rules engine, the table loop, the bot interface with the random bot, the simulation runner and the first screens. Every other epic needs the rules engine. The [rule reference](rules-tichu.md) holds the rules of the game.

## Outcome

A player finishes a complete, rule-correct Tichu match against 3 bots on a phone, and 1,000 simulated matches run with no crash.

## OKRs

| ID | Measure | Baseline | Passable | Good | Excellent | How Measured | Owning Stories |
| --- | --- | --- | --- | --- | --- | --- | --- |
| OKR-1 | Simulated bot-only matches in a row with no crash | none | 1,000 | 10,000 | 100,000 | Headless simulation run in CI, read at each release | S2 |

## Invariants

- **INV-1 — Legal moves only:** The rules engine shall reject every move that violates the Tichu rules, from a human or from a bot.
- **INV-2 — Declared bot information:** The app shall show to the players which information each bot can access.
- **INV-3 — No server:** The app shall run a complete match with no internet connection.
- **INV-5 — Headless engine:** The rules engine and the bots shall run with no user interface.
- **INV-6 — Bot time limit:** IF a bot exceeds the Passable band of bot move time (OKR-4), THEN the app shall play a legal fallback move for the bot.
- **INV-7 — Two languages:** The app shall show every user-visible text in English and in German.

## Requirements

- **E01-REQ-01 — Deal:** WHEN a round starts, the rules engine shall deal 8 cards and then 6 more cards to each seat from the 56 cards.
- **E01-REQ-02 — Grand Tichu:** WHEN a seat holds its first 8 cards, the rules engine shall accept one Grand Tichu call or one decline from that seat.
- **E01-REQ-03 — Card exchange:** WHEN every seat holds 14 cards, the rules engine shall move one card from each seat to each other seat.
- **E01-REQ-04 — Tichu call:** WHILE a seat has played no card in the round, the rules engine shall accept one Tichu call at the times in the rule reference.
- **E01-REQ-05 — First lead:** WHEN the card exchange ends, the rules engine shall give the first lead to the seat that holds the Mah Jong.
- **E01-REQ-06 — Combinations:** The rules engine shall accept as a lead each combination type of the rule reference.
- **E01-REQ-07 — Higher combination:** WHILE a trick is open, the rules engine shall accept from the seat at turn a pass, a higher combination or a bomb.
- **E01-REQ-08 — Bomb out of turn:** WHILE a trick is open, the rules engine shall accept a higher bomb from every seat that holds cards.
- **E01-REQ-09 — Wish:** WHILE a wish is open, the rules engine shall reject each move of the seat at turn that breaks the wish rule.
- **E01-REQ-10 — Dog:** WHEN a seat leads the Dog, the rules engine shall give the lead to the partner or to the next seat that holds cards.
- **E01-REQ-11 — Phoenix:** The rules engine shall rank and score the Phoenix as the rule reference states.
- **E01-REQ-12 — Dragon trick:** WHEN a seat wins a trick with the Dragon, the rules engine shall give the trick to the opposing seat that the winner names.
- **E01-REQ-13 — Round end:** WHEN only one seat holds cards or one team finishes first and second, the rules engine shall end the round.
- **E01-REQ-14 — Round score:** WHEN a round ends, the rules engine shall score card points, the double victory and each Tichu call as the rule reference states.
- **E01-REQ-15 — Illegal move:** IF a seat proposes an illegal move, THEN the rules engine shall return a rejection with a reason code and no new game state.
- **E01-REQ-16 — Legal moves:** The rules engine shall list the legal moves of each seat in each game state.
- **E01-REQ-17 — Seat view:** The rules engine shall build for each seat a seat view with no hand card of another seat, except its own 3 exchange cards.
- **E01-REQ-18 — Match end:** WHEN a round is scored, the rules engine shall end the match if a team has reached the target points and the totals differ.
- **E01-REQ-19 — Random bot:** The random bot shall choose one legal move of its seat with a random number generator that starts from its seed.
- **E01-REQ-20 — Declared seat view:** The table shall give the random bot the seat view of its seat and no other game data.
- **E01-REQ-21 — Bot time limit:** IF a bot gives no move within 10 s, THEN the table shall play the fallback move of the rules engine for that seat.
- **E01-REQ-22 — Illegal bot move:** IF the rules engine rejects the move of a bot, THEN the table shall play the fallback move and record a bot fault.
- **E01-REQ-23 — Simulation run:** WHEN started with a match count and a seed, the simulation runner shall run that count of bot-only matches with no user interface.
- **E01-REQ-24 (OKR-1) — Crash report:** IF a simulated match ends with an error or a bot fault, THEN the simulation runner shall print its seed and exit with an error.
- **E01-REQ-25 (OKR-1) — Match count:** WHEN a simulation run ends, the simulation runner shall print the number of finished matches and the number of failed matches.
- **E01-REQ-26 — Repeatable match:** The simulation runner shall produce the same match results for the same seed and the same bot specifications.
- **E01-REQ-27 (OKR-1) — CI gate:** WHEN a commit that changes a package reaches GitHub, the CI workflow shall run 1,000 simulated matches and fail on a failed match.
- **E01-REQ-28 — Solo start:** WHEN the player starts a solo match, the app shall seat the player at seat 0 and a random bot at each other seat.
- **E01-REQ-29 — Own view:** WHILE a match runs, the app shall show the seat view of the player's seat and no hand card of another seat.
- **E01-REQ-30 — Player moves:** WHILE a match runs, the app shall let the player propose each legal move of the player's seat.
- **E01-REQ-31 — Rejected move:** IF the rules engine rejects a move of the player, THEN the app shall show the reason to the player.
- **E01-REQ-32 — Bot pace:** The app shall show each bot move for at least 1 s before the next bot move.
- **E01-REQ-33 — Bot information:** The app shall show for each bot seat the information that the bot can access.
- **E01-REQ-34 — Result:** WHEN a match ends, the app shall show the winning team and the points of both teams.
- **E01-REQ-35 — Phone language:** The app shall show every text in German on a phone set to German and in English on every other phone.
- **E01-REQ-36 — Android build:** WHEN a commit that changes the app reaches GitHub, the CI workflow shall build a release APK and store the APK as an artifact.
- **E01-REQ-37 — Save:** WHEN the rules engine accepts a move in a solo match, the app shall save the table snapshot on the phone.
- **E01-REQ-38 — Resume:** WHEN the app starts and a saved match exists, the app shall let the player continue the saved match.
- **E01-REQ-39 — Unreadable save:** IF the app cannot read the saved match, THEN the app shall delete the saved match and tell the player.
- **E01-REQ-40 — Finished match:** WHEN a solo match ends, the app shall delete the saved match.
- **E01-REQ-41 — Finished tricks:** The rules engine shall show each finished trick of the current round, with its plays and the seat that took it, in every seat view.
- **E01-REQ-42 — Plays at the seats:** WHILE a trick is open, the app shall show the last play of each seat in front of that seat and mark the highest play.
- **E01-REQ-43 — Memory helper:** WHEN the player opens the memory helper, the app shall show the finished tricks of the round and mark the played cards among all 56.
- **E01-REQ-44 — Playable cards:** WHILE the player may play cards or pass, the app shall dim each hand card that fits no legal play with the selected cards.
- **E01-REQ-45 — Exchange mark:** The app shall mark the 3 cards that the player received in the exchange until any seat plays the first card of the round.
- **E01-REQ-46 — Pass button:** WHILE the player may pass and no play of cards is legal, the app shall show "Pass" as the marked button.
- **E01-REQ-47 — Exchange giver:** WHILE the first trick of the round runs and the player has not played a card, the app shall show on each of the 3 cards from the exchange the seat that gave it. A led Dog does not count as the first trick.
- **E01-REQ-48 — Automatic selection:** WHEN the player selects a card and exactly one legal play holds the selected cards, the app shall select the remaining cards of that play. WHEN the player takes a card back, the app shall change no other card.

## Story Coverage Matrix

| Story | Chunky Vertical Slice | Requirements Covered | Binding Invariants | OKRs Moved |
| --- | --- | --- | --- | --- |
| **S1** | A round of Tichu plays out under the rules | E01-REQ-01 to E01-REQ-17 | INV-1, INV-5 | none |
| **S2** | Four random bots finish 1,000 matches with no crash | E01-REQ-18 to E01-REQ-27 | INV-1, INV-2, INV-5, INV-6 | OKR-1 |
| **S3** | A player plays a solo match on a phone | E01-REQ-28 to E01-REQ-36 | INV-1, INV-2, INV-3, INV-7 | none |
| **S4** | A solo match resumes after the app closes | E01-REQ-37 to E01-REQ-40 | INV-3, INV-7 | none |
| **S5** | The match screen shows who played what | E01-REQ-41 to E01-REQ-48 | INV-1, INV-2, INV-7 | none |

## Done when

- A player finishes a solo match against 3 random bots on an Android phone.
- The simulation runs 1,000 bot-only matches in a row with no crash (OKR-1 Passable), in CI on each change to a package.
- The tests of the rules engine cover each section of the rule reference.
- A solo match continues after the app was closed.
- Every text of the screens exists in English and in German.

## Boundaries

- Non-goal: bots stronger than random legal play; owner: epic-bot-ladder.
- Non-goal: settings for target points, bot choice and language; owner: epic-app-shell.
- Non-goal: the final look of the screens and the card faces; owner: epic-app-shell.
- Non-goal: any Bluetooth code; owner: epic-bluetooth-table.
- Non-goal: a check on an iPhone. The iPhone build needs Q's Mac.

## References

- parent — _bmad-output/initiative-tichu-app/initiative-tichu-app.md, section Capabilities
- prd — _bmad-output/initiative-tichu-app/prd-tichu-app/prd-tichu-app.md, section Epic map (E01)
- architecture — _bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md, sections Invariants and decisions (AD-1 to AD-8), Consistency conventions, Structural seed and operations
- rules — _bmad-output/initiative-tichu-app/tickets/epic-rules-engine-and-solo-match/rules-tichu.md

## Notes

- Decision: 2026-12-22. No epic PRD. The PRD, the architecture spine and the rule reference settle the epic at hobby stakes.
- Decision: 2026-12-23. E02-REQ-07 of epic-bot-ladder replaces the bot seats of E01-REQ-28: since story 2 of E02 the player chooses the bot of each seat, and the random bot is one of the choices.
- Decision: 2026-12-22. No UX design for this epic at hobby stakes. The screens are plain; E04 owns the look. The builder chooses the layout.
- Decision: 2026-12-22. Four stories in one ordered lane: the round rules first because every other story depends on them, then the match in simulation, then the screen, then save and resume.
- Decision: 2026-12-22. Q: check the rules from an official site. The rule reference follows the rules and the FAQ of the publisher (Fata Morgana). Q decided the 4 points that the publisher leaves open: the engine keeps its rules (another round on a tie at the target, no Tichu after Grand Tichu, a wished card in the play of the Mah Jong does not end the wish, Tichu only with 14 cards).
- Assumption: a new solo match uses 1,000 target points until E04 adds the setting. Since 2026-12-23 the player chooses them at the start of a match (E02-REQ-20 of epic-bot-ladder).
- Assumption: the app shows each bot move for at least 1 s (E01-REQ-32). Q can change the time.
- Assumption: Q approved the stories with the instruction "continue anyway" of 2026-12-22 and has not read them.
- Decision: 2026-12-22. Story 5 takes Q's feedback on the match screen (E01-REQ-41 to E01-REQ-45). Q added a fourth point on the same day: the cards from the exchange stay marked only until any seat plays the first card. Q's answers of 2026-12-22: the switch for the memory helper belongs on the settings screen of E04, so the helper is always on until then; the helper shows the finished tricks of the round and an overview of all 56 cards with the played ones marked; the dimming follows the selected cards.
- Decision: 2026-12-22, from Q's test of the APK of story 5: when the player can only pass, every hand card is dim and "Pass" is the marked button (E01-REQ-44 changed, E01-REQ-46 new). Before, no card was dim in that case.
- Decision: 2026-12-23, from Q's test on the phone ("build them now"): each card from the exchange names its giver (E01-REQ-47), and the app selects the remaining cards when one legal play is left (E01-REQ-48). Built in today's look, before the UI overhaul. The name stays longer than the orange mark of E01-REQ-45, because a bot that leads plays 1 s after the exchange. Plays of the same cards that differ in the wish or in the reading of the Phoenix count as one play.
- Feedback: 2026-12-22. Q played a solo match with the APK of story 3 ("works") and asked for 3 changes to the match screen "later". (1) Draw the played cards in front of the seat that played them, not in one row in the middle. (2) Add a "memory helper" mode that shows the finished tricks and so the cards that were played. (3) Highlight only the cards that can be played under the rules. Open: what point 3 means in detail (my reading: in the hand, mark the cards that are part of a legal play now and dim the others). For point 2, the seat view holds the won cards of each seat but not the tricks one by one.

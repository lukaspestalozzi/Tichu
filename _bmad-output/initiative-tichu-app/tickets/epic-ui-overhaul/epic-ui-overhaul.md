---
type: epic
title: "E05: UI and UX overhaul"
parent: initiative-tichu-app
covers: [CAP-2, CAP-7]
okrs: []
invariants: [INV-1, INV-2, INV-3, INV-7]
sources:
  - _bmad-output/initiative-tichu-app/initiative-tichu-app.md
  - _bmad-output/initiative-tichu-app/prd-tichu-app/prd-tichu-app.md
companions:
  - _bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md
  - design/DESIGN.md
  - design/EXPERIENCE.md
after: []
refined: true
risk: medium
---

# E05: UI and UX overhaul

## Description

One designed look for every screen of the app, and a match screen that shows the whole trick. The epic replaces the plain look of E01 and E02. It comes from Q's feedback of 2026-12-23: "the ui looks like it is sketched by a lazy developer".

## Outcome

A player follows each trick from its first play to its last, and Q finds that the app looks designed.

## Invariants

- **INV-1 — Legal moves only:** The rules engine shall reject every move that violates the Tichu rules, from a human or from a bot.
- **INV-2 — Declared bot information:** The app shall show to the players which information each bot can access.
- **INV-3 — No server:** The app shall run a complete match with no internet connection.
- **INV-7 — Two languages:** The app shall show every user-visible text in English and in German.

## Requirements

[DESIGN.md](design/DESIGN.md) says how things look and [EXPERIENCE.md](design/EXPERIENCE.md) says where they are and what they do. "In the approved design" below means these 2 files. The numbers start at 21, because E05-REQ-01 to E05-REQ-20 were drafts that Q withdrew.

- **E05-REQ-21 — Card pictures:** The app shall draw each of the 56 cards and the card back with its own art in the approved design.
- **E05-REQ-22 — One look:** The app shall use only the colours and the fonts of the approved design on every screen.
- **E05-REQ-23 — Fonts in the app:** The app shall contain its fonts and their licence texts and load no font from the internet.
- **E05-REQ-24 — Landscape:** The app shall show its screens in landscape only.
- **E05-REQ-25 — Whole trick:** WHILE a trick is open, the app shall show every play of the trick on the side of its player, with the highest play on top in the middle.
- **E05-REQ-26 — Seats:** The app shall show for each other seat its name, its number of cards, its call, its state in the trick and its won tricks.
- **E05-REQ-27 — Fixed places:** The app shall show each button of the match screen at one fixed place.
- **E05-REQ-28 — Points in the trick:** WHILE a trick is open, the app shall show the card points in the trick.
- **E05-REQ-29 — Bot information on a tap:** WHEN the player taps the name of a bot seat, the app shall show the level of the bot and the information that the bot can access.
- **E05-REQ-30 — Exchange on the table:** WHILE the player chooses the exchange cards, the app shall show each chosen card in front of the seat that gets it.
- **E05-REQ-31 — Confirmed Tichu call:** WHEN the player taps "Tichu" or "Grand Tichu", the app shall ask for a confirmation before it sends the call.
- **E05-REQ-32 — Tichu moment:** WHEN a seat calls Tichu or Grand Tichu, the app shall show the call in large letters with the name of the seat.
- **E05-REQ-33 — Bomb moment:** WHEN a seat plays a bomb, the app shall show the word "Bomb" in large letters beside the play, on the side of the seat that plays it.
- **E05-REQ-34 — Questions on paper:** The app shall show the wish, the Phoenix question and the Tichu question on a paper sheet of the approved design.
- **E05-REQ-35 — Cards that move:** WHEN a seat plays cards, the app shall move them from the seat to the middle and move the beaten play back to its player.
- **E05-REQ-36 — Trick that stays:** WHEN a trick ends, the app shall keep its cards on the table for 1 s or until the next play and then move them to the seat that takes the trick.
- **E05-REQ-37 — Less motion:** WHILE the phone asks for less motion, the app shall change the place of the cards with no movement.
- **E05-REQ-38 — Vibration:** WHEN the turn comes to the player, the app shall let the phone vibrate one time.
- **E05-REQ-39 — Tricks sheet:** WHEN the player opens "Tricks", the app shall show the last finished trick, a way back to each earlier trick of the round, and the cards that are still out.
- **E05-REQ-40 — Scores of each round:** WHEN the player opens "Scores", the app shall show the points and the calls of each finished round and the totals.
- **E05-REQ-41 — Scores in a saved match:** The table snapshot shall hold the points and the calls of each finished round.
- **E05-REQ-42 — Results with no cards:** WHEN a round or a match ends, the app shall show its result with no played card.
- **E05-REQ-43 — Play again:** WHEN a match ends, the app shall offer a new match with the same bots and the same target points.
- **E05-REQ-44 — Home and new match:** The app shall show the home screen and the choice of the bots in the approved design.
- **E05-REQ-45 — Own order of the hand:** WHEN the player moves a hand card to another place, the app shall keep it there until the round ends.

These requirements replace parts of earlier ones: E05-REQ-25 replaces "the last play of each seat [...] and mark the highest play" (E01-REQ-42), E05-REQ-29 moves the bot information from the seat panel to a tap (E01-REQ-33), and E05-REQ-42 takes the last play off the result (E01-REQ-34). The name of the giver (E01-REQ-47) is now the mark of the cards from the exchange (E01-REQ-45). E01-REQ-43, 44, 46 and 48 stay.

## Story Coverage Matrix

| Story | Chunky Vertical Slice | Requirements Covered | Binding Invariants |
| --- | --- | --- | --- |
| **S1** | The app has its own cards on a wooden table | E05-REQ-21 to E05-REQ-24 | INV-3, INV-7 |
| **S2** | The match screen shows the whole trick | E05-REQ-25 to E05-REQ-29 | INV-1, INV-2, INV-7 |
| **S3** | Exchange, questions and big moments happen on the table | E05-REQ-30 to E05-REQ-34 | INV-1, INV-7 |
| **S4** | Cards move and the phone vibrates at the player's turn | E05-REQ-35 to E05-REQ-38 | INV-1 |
| **S5** | The player looks up tricks and scores and plays again | E05-REQ-39 to E05-REQ-43 | INV-3, INV-7 |
| **S6** | Home, the choice of the bots and the reports have the new look | E05-REQ-44 | INV-2, INV-7 |
| **S7** | The player sorts the hand | E05-REQ-45 | INV-1 |

## Done when

- Q has approved the design of every screen before the first story is built.
- Q plays one solo match on the phone and can name each play of the current trick from the screen.
- No result screen shows played cards.
- At the start of a round Q sees from the screen which seat gave each of the 3 exchange cards.
- When only one legal play holds the selected cards, the app selects the other cards of that play.
- Q accepts rendered images of every screen in the approved design, in English and in German, on a small phone and on a large phone.
- The release APK asks for no INTERNET permission.

## Boundaries

- Non-goal: a change of the rules, the bots or the table loop.
- Non-goal: statistics over matches, match history, tutorial and hints (PRD scope "Later").
- Touch point: settings, languages and the switch of the memory helper — styled here, built there; owner: epic-app-shell.
- Touch point: table screens — built in the style of this epic; owner: epic-bluetooth-table.
- Touch point: level choice and bot report — restyled, not changed; owner: epic-bot-ladder.

## References

- parent — _bmad-output/initiative-tichu-app/initiative-tichu-app.md, section Capabilities
- prd — _bmad-output/initiative-tichu-app/prd-tichu-app/prd-tichu-app.md, section Epic map (E05)
- architecture — _bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md (AD-5, AD-6, AD-8)

## Notes

- Decision: 2026-12-23, Q asks for this epic. Q's own points: every play of the trick stays visible, also a beaten one; several styles as mock-ups, refined together; no last play on the finished screen; suggestions are welcome.
- Decision: 2026-12-23, Q's feedback from the test of PR 11: "somehow show from whom i received each card at the beginning" and "when selecting a combination to play, autoselect the remaining cards as soon as only one possibility exists". Q, later that day: "build them now". Both are built in PR 12 in the present look (E01-REQ-47, E01-REQ-48). This epic keeps the behaviour and only redraws it.
- Assumption: "possibility" means a legal play that holds all selected cards. Two pairs of the same rank with other suits, or with the Phoenix, count as two possibilities, so the app then selects nothing. A card that the player takes back stays unselected.
- Decision: 2026-12-23, Q: the epic comes after E02 (bots). It stands before E03, so that E03 builds its table screens one time, in the final look.
- Decision: 2026-12-23, Q: "Defer the mockup creation to the actual epic. then do a deep design round with me and use ux skills." The epic starts with a design round with Q, led with the UX skills (`bmad-agent-ux-designer`, `ux-epic`). The round came before the requirements and the stories.
- Decision: 2026-12-23, Q rejected the first mock-ups: "I don't like any of the mockups." They were Stammtisch (pub table), Tusche (ink on paper), Plakat (Swiss poster) and Nachtmarkt (dark, lanterns), made with no design talk before them. The design round starts from Q's taste and references, not from these.
- Decision: 2026-12-23. The look of the app and of the card faces moves from E04 to this epic. E04 keeps the settings and the languages.
- Assumption: "game finished screen" means the match result and the round result. Both use one view, and the last play goes from both.
- From the code, 2026-12-23: the seat view already holds every play of the open trick (`SeatView.trick`), and the match screen draws only the last play of each seat (`seatActionOf` in `app/lib/match/table_plays.dart`). The whole trick needs no change of the engine.
- From the code, 2026-12-23: `SeatView.received` holds the 3 exchange cards in the order right, partner, left. `exchangeGivers` in `app/lib/match/match_controller.dart` (PR 12) turns it into the giver of each card.
- From the code, 2026-12-23: the match controller already walks the legal plays that hold the selected cards, to dim the others (`_dimmedCards`). The automatic selection can use the same list.
- From the code, 2026-12-23: the game state holds only the running totals. Totals after each round need a new field and a new schema version of the snapshot (AD-8).
- The build changes E01-REQ-42 (only the last play of each seat). INV-2 binds each new place of the bot information (today E01-REQ-33).
- Decision: 2026-12-23, the design round. Q on the look: "simple, well thought through and consistent over all screens. It should feel similar to playing the game with real cards, but enhanced with the possibilites the app (computer and screen) can provide. i don't like too many different, stong colors." Q chose landscape only, the hand on one line, one-colour figures, phoenix D, dragon D, the dog as a hound, the trick as one loose pile and the walnut table.
- Decision: 2026-12-23, Q chose these extras: moving cards, vibration, points in the trick, a look back at the last trick, scores of each round, a pause before a trick goes away, a confirmation before a Tichu call, a big moment for Tichu and for a bomb. Not chosen: a larger card on a long press, sounds.
- Decision: 2026-12-23, Q approved the screens of round 5: "I like. only: put the "Bomb" words close to the playing player. build now". The pictures in `design/` are these screens. In `4-calls.webp` the word "Bomb" still stands on the wrong side; EXPERIENCE.md is right.
- Assumption: custom sorting is a story of its own at the end, because Q called it "nice" and the approved screens do not need it.

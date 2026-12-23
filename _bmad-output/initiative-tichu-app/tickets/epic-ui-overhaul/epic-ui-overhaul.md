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
after: []
refined: false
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

Draft until Q has chosen the style and the trick layout. The Notes say which lines are Q's and which are proposals.

- **E05-REQ-01 — Whole trick:** WHILE a trick is open, the app shall show every play of the trick, its order and the seat that made it.
- **E05-REQ-02 — Top play:** WHILE a trick is open, the app shall mark the highest play.
- **E05-REQ-03 — Long trick:** IF the open trick does not fit the screen, THEN the app shall keep the highest play in view and let the player scroll.
- **E05-REQ-04 — No last play:** WHEN a round or a match ends, the app shall show the result with no played cards on it.
- **E05-REQ-05 — One style:** The app shall draw every screen, dialog and card with the colours, fonts and shapes of the chosen style.
- **E05-REQ-06 — Fonts in the app:** The app shall load each font from the app package.
- **E05-REQ-07 — Fixed buttons:** WHILE the player may play cards or pass, the app shall show "Pass" and "Play" at the same place on the screen.
- **E05-REQ-08 — Text size:** The app shall draw no text smaller than 13 logical pixels on a screen 640 logical pixels wide.
- **E05-REQ-09 — Suits without colour:** The app shall give each suit its own symbol on every card face, also on a card that another card covers in part.
- **E05-REQ-10 — Bot information on request:** WHEN the player taps a bot seat, the app shall show the level and the declared information of the bot.
- **E05-REQ-11 — Tichu confirmation:** WHEN the player taps "Call Tichu", the app shall ask for a confirmation before it sends the call.
- **E05-REQ-12 — Card motion:** WHEN a seat plays cards, the app shall move the cards from the seat to the trick.
- **E05-REQ-13 — Trick motion:** WHEN a seat takes a trick, the app shall move the trick to that seat.
- **E05-REQ-14 — Reduced motion:** WHILE the phone asks for reduced motion, the app shall show each change with no movement.
- **E05-REQ-15 — Turn signal:** WHEN the turn comes to the player, the app shall vibrate one time.
- **E05-REQ-16 — Trick points:** WHILE a trick is open, the app shall show the card points in the trick.
- **E05-REQ-17 — Course of the match:** WHEN a match ends, the app shall show the total of both teams after each round.
- **E05-REQ-18 — Play again:** WHEN a match ends, the app shall offer a new match with the same bot levels and target points.
- **E05-REQ-19 — Exchange origin:** WHILE a card from the exchange is marked, the app shall show the seat that gave the card.
- **E05-REQ-20 — App icon:** The app shall have an icon and a launch screen in the chosen style.

## Story Coverage Matrix

| Story | Chunky Vertical Slice | Requirements Covered | Binding Invariants | OKRs Moved |
| --- | --- | --- | --- | --- |
| **S1** | A player follows the whole trick on the new match table | E05-REQ-01 to E05-REQ-03, E05-REQ-05 to E05-REQ-10, E05-REQ-16 | INV-1, INV-2, INV-3, INV-7 | none |
| **S2** | A player goes from the deal to the match result in the new style | E05-REQ-04, E05-REQ-11, E05-REQ-17 to E05-REQ-19 | INV-1, INV-7 | none |
| **S3** | A player starts a match from the new home screen | E05-REQ-20 | INV-2, INV-7 | none |
| **S4** | Cards move and the phone tells the player whose turn it is | E05-REQ-12 to E05-REQ-15 | INV-1 | none |

## Done when

- Q plays one solo match on the phone and can name each play of the current trick from the screen.
- No result screen shows played cards.
- Q accepts rendered images of every screen in the chosen style, in English and in German, on a small phone and on a large phone.
- The release APK asks for no INTERNET permission and shows the chosen fonts.
- The layout tests pass at a width of 568 logical pixels with a hand of 14 cards.

## Boundaries

- Non-goal: a change of the rules, the bots or the table loop.
- Non-goal: several styles that the player can switch between. The mock-ups serve one choice.
- Non-goal: statistics over matches, match history, tutorial and hints (PRD scope "Later").
- Touch point: settings, languages and the switch of the memory helper — styled here, built there; owner: epic-app-shell.
- Touch point: table screens — built in the style of this epic; owner: epic-bluetooth-table.
- Touch point: level choice and bot report — restyled, not changed; owner: epic-bot-ladder.

## References

- parent — _bmad-output/initiative-tichu-app/initiative-tichu-app.md, section Capabilities
- prd — _bmad-output/initiative-tichu-app/prd-tichu-app/prd-tichu-app.md, section Epic map (E05)
- architecture — _bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md (AD-5, AD-6, AD-8)
- mock-ups — https://claude.ai/artifact/7FYQURUEf2c99ix6Q9QYQ3 (private to Q)

## Notes

- Decision: 2026-12-23, Q asks for this epic, "at some point". Q's own points: all plays of the trick stay visible (E05-REQ-01), several designed styles as mock-ups to refine together (E05-REQ-05), no last play on the finished screen (E05-REQ-04).
- Assumption: E05-REQ-06 to E05-REQ-20 are proposals. Q asked for suggestions and can strike each line.
- Assumption: "game finished screen" means the match result and the round result. Both use one view, and the last play goes from both.
- Open question: the style. Mock-ups: Stammtisch (pub table with jass mat and slate), Tusche (ink on paper), Plakat (Swiss poster), Nachtmarkt (dark, lanterns). Owner: Q.
- Open question: the layout of the trick. Mock-ups: pile (cards lie at their seats), scroll (left to right), stairs (each play one step higher), lanes (one column for each seat). Owner: Q.
- Open question: landscape as today, or upright. The app is locked to landscape, and the layouts of E01 and E02 are built for it. Upright leaves room for longer tricks and one-hand play, and splits a hand of 14 cards into 2 rows or a tight fan. Owner: Q.
- Open question: the place in the build order. The proposal is after E02 and before E03, so that E03 builds its table screens one time, in the final style. Owner: Q.
- Decision: 2026-12-23. The look of the app and of the card faces moves from E04 to this epic. E04 keeps the settings and the languages.
- Replaces when built: E01-REQ-42 (only the last play of each seat) by E05-REQ-01 and E05-REQ-02; E01-REQ-33 (the information line at each bot seat) by E05-REQ-10. INV-2 holds: the level screen shows the information before the match, and a tap shows it in the match.
- From the code, 2026-12-23: the seat view already holds every play of the open trick (`SeatView.trick`), and the match screen draws only the last play of each seat (`seatActionOf` in `app/lib/match/table_plays.dart`). E05-REQ-01 needs no change of the engine.
- From the code, 2026-12-23: the game state holds only the running totals, no points of earlier rounds. E05-REQ-17 needs a new field in the game state and a new schema version of the snapshot (AD-8). E03 counts the bytes of the snapshot. E05-REQ-19 needs a check of what the seat view keeps about the exchange.
- Assumption: the special cards in the mock-ups are simple symbols. The final faces are drawn for this app; no art of the published card game is copied.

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
- Decision: 2026-12-23, Q: "Defer the mockup creation to the actual epic. then do a deep design round with me and use ux skills." The epic starts with a design round with Q, led with the UX skills (`bmad-agent-ux-designer`, `ux-epic`). The round comes before the requirements and the stories: this file has neither until then.
- Decision: 2026-12-23, Q rejected the first mock-ups: "I don't like any of the mockups." They were Stammtisch (pub table), Tusche (ink on paper), Plakat (Swiss poster) and Nachtmarkt (dark, lanterns), made with no design talk before them. The design round starts from Q's taste and references, not from these.
- Decision: 2026-12-23. The look of the app and of the card faces moves from E04 to this epic. E04 keeps the settings and the languages.
- Assumption: "game finished screen" means the match result and the round result. Both use one view, and the last play goes from both.
- Open question: the style, the display of a long trick, and landscape or upright. Owner: Q, in the design round.
- Open question: ideas of Claude for the design round, none of them agreed: "Pass" and "Play" at fixed places; larger text; suits that differ by symbol and not only by colour; the information of a bot on a tap at its seat; a confirmation before a Tichu call; cards that move from their seat; a vibration at the player's turn; the card points in the trick; the totals after each round on the match result; "Play again" with the same bots; an app icon. Owner: Q.
- From the code, 2026-12-23: the seat view already holds every play of the open trick (`SeatView.trick`), and the match screen draws only the last play of each seat (`seatActionOf` in `app/lib/match/table_plays.dart`). The whole trick needs no change of the engine.
- From the code, 2026-12-23: `SeatView.received` holds the 3 exchange cards in the order right, partner, left. `exchangeGivers` in `app/lib/match/match_controller.dart` (PR 12) turns it into the giver of each card.
- From the code, 2026-12-23: the match controller already walks the legal plays that hold the selected cards, to dim the others (`_dimmedCards`). The automatic selection can use the same list.
- From the code, 2026-12-23: the game state holds only the running totals. Totals after each round need a new field and a new schema version of the snapshot (AD-8).
- The build changes E01-REQ-42 (only the last play of each seat). INV-2 binds each new place of the bot information (today E01-REQ-33).

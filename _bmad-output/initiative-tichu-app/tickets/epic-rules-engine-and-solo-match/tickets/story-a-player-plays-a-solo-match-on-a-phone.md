---
id: 3
type: story
title: "A player plays a solo match on a phone"
parent: epic-rules-engine-and-solo-match
covers: [E01-REQ-28, E01-REQ-29, E01-REQ-30, E01-REQ-31, E01-REQ-32, E01-REQ-33, E01-REQ-34, E01-REQ-35, E01-REQ-36]
okrs: []
invariants: [INV-1, INV-2, INV-3, INV-7]
context:
  - _bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md
  - _bmad-output/initiative-tichu-app/tickets/epic-rules-engine-and-solo-match/rules-tichu.md
after: [2]
refined: true
hitl: true
risk: medium
---

# A player plays a solo match on a phone

## Description

A player starts a match on an Android phone, plays every kind of move against 3 random bots and sees the result. Q installs the APK from CI and plays one match to the end.

## Requirements

- **E01-REQ-28 — Solo start:** WHEN the player starts a solo match, the app shall seat the player at seat 0 and a random bot at each other seat.
- **E01-REQ-29 — Own view:** WHILE a match runs, the app shall show the seat view of the player's seat and no hand card of another seat.
- **E01-REQ-30 — Player moves:** WHILE a match runs, the app shall let the player propose each legal move of the player's seat.
- **E01-REQ-31 — Rejected move:** IF the rules engine rejects a move of the player, THEN the app shall show the reason to the player.
- **E01-REQ-32 — Bot pace:** The app shall show each bot move for at least 1 s before the next bot move.
- **E01-REQ-33 — Bot information:** The app shall show for each bot seat the information that the bot can access.
- **E01-REQ-34 — Result:** WHEN a match ends, the app shall show the winning team and the points of both teams.
- **E01-REQ-35 — Phone language:** The app shall show every text in German on a phone set to German and in English on every other phone.
- **E01-REQ-36 — Android build:** WHEN a commit that changes the app reaches GitHub, the CI workflow shall build a release APK and store the APK as an artifact.

## Invariants & Boundaries

- Binding invariants: `INV-1` (Legal moves only), `INV-2` (Declared bot information), `INV-3` (No server), `INV-7` (Two languages)
- Must not change: the rules engine and the table loop. The screen talks only to the game session (AD-6).

## Verification

| Case / ID | Input / Condition | Expected Observable Output | Check Method |
| --- | --- | --- | --- |
| E01-REQ-28 | Player taps "New match" | The player sits at seat 0; seats 1 to 3 show a bot | Widget test |
| E01-REQ-29 | A running round | The screen shows the player's hand and the card count of each other seat | Widget test |
| E01-REQ-30 | A scripted match in a widget test | The player calls Grand Tichu or declines, exchanges 3 cards, plays cards, passes, calls Tichu, makes a wish, gives the Dragon trick | Widget test |
| E01-REQ-31 | Player selects a pair of 9 on a pair of 10 and taps "Play" | The screen shows the reason; the hand is unchanged | Widget test |
| E01-REQ-32 | Three bots play in a row | At least 1 s passes between two bot moves on the screen | Widget test with a fake clock |
| E01-REQ-33 | A bot seat on the screen | The seat shows "sees what a player in this seat sees" in the phone language | Widget test |
| E01-REQ-34 | The last round reaches the target points | The result screen names the winning team and shows both totals | Widget test |
| E01-REQ-35 | Phone language German; phone language French | German texts; English texts. The CI check finds no key without a translation | Widget test, CI |
| E01-REQ-36 | A push that changes a file under `app/` | The CI run offers the artifact with the release APK | GitHub Actions |
| INV-3 | Release manifest of the APK | No `INTERNET` permission | CI check |

Verify: Q installs the APK from the CI run on an Android phone, plays one match to the end and sees the winning team and both totals.

## References

- parent — _bmad-output/initiative-tichu-app/tickets/epic-rules-engine-and-solo-match/epic-rules-engine-and-solo-match.md, section Requirements
- architecture — _bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md (AD-4, AD-6, AD-7), section Consistency conventions
- rules — _bmad-output/initiative-tichu-app/tickets/epic-rules-engine-and-solo-match/rules-tichu.md

## Notes

- Assumption: the screen layout and the card faces are plain and functional. E04 owns the look. No UX design exists for this epic.
- Assumption: a new match uses 1,000 target points. E04 adds the setting.
- Decision: 2026-12-22. One check beyond the criteria: Q plays a full match on the phone and reports each move that the screen made hard to play.
- Decision: 2026-12-22. The iPhone build needs Q's Mac and is not part of this story's check.
- From the build of 1.1: the engine type Card clashes with the Card widget of material_ui; import one of them with hide or a prefix.
- Tichu before the exchange: the engine rejects a Tichu call while some seats have given their exchange cards and some have not (publisher FAQ). So in the exchange the table asks the bot seats only when every human seat has given its cards (built in 1.2). The screen offers the Tichu call before the player gives the 3 cards.
- Phoenix with 2 readings: legalMoves lists the same cards twice, once with no phoenixAs (higher reading) and once with phoenixAs (lower reading). The screen asks the player only in that case and uses the higher reading as default.
- Seat layout: at a real table play goes to the right. So the next seat in play order sits to the right of the player, the partner opposite, the previous seat to the left.
- From the review of 1.2: pass a log callback to the table. An error of a bot whose request has already ended goes only to that callback.
- Decision: 2026-12-22. Q: the match screen is landscape only. All 14 cards of the player lie in one row.
- Decision: 2026-12-22. Q accepted these assumptions by silence, each can change: seats follow play to the right (next seat on the right of the player, partner opposite), cards are drawn in code with rank and suit symbol, a bot move shows for at least 1 s.

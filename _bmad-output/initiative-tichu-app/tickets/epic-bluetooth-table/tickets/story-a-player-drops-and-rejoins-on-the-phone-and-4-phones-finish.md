---
id: 5
type: story
title: "A player drops and rejoins on the phone, and 4 phones finish their test matches"
parent: epic-bluetooth-table
covers: [E03-REQ-49, E03-REQ-50, E03-REQ-51, E03-REQ-52, E03-REQ-53, E03-REQ-54, E03-REQ-56, E03-REQ-57]
okrs: [OKR-5, OKR-6]
invariants: [INV-4, INV-7]
context: [_bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md, _bmad-output/initiative-tichu-app/tickets/epic-ui-overhaul/design/DESIGN.md, _bmad-output/initiative-tichu-app/tickets/epic-ui-overhaul/design/EXPERIENCE.md, docs/link-test.md, _bmad-output/initiative-tichu-app/deferred-work.md]
after: [4]
refined: true
hitl: true
risk: medium
---

# A player drops and rejoins on the phone, and 4 phones finish their test matches

## Description

Every phone shows which seat waits for its player and which seat a stand-in bot plays. The host player can seat a stand-in bot or a new player, a player who comes back gets the seat, and a joiner learns when the table is lost. Q and friends then play the 5 test matches with 4 phones and measure the time to the table.

The table host and the table joiner of story 2 already do all of this: the seat waits, the stand-in bot plays, the player gets the seat back, a new player waits for a seat. Story 4 put the table on the phones and left these cases with no screen: a match stands still when a seat waits, and no phone says why. This story adds what the players see and tap.

The story is built before any phone has run the Bluetooth link. Q said on 2026-12-24 to go on and to test everything at the end. The checks run on the fake radio, and the rows on real phones stay open for Q.

## Requirements

- **E03-REQ-49 — Drop notice:** WHILE a seat waits for its player, the app shall show the wait at that seat on every phone.
- **E03-REQ-50 — Stand-in notice:** WHILE a stand-in bot holds a seat, the app shall show the name of the dropped player with the seat.
- **E03-REQ-51 — Rejoin offer:** WHEN the app starts after it left a running match, the app shall offer to rejoin that table.
- **E03-REQ-52 — Table lost message:** WHEN the remote game session reports the table as lost, the app shall tell the player that the match has ended.
- **E03-REQ-53 — Host leaves:** IF the host player asks to leave a running match, THEN the app shall ask for a confirmation before it ends the table.
- **E03-REQ-54 (OKR-5) — Drops on the result:** WHEN a Bluetooth match ends, the app shall show the host player the number of drops and of rejoins.
- **E03-REQ-56 — Stand-in on the phone:** WHILE a seat waits for its player, the app shall offer the host player a stand-in bot with a choice of its level.
- **E03-REQ-57 — Waiting player on the phone:** WHILE a player waits for a seat, the app shall let the host player choose a bot seat for the player.

## Invariants & Boundaries

- Binding invariants: `INV-4` (One game state), `INV-7` (Two languages)
- Every phone reads the wait and the stand-in from the holders of its session view (AD-5, AD-6). The match screen gets no second source for the state of a seat.
- The match screen stays the screen of the solo match (E03-REQ-45). What only a table has reaches it through one optional object of the table. A solo match passes none and looks as before.
- The host starts no bot by itself and runs no time limit for a seat (Q, 2026-12-23). The app adds no such timer.
- The table protocol, the table schema and the engine schema do not change. The host counts its drops and rejoins and its time to 4 seated players in memory; the counts go to no other phone.
- The record for the rejoin offer is a stored value: it has a schema version, and a record that the app cannot read is dropped with a log line (AD-8).
- The screens follow `DESIGN.md` and `EXPERIENCE.md` of E05: a notice lies on the wood as text, a question is a sheet of paper, no new colour comes in, and at most one ochre button is on a screen.
- Out of scope, v1: a match that survives the loss of the host. A host that leaves ends the table.
- Out of scope, until a phone has shown what the radio does: a host whose Bluetooth goes off and on during a table. The entry stays in `deferred-work.md`. The seats of the joiners wait, each joiner reads "table lost" after 60 s, and the host player can leave.
- Out of scope, until a phone has shown the need: a way out of the stage "Leaving the table" when the radio does not answer (`deferred-work.md`).
- Out of scope, E04: a screen for the app log, the settings, and a change of the player name.
- A Bluetooth match is not saved (non-goal of the epic). The record for the rejoin offer holds no game state.
- The 5 test matches and the 2 measures are work of Q and friends on 4 phones. The story is not done before them.

## Verification

| Case / ID | Input / Condition | Expected Observable Output | Check Method |
| --- | --- | --- | --- |
| E03-REQ-49 | A match of a host and 2 joiners; the link of one joiner breaks | The host and the other joiner show at that seat that it waits for its player, by the name of the player; the notice goes away when the player is back | Widget test on the fake radio, 3 controllers |
| E03-REQ-49 | The turn is at the seat that waits | The line in the middle of the table names the player that the table waits for, on every phone | Widget test on the fake radio |
| E03-REQ-49, E03-REQ-33 | The same, on the phone whose link broke | A line says that the phone has no link to the table and tries again; it goes away when the link is back | Widget test on the fake radio |
| E03-REQ-56 | The host player taps the seat that waits | A sheet names the player and offers each bot level of the table; a joiner who taps the seat gets the sheet with no buttons | Widget test on the fake radio |
| E03-REQ-56, E03-REQ-21 | The host player picks a level on that sheet | The sheet closes; a bot of that level plays the seat, and the match goes on | Widget test on the fake radio |
| E03-REQ-50 | A stand-in bot holds a seat | Every phone shows at the seat that a bot plays for the player, by the name of the player; the sheet of the seat names the level and what the bot may know (INV-2) | Widget test on the fake radio |
| E03-REQ-50, E03-REQ-22 | The player of that seat comes back | Every phone shows the name of the player at the seat with no notice, and the phone of the player shows its hand | Widget test on the fake radio |
| E03-REQ-57 | A third phone joins a running match of a host, one joiner and 2 bots | The phone shows that it waits for a seat; the host shows on the round result that the player waits, by name, with a button | Widget test on the fake radio |
| E03-REQ-57, E03-REQ-55 | The host player taps the button on the round result and picks one of the 2 bot seats | The player holds the seat on every phone; the phone of the player shows the match screen with the round result | Widget test on the fake radio |
| E03-REQ-57 | A player waits, and the round is not at its end | The host shows no button to seat the player | Widget test on the fake radio |
| E03-REQ-57 | A player waits at a table with no bot seat; and the match of the table ends while a player waits | The phone of the player says that no seat is free; at the end of the match it is back on the list with the text that the table is closed | Widget test on the fake radio |
| E03-REQ-51 | A joiner leaves a running match, or its app stops; the app starts again | A sheet names the table and offers to go back to it, with "Back to the table" and "No" | Widget test with the storage of the tests |
| E03-REQ-51, E03-REQ-22 | The player taps "Back to the table" while the table still runs | The phone looks for the table, joins it with no further tap, and shows the match screen with the seat of the player | Widget test on the fake radio |
| E03-REQ-51 | The player taps "No"; the app starts again | No sheet | Widget test with the storage of the tests |
| E03-REQ-51 | The match of the joiner ends with its result, or the table is closed or lost; the app starts again | No sheet | Widget test on the fake radio |
| E03-REQ-51 | The stored record is no JSON, or has another schema version | No sheet, a log line, and the record is gone | Unit test |
| E03-REQ-51 | The player taps "Back to the table", and the table is gone | The list of tables shows with a line that the phone looks for that table; every other step of the list works and ends the search for it | Widget test on the fake radio |
| E03-REQ-52 | A joiner has no link to the host for 60 s during a match | The phone says that the link to the table was lost and that the match has ended, with a way home; no raw error text | Widget test on the fake radio (the test of story 4, with the text of this story) |
| E03-REQ-53 | The host player taps "Leave the match" or the back button of the phone while the match runs | A sheet asks whether to end the table for all players; "Stay" changes nothing; "End the table" closes the table, and each joiner reads that the host has closed it | Widget test on the fake radio |
| E03-REQ-53 | The host player goes home from the match result | No question | Widget test |
| E03-REQ-53 | A joiner taps "Leave the match" or the back button while the match runs | A sheet asks whether to leave and says that the player can come back; "Leave" makes the seat wait on the other phones | Widget test on the fake radio |
| E03-REQ-54 | A match of a table with 2 drops and 1 rejoin ends | The match result of the host shows 2 drops and 1 rejoin; the result of a joiner shows no such line | Widget test on the fake radio, unit test of the host |
| E03-REQ-54 | A match of a table with no drop ends | The match result of the host shows 0 drops and 0 rejoins | Widget test on the fake radio |
| OKR-6 | 3 joiners are seated 38 s after the host opened the table (fake clock); and a table that starts with a bot | The match result of the host shows that 4 players were seated after 38 s; with a bot the line is not there | Unit test of the host, widget test |
| INV-4 | A match on the fake radio with a drop, a stand-in bot, a rejoin and a new player | After each of these steps the host and each joiner show the same state version and the same holders | Test on the fake radio |
| INV-7 | Every new text and sheet on a German phone | No English text; Swiss spelling | Widget test |
| INV-7, layout | The match screen with a seat that waits, with a stand-in bot, and with the line of a waiting player on the round result; each new sheet; at 800 x 360 and at 568 x 320, in both languages | No overflow, and no text under another one | Layout test, as for the screens of E05 |
| Solo match | The match screen and the result of a solo match | As before this story: no notice, no question at "Leave the match", no line on drops | The widget tests of E01, E02 and E05, unchanged |
| E03-REQ-49 to 51, device | During a match on 4 phones one player turns Bluetooth off for 30 s and on again | The other 3 phones show the wait; the player gets the seat back with no tap | Q and friends on 4 phones |
| OKR-5, OKR-6, device | 5 matches on 4 phones, iPhone and Android mixed | Q counts the matches that finish with no unrecovered drop (3 of 5 is Passable) and reads the time to 4 seated players on the result of the host (60 s is Passable) | Q and friends on 4 phones |

Verify: During a match on 4 phones one player turns Bluetooth off for 30 s and on again and gets the seat back; Q counts the matches of 5 that finish with no unrecovered drop and stops the time from "create game" until 4 players are seated.

## References

- parent — _bmad-output/initiative-tichu-app/tickets/epic-bluetooth-table/epic-bluetooth-table.md, sections Requirements and Notes
- architecture — _bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md (AD-5, AD-6, AD-8, conventions on text and errors)
- design — _bmad-output/initiative-tichu-app/tickets/epic-ui-overhaul/design/DESIGN.md and EXPERIENCE.md (look, places, words)
- table logic — `packages/tichu_table/lib/src/table_host.dart` (`seatStandIn`, `waitingPlayers`, `seatWaitingPlayer`) and `seat_driver.dart` (`HumanHolder.waiting`, `BotHolder.standInFor`), built in story 2
- table screens — `app/lib/table/` and `app/lib/match/match_screen.dart`, built in story 4
- deferred work — _bmad-output/initiative-tichu-app/deferred-work.md, the entries of stories 2 and 4 that name story 5

## Notes

- Decision: 2026-12-23, Q ("1c, 2b, 3b"): a seat whose player dropped waits until the host player decides, the host player picks the level of the stand-in bot, and a new player can join between rounds.
- Decision: 2026-12-24, Q: "cant test yet. but merge and continue. i will test everything at the end". The story is built on the untested Bluetooth link.
- Assumption: the notice of a seat is one short line at the name of the seat: "waits" under the name of the player, and "Bot for Anna" for a stand-in bot. The name of a seat is the place to tap, as for the bot information of E05.
- Assumption: no sheet opens by itself when a player drops. A link often comes back within seconds, and a sheet over the cards would stop the host player in a move. When the table waits for that seat, the line in the middle says so, and the host reads there that a tap on the name seats a bot.
- Assumption: the host player seats a waiting player from the round result, the only time when the host allows it (E03-REQ-55). The line and its button show only there.
- Assumption: a player who leaves a running match on purpose gets the rejoin offer too, as a dropped player does (assumption of the epic on E03-REQ-24). The offer is a sheet on the home screen at the start of the app. It stays until the player answers it, or until the app learns that the match is over.
- Assumption: the app finds the table for a rejoin by the Bluetooth id of the host phone or by the name of the table in the list. The address of a phone can change, so the name counts too. 2 hosts nearby with the same first 8 bytes of the name can lead the offer to the wrong table; the host then seats the player as a new one or refuses.
- Assumption: a joiner is asked before it leaves a running match, like the host. The back gesture of an Android phone starts at the edge of the screen, where the hand lies, and a leave by mistake makes 3 players wait.
- Assumption: the host shows the time from "Create a table" until 4 players were seated on its match result, with the drops. So Q needs no stopwatch for OKR-6. The log screen of E04 will show the same times.
- Assumption: a player who waits for a seat when the match ends is sent back to the list with the text of a closed table. The table protocol has one message for the end of a table, and it gets no second one for this case.
- Question for Q, with the phone test: whether a host whose Bluetooth went off should end the table at once with a text. Today the seats wait and the joiners read "table lost" after 60 s.

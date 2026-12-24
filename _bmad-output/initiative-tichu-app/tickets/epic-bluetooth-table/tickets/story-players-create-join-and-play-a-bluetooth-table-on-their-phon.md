---
id: 4
type: story
title: "Players create, join and play a Bluetooth table on their phones"
parent: epic-bluetooth-table
covers: [E03-REQ-39, E03-REQ-40, E03-REQ-41, E03-REQ-42, E03-REQ-43, E03-REQ-44, E03-REQ-45, E03-REQ-46, E03-REQ-47, E03-REQ-48]
okrs: [OKR-6]
invariants: [INV-2, INV-3, INV-7]
context: [_bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md, _bmad-output/initiative-tichu-app/tickets/epic-ui-overhaul/design/DESIGN.md, _bmad-output/initiative-tichu-app/tickets/epic-ui-overhaul/design/EXPERIENCE.md, docs/link-test.md, _bmad-output/initiative-tichu-app/deferred-work.md]
after: [3, '2.4', epic-ui-overhaul]
refined: true
hitl: true
risk: medium
---

# Players create, join and play a Bluetooth table on their phones

## Description

A player creates a table, the others find it in a list and join, the host player arranges seats and bot levels and starts the match, and each phone shows the match screen for its seat. The screens use the look of E05. Q and one more phone play a match to the end.

The story is built before any phone has run the Bluetooth link of story 3. Q said on 2026-12-24 to go on and to test everything at the end. So the checks of this story run on the fake radio of story 3, and the row on real phones stays open.

## Requirements

- **E03-REQ-39 — Player name:** WHEN a player creates or joins a table for the first time, the app shall ask for the name of the player.
- **E03-REQ-40 — Create a table:** WHEN a player creates a table, the app shall let the player choose the target points of the match.
- **E03-REQ-41 — Bot level of a seat:** WHILE the table is open, the app shall let the host player choose the bot level of each empty seat.
- **E03-REQ-42 — Join from the list:** WHEN a player picks a table from the list, the app shall join the table and show its seating.
- **E03-REQ-43 — Seating screen:** WHILE the table is open, the app shall show each seat with its player or bot and its team on every phone.
- **E03-REQ-44 — Start on every phone:** WHEN the host player starts the match, the app shall open the match screen for the seat of each player.
- **E03-REQ-45 — Match screen:** The app shall show a Bluetooth match on the match screen of the solo match.
- **E03-REQ-46 — Bot information at the table:** The app shall show the declared information of each bot at the table on every phone.
- **E03-REQ-47 — Join refused:** IF the host refuses a join, THEN the app shall tell the player the reason.
- **E03-REQ-48 — Bluetooth not ready:** IF Bluetooth is off or the app has no Bluetooth permission, THEN the app shall tell the player what to switch on.

## Invariants & Boundaries

- Binding invariants: `INV-2` (Declared bot information), `INV-3` (No server), `INV-7` (Two languages)
- The screens follow `DESIGN.md` and `EXPERIENCE.md` of E05: cards and names lie on the wood, everything to read or answer is a sheet of paper, at most one ochre button is on a screen, and no new colour comes in.
- The match of a table runs on the match screen of the solo match (E03-REQ-45). The screen changes only where a table differs: no "Play again" after a table match, and a text when the table is gone.
- The host player moves players between the seats of the open table: the verify line of the story asks for it, and the host of story 1 can do it (E03-REQ-06).
- The joiners must see the bot of each empty seat and the target points before the start (E03-REQ-43, E03-REQ-46). The seating message of the table protocol carries both from this story on. The 2 new fields are optional, because the link test of story 3 opens tables without them. So the protocol version stays at 1.
- The Bluetooth transport, the table host and the table joiner of stories 1 to 3 are used as they are, apart from that message.
- Out of scope, story 5: the notice of a seat that waits for its player, the stand-in bot on the phone, a seat for a player who arrives during the match, the offer to rejoin after a restart of the app, the question before the host player ends a running match, and the drops on the result. Until then a match stands still while a seat waits for its player, and a table ends when the host player leaves.
- Out of scope, E04: a later change of the player name, and the bot limits of a table. A table offers the 4 levels with the limits that the level screen of the solo match holds at that time.
- A Bluetooth match is not saved (non-goal of the epic). A saved solo match stays as it is while the player is at a table.
- The link test of story 3 stays on the home screen until Q has run the device tests. Its removal is a line of the epic for the time after the gate.
- The release build keeps no INTERNET permission (INV-3).

## Verification

| Case / ID | Input / Condition | Expected Observable Output | Check Method |
| --- | --- | --- | --- |
| E03-REQ-39 | A player with no stored name taps "Create a table" or a table of the list | A sheet asks for the name; the step goes on with the name when the player confirms, and nothing happens when the player closes the sheet | Widget test |
| E03-REQ-39 | A player with a stored name does the same; the app starts again | No sheet; the stored name is used, also after the restart | Widget test with the storage of the tests |
| E03-REQ-39 | A name of spaces only, and a name of more than 16 characters | The button of the sheet is off for the empty name; the field takes no 17th character | Widget test |
| E03-REQ-40 | The host player opens the menu of the target points on the open table and picks 500 | The table shows 500 on the host and on each joiner; the match that starts has the target 500 | Widget test on the fake radio |
| E03-REQ-41 | The host player taps an empty seat and picks another level | The seat shows the level on every phone; the match starts with a bot of that level in that seat | Widget test on the fake radio |
| E03-REQ-41 | A joiner takes a seat for which the host player chose a level, and leaves again | The seat shows the player, and after that the level of before | Unit test of the controller |
| E03-REQ-42 | 2 hosts advertise; a player opens "Play with friends" | The list shows both tables by the names of their hosts; a tap on one shows its seating with the own seat | Widget test on the fake radio |
| E03-REQ-43 | A host with 2 joiners and one empty seat | Every phone shows 4 seats around the table with the own seat at the bottom: each with the name of its player or the level of its bot, and with "you", "your partner" or "opponent" | Widget test on the fake radio, 3 controllers |
| E03-REQ-43, E03-REQ-06 | The host player taps a seat and swaps it with another one | Every phone shows the new seating; the joiner that was moved sees its own seat at the bottom | Widget test on the fake radio |
| E03-REQ-44 | The host player taps "Start match" with 1 joiner | Both phones show the match screen, each with its own hand; the 2 empty seats play with their bots | Widget test on the fake radio |
| E03-REQ-44 | An open table with no joiner | "Start match" is off | Widget test |
| E03-REQ-45 | A host and a joiner play a match to 250 points on the fake radio, with bots that play the seats of the 2 players through the screens' game sessions | Both reach the match result with the same score; the result of the table has no "Play again" | Test on the fake radio |
| E03-REQ-45 | The host player leaves during the match | The joiner sees a text that the host has closed the table and a way home; no raw error text | Widget test on the fake radio |
| E03-REQ-45 | The host player goes home from the match result | The joiner still sees the result and can go home | Widget test on the fake radio |
| E03-REQ-46, INV-2 | A player taps the seat of a bot on the open table, as host and as joiner; and taps the name of a bot seat during the match on the phone of a joiner | A sheet names the level and what the bot may know | Widget test |
| E03-REQ-47 | A fourth player picks a table with 3 joiners; a player with another protocol version picks a table | The list stays, and a text says that the table is full, or that the 2 phones run different versions of the app | Widget test on the fake radio |
| E03-REQ-48 | Bluetooth is off at the start, or goes off while the list shows; the player gave no permission; the phone cannot host | A text says what to switch on or to allow; "Create a table" on a phone that cannot advertise says that this phone can only join | Widget test with the states of the fake radio |
| E03-REQ-34 | A phone is at a table, from "Create a table" or the join to the way home | The app keeps the screen on in that time and lets it go after | Widget test with a fake of the wake lock |
| INV-7 | Every new screen on a German phone | No English text; Swiss spelling | Widget test |
| INV-7, layout | Every new screen at 800 x 360 and at 568 x 320, in both languages | No overflow, and no button under another one | Layout test, as for the screens of E05 |
| Protocol | A seating message with bots and target points, and one with neither | Both pass the JSON form and come back equal; a message with neither has the bytes of before this story | Unit test in `tichu_table` |
| INV-3 | The release APK of CI | No INTERNET permission | CI step of story 3 |
| E03-REQ-42 to 45, device | Q creates a table on one phone, joins it from a second phone, moves a player to another seat, starts the match, and both phones play it to the result screen | As written; Q notes the time from "Create a table" until the joiner is seated | Q on 2 phones, after the device tests of story 3 |

Verify: Q creates a table on one phone, joins it from a second phone, moves a player to another seat, starts the match, and both phones play it to the result screen.

## References

- parent — _bmad-output/initiative-tichu-app/tickets/epic-bluetooth-table/epic-bluetooth-table.md, section Requirements
- architecture — _bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md (AD-5, AD-6, AD-7, AD-8, conventions on text and errors)
- design — _bmad-output/initiative-tichu-app/tickets/epic-ui-overhaul/design/DESIGN.md and EXPERIENCE.md (look, places, words)
- link test — docs/link-test.md and `app/lib/link_test/` (the same radio, as a test tool)
- deferred work — _bmad-output/initiative-tichu-app/deferred-work.md, the entry on a refused joiner that says hello again

## Notes

- Decision: 2026-12-24, Q: "cant test yet. but merge and continue. i will test everything at the end". The story is built on the untested Bluetooth link, and its phone row waits for Q.
- Assumption: the home screen gets one more button, "Play with friends". It opens one screen that looks for tables at once and offers "Create a table" beside the list, so a join is 2 taps.
- Assumption: the app asks for the name at the first "Create a table" or the first tap on a table, in a sheet with one field. A name has 1 to 16 characters. The list of tables shows the first 8 bytes of the name of the host (story 3); the seating shows the whole name.
- Assumption: the open table looks like the table of the match from above: the own seat at the bottom, the partner at the top, the opponents left and right. The words "you", "your partner" and "opponent" name the teams, with no colour and no badge.
- Assumption: the host player taps a seat to change it. The sheet of a seat offers a swap with each other seat and, for an empty seat, the 4 bot levels. A joiner taps a bot seat to read what the bot may know.
- Assumption: the target points are a menu on the open table of the host, with the choices of the solo match and 1,000 at the start. Each empty seat starts with the level "Rules".
- Assumption: "Start match" needs at least one joiner. A table with bots only is a solo match.
- Assumption: a table plays one match. After the result every player goes home; "Play again" at a table can come with story 5 or later.
- Assumption: a phone at a table keeps its screen on (E03-REQ-34 of story 3, now for the real table).
- Assumption: a player who joins a table whose match runs sees one line that the host can give a seat between rounds. The host cannot do that on the phone before story 5.
- Question for Q, with the phone test: the words "Play with friends" and "Mit Freunden spielen" for the entry, and whether the host should confirm before a back gesture closes an open table.

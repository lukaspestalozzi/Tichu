---
id: 1
type: story
title: "The app remembers the match choices and the player after a restart"
parent: epic-app-shell
covers: [E04-REQ-01, E04-REQ-02, E04-REQ-03, E04-REQ-04, E04-REQ-05, E04-REQ-06, E04-REQ-07, E04-REQ-08]
okrs: []
invariants: [INV-7]
context: [_bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md, _bmad-output/initiative-tichu-app/deferred-work.md]
after: ["1.3", "2.4", "3.5"]
refined: true
hitl: false
risk: low
---

# The app remembers the match choices and the player after a restart

## Description

The app stores the bot levels, the limits and the target points of the last solo match and shows them on "Who sits where?" after a restart. The settings and the player record get a stored form with a schema version, which story 2 extends with the language and the memory helper.

## Requirements

- **E04-REQ-01 — Stored match choices:** WHEN the player taps "Start match" on "Who sits where?", the app shall store the match choices of the screen.
- **E04-REQ-02 — Match choices after a restart:** WHEN the player opens "Who sits where?", the app shall show the stored match choices.
- **E04-REQ-03 — First start:** WHILE the storage holds no settings, the app shall use the first-start values.
- **E04-REQ-04 — Limits at a table:** WHEN the host player opens a Bluetooth table, the app shall offer the bot levels with the stored limits.
- **E04-REQ-05 — Schema version:** The app shall store the settings and the player record as JSON with a schema version.
- **E04-REQ-06 — Unreadable settings:** IF the stored settings are unreadable, THEN the app shall delete them and use the first-start values.
- **E04-REQ-07 — Unknown level:** IF the stored match choices names a bot level that the app does not offer, THEN the app shall use "Rules" for that seat.
- **E04-REQ-08 — Unreadable player record:** IF the stored player record is unreadable, THEN the app shall delete it and make a new player id with no name.

## Invariants & Boundaries

- Binding invariants: `INV-7` (Two languages). The story adds no text for the player.
- Must not change: what "Who sits where?" offers and how it looks; the match of "Play again", which has the bots and the target points of the match that ended; the saved solo match and the record for the rejoin offer; the rules of a player name (1 to 16 characters); the player id as a table host reads it.
- Must not change: a "Back" from "Who sits where?" stores nothing.
- The stored settings have room for the language and the switch of the memory helper of story 2. This story stores their first-start values and shows no way to change them.

## Verification

| Case / ID | Input / Condition | Expected Observable Output | Check Method |
| --- | --- | --- | --- |
| E04-REQ-01, E04-REQ-02 | The player picks "Search" at the left seat, "Random" at the partner, 80 deals and 2 s for "Search", 500 target points, and taps "Start match"; then a new app on the same storage opens "Who sits where?" | The same level at each seat, the same 2 limits and 500 target points | Widget test with a second app on the same storage |
| E04-REQ-01 | The player changes the choices on "Who sits where?" and goes back with no start; a new app opens the screen | The choices of the last started match, not the changed ones | Widget test |
| E04-REQ-01 | A stored choice of "Search" at the left seat; the player continues a saved match that has "Random" there, plays it to the end and taps "Play again"; a new app opens "Who sits where?" | "Search" at the left seat: "Play again" stores nothing | Widget test |
| E04-REQ-02 | The app starts and the player taps "New match" before the storage has answered | "Who sits where?" opens with the stored match choices, never with the first-start values in place of stored ones | Widget test with a storage that answers late |
| E04-REQ-03 | An empty storage | "Rules" at each bot seat, the preset limits of each search level, 1,000 target points; the language of the phone; the memory helper on | Unit test of the settings, widget test |
| E04-REQ-04 | A stored match choices with 80 deals and 2 s for "Search"; a new app opens "Play with friends", creates a table and opens the sheet of an empty seat | The level "Search" of the table has 80 deals and 2 s | Widget test on the fake radio |
| E04-REQ-04 | The app starts and the player taps "Play with friends", or "Back to the table" of the rejoin offer, before the storage has answered | The table gets the levels with the stored limits | Widget test with a storage that answers late |
| E04-REQ-05 | A started match, and a player who gave a name at a table | The stored text of the settings and of the player record is JSON with a schema version each; the storage has no bare `player_id` or `player_name` written by this build | Unit test on the stored text |
| E04-REQ-06 | Stored settings that are no JSON, JSON of another shape, a schema version 2, a value out of its range (target points that the menu does not offer, limits that the menus do not offer) | The stored settings are deleted, the app log has one line, the screens use the first-start values, and the next start of a match stores settings again | Unit test, one case for each input |
| Assumption on a storage that fails | The storage throws at the read or at the write of the settings | The app shows the first-start values, the match starts, and the app log has a line | Unit test, widget test |
| E04-REQ-07 | Stored settings that name a level number that the app does not offer at one seat | "Rules" at that seat, the other seats and values as stored | Unit test |
| E04-REQ-08 | A stored player record that is no JSON, has another schema version, or holds an id that is no player id | The record is deleted; the next table gets a new player id and asks for the name | Unit test, widget test on the fake radio |
| Assumption on a name that is no name | A stored player record with a good id and a name that is no name | The id stays, the name counts as none | Unit test |
| E04-REQ-05 | A player gives the name at the first table; a new app on the same storage creates a table | No name sheet; the host has the same player id and name | Widget test on the fake radio |
| Solo match | Every test of the app that exists before this story | Passes with no change of an expectation, apart from tests that read the stored keys `player_id` and `player_name` | `flutter test` |

Verify: Q sets up a solo match with other levels, limits and target points, starts it, closes the app fully, opens it and taps "New match": "Who sits where?" shows the same choices.

## References

- parent — _bmad-output/initiative-tichu-app/tickets/epic-app-shell/epic-app-shell.md, section Requirements (the words "match choices", "settings", "player record", "first-start values", "unreadable")
- architecture — _bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md (AD-6, AD-8; conventions Storage, Match setup, Errors, Logging)
- deferred work — _bmad-output/initiative-tichu-app/deferred-work.md, the entry on the player id and the player name with no schema version

## Notes

- Assumption: the settings are one stored value with one schema version, and the player record is another one. A change of the settings never touches the player id.
- Assumption: the old bare values `player_id` and `player_name` are not read any more and not deleted. Each build so far needs an uninstall for the next one, so no phone carries them over (Boundaries of the epic).
- Assumption: the app reads the settings one time at its start and keeps them in memory. A storage that throws at the read or at the write costs only the memory of the choice: the app writes a log line and the match goes on, as the saved match and the rejoin record do it today. This is no exception that is caught to hide a bug (spine, Errors): the storage is an outside system.
- Assumption: a stored player record with a good player id and a name that is no name keeps the id, and the name counts as none, as the app reads the 2 values today. Any other fault makes the record unreadable (E04-REQ-08).
- Assumption: a stored value outside what the menus offer makes the whole settings unreadable (E04-REQ-06); only an unknown level has its own rule (E04-REQ-07), because a later build can offer fewer levels.

---
id: 2
type: story
title: "A bot holds the seat of a dropped player until the player rejoins"
parent: epic-bluetooth-table
covers: [E03-REQ-19, E03-REQ-20, E03-REQ-21, E03-REQ-22, E03-REQ-23, E03-REQ-24, E03-REQ-25, E03-REQ-26, E03-REQ-27, E03-REQ-28, E03-REQ-29, E03-REQ-30, E03-REQ-55]
okrs: [OKR-5]
invariants: [INV-1, INV-4, INV-6]
context: [_bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md, _bmad-output/initiative-tichu-app/deferred-work.md]
after: [1]
refined: true
hitl: false
risk: medium
---

# A bot holds the seat of a dropped player until the player rejoins

## Description

When a joiner loses the link during a match, the table waits for the player until the host player asks for a stand-in bot of a chosen level. The player gets the seat back at the rejoin, and a new player can take a bot seat between rounds. A joiner that has lost the host for 60 s reports the table as lost. The story builds on the table protocol of story 1. It has no radio and no screen, and it runs in CI with random drops.

## Requirements

- **E03-REQ-19 — Dropped seat:** WHEN the link to a joiner breaks during a match, the host shall tell every other phone that the seat waits for its player.
- **E03-REQ-20 — Stand-in on request:** WHEN the host player asks for a stand-in at a waiting seat, the host shall give the seat to a stand-in bot.
- **E03-REQ-21 — Level of the stand-in:** The stand-in bot shall play at the bot level that the host player chose in the request.
- **E03-REQ-22 — Rejoin:** WHEN the phone of a dropped player connects again with its player id, the host shall give the seat back to the player.
- **E03-REQ-23 — State after a rejoin:** WHEN a player rejoins, the host shall send the current table snapshot to the phone of the player.
- **E03-REQ-24 — Leave:** WHEN a player leaves a running match on purpose, the host shall handle the seat as the seat of a dropped player.
- **E03-REQ-25 — New player during a match:** WHEN a phone with an unknown player id asks to join a running match, the host shall keep its player waiting for a seat.
- **E03-REQ-26 — End by the host:** WHEN the host player ends the table, the host shall tell every joiner that the table has ended.
- **E03-REQ-27 — Table lost:** IF a joiner has no link to the host for 60 s, THEN the remote game session shall report the table as lost.
- **E03-REQ-28 — Replaced driver:** WHEN the table replaces the driver of a seat, the table shall apply no later move of the old driver.
- **E03-REQ-29 (OKR-5) — Drop log:** WHEN a player drops or rejoins, the host shall write a log line with the seat and the time.
- **E03-REQ-30 — Drop gate:** WHEN a commit changes a package, the CI workflow shall fail if a match with random drops and rejoins over the in-memory link fails.
- **E03-REQ-55 — Seat for a new player:** WHEN the host player gives a bot seat to a waiting player at the end of a round, the host shall seat the player there.

## Invariants & Boundaries

- Binding invariants: `INV-1` (Legal moves only), `INV-4` (One game state), `INV-6` (Bot time limit)
- Must not change: the app. The story changes `tichu_table` and the CI workflow only. No screen, no Bluetooth code.
- Must not change: a solo match, a simulated match and the table matches of story 1. Their tests pass as they are. A saved solo match stays readable: the table snapshot keeps schema version 2, and the 2 new fields of a seat holder are optional, as the optional fields of a bot specification are.
- The table protocol keeps version 1. No phone runs it yet: the first transport is story 3.
- Q's decision of 2026-12-23: the table waits for a dropped player. No bot takes the seat by itself and no time limit runs on the host. The match stands still while the waiting seat must act.
- Only the table of the host calls `apply` (AD-5). A waiting seat and a stand-in bot are seat holders in the table snapshot, so every phone learns them from the snapshot and from nothing else.
- A stand-in bot is a bot of the table: it gets the seat view and the time budget (AD-7), and the table plays a fallback move when it is late (INV-6).
- The loss of the host ends the table for the joiners (non-goal of the epic: a match that survives the loss of the host).
- The screens that show a waiting seat, the stand-in offer and a waiting player are story 5.

## Verification

| Case / ID | Input / Condition | Expected Observable Output | Check Method |
| --- | --- | --- | --- |
| E03-REQ-19, E03-REQ-29 | The link to the joiner of seat 2 breaks during a match of 4 players | The next table snapshot names seat 2 as a human seat that waits for its player, with the name of the player; the 2 other joiners and the host player get it; the log has one line with the seat and the time | Unit test with a fixed clock |
| E03-REQ-19 | The waiting seat must act | The table applies no move for the seat and asks no bot for it; the moves of other seats that the rules allow still go through | Unit test |
| E03-REQ-20, E03-REQ-21 | The host player asks for a stand-in with a bot specification at the waiting seat | The next snapshot names a bot with that specification at the seat, with the name of the player that it stands in for; the bot plays the seat | Unit test |
| E03-REQ-20 | The host player asks for a stand-in at a seat that does not wait: a seat with its player, a bot seat, the seat of the host player | The call fails with a state error and the table does not change | Unit test |
| INV-6 | A stand-in bot that gives no answer | The table plays a fallback move for the seat after the time limit and counts a bot fault | Unit test |
| E03-REQ-22, E03-REQ-23, E03-REQ-29 | The phone of the dropped player connects again and says hello with its player id, at a waiting seat; the same at a seat with a stand-in bot | The next snapshot names the player as the holder of the seat; the phone gets the seating with its seat and the current snapshot; its game session shows that state version; the log has one line with the seat and the time | Unit test |
| E03-REQ-22 | A phone says hello with the player id of a player whose link the host still holds | The new link gets the seat and the host closes the old link | Unit test |
| E03-REQ-22, INV-4 | A player rejoins and then sends a legal move | The host accepts it; all 4 sessions show the same state version | Unit test |
| E03-REQ-23 | A joiner had a move with no answer when the link broke | The session does not send the move again; `send` completes with null when the session shows the snapshot of the rejoin | Unit test |
| E03-REQ-24 | A joiner closes its table during a match | The host handles the seat as in E03-REQ-19 | Unit test |
| E03-REQ-25 | A phone with an unknown player id says hello during a match with a bot seat | The host keeps the link, lists the player as waiting and sends the seating with no seat for the phone; the match goes on | Unit test |
| E03-REQ-25 | The same at a table with no bot seat | The host refuses the phone with the reason code for a full table | Unit test |
| E03-REQ-55 | The host player gives a bot seat to a waiting player while the round result shows | The next snapshot names the player at the seat; every phone gets the new seating; the phone of the player gets its seat and the snapshot and has a game session | Unit test |
| E03-REQ-55 | The same during a round, for a seat with a stand-in bot, and for a player who does not wait | The call fails with a state error and the table does not change | Unit test |
| E03-REQ-26 | The host player ends the table during a match | Every joiner and every waiting player gets the message that the table has ended; each game session reports the table as ended by the host | Unit test |
| E03-REQ-26 | The match of the host stops on an error | The joiners get the same message | Unit test |
| E03-REQ-27 | A joiner has no link to the host for 60 s, with a test timer | The game session reports the table as lost and takes no move | Unit test |
| E03-REQ-27 | The link comes back after 59 s | The session reports no loss and shows the snapshot of the rejoin | Unit test |
| E03-REQ-28, INV-1 | The table replaces the driver of a seat in each microtask after the old driver answered | No snapshot after the replacement holds a move of the old driver | Unit test over the microtask steps |
| E03-REQ-28 | A stand-in bot answers after the player took the seat back | The table does not apply the answer | Unit test |
| E03-REQ-30, INV-4 | A push that changes a package | A CI step plays 100 table matches with random drops, stand-ins and rejoins from fixed seeds and fails on a failed match or on a session that differs from the host | GitHub Actions |

Verify: The CI run of the commit shows a step that plays matches with random drops and rejoins over the in-memory link with 0 failed matches, and a test shows that a player who rejoins gets the seat and the current game state.

## References

- parent — _bmad-output/initiative-tichu-app/tickets/epic-bluetooth-table/epic-bluetooth-table.md, section Requirements
- architecture — _bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md (AD-4, AD-5, AD-7, AD-8)
- deferred work — _bmad-output/initiative-tichu-app/deferred-work.md, entry on `Table._step` and `_interrupted`

## Notes

- Decision: 2026-12-23, Q ("1c, 2b, 3b"): the table waits for a dropped player until the host player decides; the host player picks the level of the stand-in bot; a new player can join between rounds (epic Notes).
- Decision: 2026-12-23. The table snapshot keeps schema version 2. A human holder gets the optional field `waiting`, and a bot holder gets the optional field `standInFor` with the name of the player. A snapshot with neither field has the JSON form of today, so a saved solo match stays readable. This settles the open point in the epic Notes.
- Assumption: the transport connects again by itself. The link gives "peer connected" for the host again, and the joiner says hello again with its player id. The in-memory link gets a way to break and restore the connection of a joiner for tests.
- Assumption: the newest link of a player id holds the seat. A hello with the id of a seated player takes the seat over, also when the host has not seen the old link break yet. This closes the note of story 1 on a second joiner with the same player id.
- Assumption: a move with no answer at the moment of the break is dropped on both sides. The player sees the table of the rejoin and moves again. So a move that the player chose before a stand-in bot played is never applied later.
- Assumption: a joiner that the host refuses at the rejoin reports the table as lost at once.
- Assumption: a waiting player gets no table snapshot before the seat. A phone with an unknown player id is refused as "table full" when no bot seat exists.
- Assumption: a new player can take a seat that a bot holds from the start. The seat of a stand-in bot stays with its player (epic Notes).
- Assumption: when the match of the host stops on an error, the host tells the joiners that the table has ended. This closes the note of story 1.
- Assumption: the simulation runner drops joiners at random table snapshots. Each dropped joiner comes back with or without a stand-in bot in between, or stays away with a stand-in bot to the end. A new player between rounds has unit tests and is not part of the random runs.

---
id: 1
type: story
title: "Four game sessions play a match over the in-memory link"
parent: epic-bluetooth-table
covers: [E03-REQ-01, E03-REQ-02, E03-REQ-03, E03-REQ-04, E03-REQ-05, E03-REQ-06, E03-REQ-07, E03-REQ-08, E03-REQ-09, E03-REQ-10, E03-REQ-11, E03-REQ-12, E03-REQ-13, E03-REQ-14, E03-REQ-15, E03-REQ-16, E03-REQ-17, E03-REQ-18]
okrs: [OKR-6]
invariants: [INV-1, INV-4]
context: [_bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md]
after: ['1.4']
refined: true
hitl: false
risk: medium
---

# Four game sessions play a match over the in-memory link

## Description

A host opens a table, 3 joiners join over the in-memory link and are seated, and the 4 game sessions play a match to the end with the same game state on each. No radio and no screen: the story builds the link interface, the table protocol and the game session of a joiner, and it runs in CI.

## Requirements

- **E03-REQ-01 — In-memory link:** The table package shall provide an in-memory link that connects a host and its joiners in one test process.
- **E03-REQ-02 — Join:** WHILE the table is open, the host shall seat each joiner that asks to join.
- **E03-REQ-03 — Version check:** IF the first message of a joiner names another protocol version or schema version, THEN the host shall refuse the joiner with a reason code.
- **E03-REQ-04 — Full table:** IF a joiner asks to join a table that has 3 joiners, THEN the host shall refuse the joiner with a reason code.
- **E03-REQ-05 — First seat:** WHEN the host seats a joiner, the host shall give the joiner the free seat with the lowest number.
- **E03-REQ-06 — Seat change:** WHEN the host player moves a player to another seat of the open table, the host shall swap the holders of the 2 seats.
- **E03-REQ-07 — Seating on every phone:** WHEN the seating changes, the host shall send the seating to every joiner.
- **E03-REQ-08 — Joiner gone before the start:** WHEN the link to a joiner breaks at an open table, the host shall free the seat of the joiner.
- **E03-REQ-09 — Bots in empty seats:** WHEN the host player starts the match, the host shall seat a bot of the chosen level in each empty seat.
- **E03-REQ-10 — Snapshot to every joiner:** WHEN the state version rises, the host shall send the table snapshot to every joiner.
- **E03-REQ-11 — View of a joiner:** WHEN a joiner receives a table snapshot with a higher state version, the remote game session shall publish the seat view of its seat.
- **E03-REQ-12 — Old snapshot:** IF a joiner receives a table snapshot whose state version is not higher, THEN the remote game session shall ignore the snapshot.
- **E03-REQ-13 — Proposal:** WHEN the player of a joiner sends a move, the remote game session shall send the move to the host as a proposal.
- **E03-REQ-14 — Rejection:** IF the rules engine rejects a proposal, THEN the host shall answer the joiner with the reason code.
- **E03-REQ-15 — Stale proposal:** IF a proposal arrives with a state version that is not the current one, THEN the host shall reject the proposal.
- **E03-REQ-16 — Unreadable message:** IF the host receives a message that the table protocol cannot read, THEN the host shall close the link to that joiner.
- **E03-REQ-17 (OKR-6) — Time to table:** The host shall write a log line with the time when the table opens and when the match starts.
- **E03-REQ-18 — Table gate:** WHEN a commit changes a package, the CI workflow shall fail if a match of 4 game sessions over the in-memory link fails.

## Invariants & Boundaries

- Binding invariants: `INV-1` (Legal moves only), `INV-4` (One game state)
- Must not change: the app. The story changes `tichu_table` and the CI workflow only. No screen, no Bluetooth code, no new dependency of a package on Flutter or a plugin (AD-9).
- Must not change: a solo match and a simulated match. Their tests pass as they are, and a saved match of today stays readable: the JSON form of the table snapshot keeps schema version 2.
- Only the table of the host calls `apply` (AD-5). The remote game session never changes its snapshot itself; it shows a move as done only after a new snapshot (AD-6).
- The table protocol uses only the link interface (AD-9). Its messages are JSON with a protocol version; a table snapshot in a message is the JSON form of AD-8, unchanged.
- A drop during a match is story 2. In this story the table waits for a seat whose link broke during the match, as it waits for any human.
- The joiner's side of an unreadable message: the remote game session sets its `failure`, as for any error that stops a session.

## Verification

| Case / ID | Input / Condition | Expected Observable Output | Check Method |
| --- | --- | --- | --- |
| E03-REQ-01 | A host end and 3 joiner ends of the in-memory link in one test | Each end gets "peer connected", every message arrives whole and in the order of sending, and a closed end gives "peer disconnected" on the other side | Unit test |
| E03-REQ-02, E03-REQ-05 | 3 joiners ask to join an open table, one after the other | The joiners hold the seats 1, 2 and 3 in that order; the host player holds seat 0 | Unit test |
| E03-REQ-03 | A first message with protocol version + 1; another with another schema version | The host refuses each with the reason code for a version mismatch and seats nobody | Unit test |
| E03-REQ-04 | A fourth joiner asks to join | The host refuses with the reason code for a full table; the seating does not change | Unit test |
| E03-REQ-06, E03-REQ-07 | The host player moves the player of seat 1 to seat 2; then to an empty seat | The holders of the 2 seats are swapped; each joiner receives the new seating and reads its own seat from it | Unit test |
| E03-REQ-08 | The link to a seated joiner breaks at the open table | The seat is empty in the seating of the host and of the other joiners; a new joiner gets the free seat with the lowest number | Unit test |
| E03-REQ-09 | The host player starts the match with 1 joiner and a bot specification for each of the 2 empty seats | The first table snapshot holds 2 human holders with their names and 2 bot holders with those specifications | Unit test |
| E03-REQ-02 | A joiner asks to join after the start of the match | The host refuses with a reason code (story 2 lets a seated player back in) | Unit test |
| E03-REQ-10, E03-REQ-11, INV-4 | A match of 1 host player and 3 joiners; each player sends a legal move when the seat can act | After each accepted move all 4 game sessions show the same state version, and each view equals the seat view of the host's snapshot for that seat | Test over whole matches |
| E03-REQ-12 | A joiner gets the snapshots of versions 5, 4 and 5 again | The view stays at version 5 and no listener is called for the 2 late ones | Unit test |
| E03-REQ-13, E03-REQ-14, INV-1 | The player of a joiner sends a move that the rules reject | `send` completes with the reject reason of the engine; the state version stays; no other phone gets a message | Unit test |
| E03-REQ-13 | The player of a joiner sends a legal move | `send` completes with null after the new view was published | Unit test |
| E03-REQ-15 | A proposal that names the state version before the current one | The host rejects it with the reason code for a stale proposal and does not call `apply` | Unit test |
| E03-REQ-16 | Bytes that are no message of the protocol, from a seated joiner | The host closes the link to that joiner, writes a log line and goes on with the others; no exception leaves the host | Unit test |
| E03-REQ-17, OKR-6 | A table opens and its match starts | The log callback gets one line for each event with the time in ISO 8601 UTC | Unit test with a fixed clock |
| E03-REQ-18 | A push that changes a package | A CI step plays 200 matches of 4 game sessions over the in-memory link, with players that send random legal moves from fixed seeds, and fails on a failed match or on 2 sessions that differ | GitHub Actions |
| E03-REQ-18 | The same step with 1 joiner and 2 bots | 0 failed matches | Same run |

Verify: The CI run of the commit shows a step that plays matches of 4 game sessions over the in-memory link with 0 failed matches, and a test shows the same state version on all 4 sessions after each move.

## References

- parent — _bmad-output/initiative-tichu-app/tickets/epic-bluetooth-table/epic-bluetooth-table.md, section Requirements
- architecture — _bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md (AD-4, AD-5, AD-6, AD-8, AD-9; convention Versions on the link)

## Notes

- Decision: 2026-12-23 (epic Notes). The story comes before the device tests of the Bluetooth link. It needs no radio; a failed device test changes only the transport of story 3.
- Assumption: the first message of a joiner carries the protocol version, the schema versions of the game state and of the table snapshot, a player id and the name of the player. The player id is a random text that the caller passes in; story 2 uses it for the rejoin.
- Assumption: the host player sits at seat 0 at the start and can move to another seat like every player.
- Assumption: the seating is a message of its own. A table snapshot exists only from the start of the match, because it holds a game state.
- Assumption: the game session of the host player is the local game session of today, extended to a table with more than one human seat. The plan decides whether that is one class or two.
- Assumption: a joiner has no bot report (`botReport` is null, as the interface says today).
- Assumption: the size of a message is not limited in this story. Story 3 measures table snapshots on real phones and packs the bytes if needed.

---
type: epic
title: "E03: Bluetooth table"
parent: initiative-tichu-app
covers: [CAP-5, CAP-6]
okrs: [OKR-5, OKR-6]
invariants: [INV-1, INV-2, INV-3, INV-4, INV-6, INV-7]
sources:
  - _bmad-output/initiative-tichu-app/initiative-tichu-app.md
  - _bmad-output/initiative-tichu-app/prd-tichu-app/prd-tichu-app.md
companions:
  - _bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md
after: []
refined: true
risk: high
---

# E03: Bluetooth table

## Description

One match on 4 phones, iPhone and Android mixed, with bots in empty seats. The host creates a table, players nearby join over Bluetooth, and the host assigns seats and teams. A bot takes the seat of a player who drops, and the player can rejoin. In v1 the match ends when the host drops.

## Outcome

Q and friends play one Tichu match together on their own phones with no server and no Wi-Fi.

## OKRs

| ID | Measure | Baseline | Passable | Good | Excellent | How Measured | Owning Stories |
| --- | --- | --- | --- | --- | --- | --- | --- |
| OKR-5 | Matches with 4 phones (iPhone and Android mixed) that finish with no unrecovered drop | none | 3 of 5 | 5 of 5 | 10 of 10 | Q counts test matches with friends | S2, S3, S5 |
| OKR-6 | Time from "create game" until 4 players are seated | none | 60 s | 30 s | 15 s | Stopwatch during the same test matches | S1, S3, S5 |

## Invariants

- **INV-1 — Legal moves only:** The rules engine shall reject every move that violates the Tichu rules, from a human or from a bot.
- **INV-2 — Declared bot information:** The app shall show to the players which information each bot can access.
- **INV-3 — No server:** The app shall run a complete match with no internet connection.
- **INV-4 — One game state:** All phones at a Bluetooth table shall show the same game state after each move.
- **INV-6 — Bot time limit:** IF a bot exceeds the Passable band of bot move time (OKR-4), THEN the app shall play a legal fallback move for the bot.
- **INV-7 — Two languages:** The app shall show every user-visible text in English and in German.

## Requirements

The words of this section: the host is the table on the phone of the player who created it. A joiner is another phone at the table. A player is a person. The seating says who holds each seat before the match starts. A stand-in bot plays the seat of a player who is away.

Stories 1 and 2 need no radio and no screen: they run in CI over the in-memory link. Story 3 puts the link on Bluetooth and is the gate on real phones. Stories 4 and 5 build the screens and wait for the look of E05.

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
- **E03-REQ-31 — Bluetooth link:** The app shall connect the phones of a table over Bluetooth Low Energy with no other network.
- **E03-REQ-32 — Tables nearby:** WHEN a player looks for tables, the app shall list each open table in Bluetooth range with the name of its host player.
- **E03-REQ-33 — Reconnect:** WHEN the Bluetooth link to the host breaks, the app shall try to connect to the same table again until the player leaves.
- **E03-REQ-34 — Screen on:** WHILE a phone is at a table, the app shall keep the screen of the phone on.
- **E03-REQ-35 — Link test:** The app shall offer a link test that plays matches between phones over Bluetooth with a bot at every seat.
- **E03-REQ-36 (OKR-5, OKR-6) — Link test log:** The link test shall log the time of each connect, the size and delay of each table snapshot, and each drop.
- **E03-REQ-37 — Whole messages:** The Bluetooth link shall deliver each message with the same bytes that the sender gave.
- **E03-REQ-38 (OKR-5, OKR-6) — Device gate:** The Bluetooth link shall pass the device tests H1 to H4 and H6 of the tech evaluation in the link test.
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
- **E03-REQ-49 — Drop notice:** WHILE a seat waits for its player, the app shall show the wait at that seat on every phone.
- **E03-REQ-50 — Stand-in notice:** WHILE a stand-in bot holds a seat, the app shall show the name of the dropped player with the seat.
- **E03-REQ-51 — Rejoin offer:** WHEN the app starts after it left a running match, the app shall offer to rejoin that table.
- **E03-REQ-52 — Table lost message:** WHEN the remote game session reports the table as lost, the app shall tell the player that the match has ended.
- **E03-REQ-53 — Host leaves:** IF the host player asks to leave a running match, THEN the app shall ask for a confirmation before it ends the table.
- **E03-REQ-54 (OKR-5) — Drops on the result:** WHEN a Bluetooth match ends, the app shall show the host player the number of drops and of rejoins.
- **E03-REQ-55 — Seat for a new player:** WHEN the host player gives a bot seat to a waiting player at the end of a round, the host shall seat the player there.
- **E03-REQ-56 — Stand-in on the phone:** WHILE a seat waits for its player, the app shall offer the host player a stand-in bot with a choice of its level.
- **E03-REQ-57 — Waiting player on the phone:** WHILE a player waits for a seat, the app shall let the host player choose a bot seat for the player.

## Story Coverage Matrix

| Story | Chunky Vertical Slice | Requirements Covered | Binding Invariants | OKRs Moved |
| --- | --- | --- | --- | --- |
| **S1** | Four game sessions play a match over the in-memory link | E03-REQ-01 to E03-REQ-18 | INV-1, INV-4 | OKR-6 |
| **S2** | A bot holds the seat of a dropped player until the player rejoins | E03-REQ-19 to E03-REQ-30, E03-REQ-55 | INV-1, INV-4, INV-6 | OKR-5 |
| **S3** | Phones play a bot match over Bluetooth in the link test | E03-REQ-31 to E03-REQ-38 | INV-3, INV-4 | OKR-5, OKR-6 |
| **S4** | Players create, join and play a Bluetooth table on their phones | E03-REQ-39 to E03-REQ-48 | INV-2, INV-3, INV-7 | OKR-6 |
| **S5** | A player drops and rejoins on the phone, and 4 phones finish their test matches | E03-REQ-49 to E03-REQ-54, E03-REQ-56, E03-REQ-57 | INV-4, INV-7 | OKR-5, OKR-6 |

## Done when

- 4 phones, iPhone and Android mixed, finish 3 of 5 matches with no unrecovered drop (OKR-5 Passable).
- 4 players are seated within 60 s after "create game" (OKR-6 Passable).
- A dropped player rejoins and takes the seat back from the bot.
- All multi-phone logic except the BLE transport passes in CI with the in-memory link.
- The Bluetooth link passes the device tests H1 to H4 and H6 in the link test on real phones.

## Boundaries

- Non-goal in v1: a match that survives the loss of the host.
- Non-goal in v1: a saved Bluetooth match. Only a solo match is saved.
- Non-goal in v1: a new player who takes the seat of another human. A new player gets a bot seat, and only at the end of a round.
- Non-goal: protection of hidden cards between the phones. Every phone gets the full table snapshot (AD-5).
- Touch point: rules engine, table loop, game session and game screen — used and extended; owner: epic-rules-engine-and-solo-match.
- Touch point: the look of the screens — used by stories 4 and 5; owner: epic-ui-overhaul.
- Touch point: the settings (a later change of the player name) — owner: epic-app-shell.
- Touch point: `prototypes/ble_link` and its CI workflow — story 3 takes what works into the app and removes both.

## References

- parent — _bmad-output/initiative-tichu-app/initiative-tichu-app.md, section Capabilities
- prd — _bmad-output/initiative-tichu-app/prd-tichu-app/prd-tichu-app.md, section Epic map (E03)
- architecture — _bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md (AD-4, AD-5, AD-6, AD-8, AD-9)
- device tests — _bmad-output/initiative-tichu-app/tech-evaluation-stack-and-link/tech-evaluation-stack-and-link.md, section Spike and verification (H1 to H6)
- device test instructions — docs/link-test.md (the prototype and its README were removed in story 3)

## Notes

- Decision: 2026-12-22, Q: "Assume it works. I did not have time to test it yet, but continue anyway." The BLE star stays an untested assumption. The epic is planned so that a failed device test changes only the transport of story 3 (AD-9).
- Decision: 2026-12-23. The epic is refined before the device tests, against the earlier note that the tests come first. Reason: Q said to continue with the roadmap, and stories 1 and 2 need neither the radio nor a screen.
- Decision: 2026-12-23. Five stories in one ordered lane. Stories 1 and 2 hold all multi-phone logic and run in CI. Story 3 is the first story that needs real phones, and it is the gate for the riskiest part. Stories 4 and 5 build the screens after E05, so that each screen is built one time in the final look (Q's decision in the Notes of E05).
- Decision: 2026-12-23. No epic PRD and no UX design for this epic at hobby stakes. The PRD, the spine and Q's earlier answers settle the multi-phone rules. The screens of stories 4 and 5 get their design references when E05 has them.
- Decision: 2026-12-23. The riskiest part, the radio, cannot be the first story: it needs Q's phones, and it needs the table protocol of story 1 to send real data. Q can run the tests T1 to T5 of the prototype at any time before story 3; a result changes nothing in stories 1 and 2.
- Decision: 2026-12-23, Q ("1c, 2b, 3b"), on a player who loses the link: the table waits until the host player decides. No bot takes the seat by itself and no time limit runs (E03-REQ-20). The match stands still while the seat must act.
- Decision: 2026-12-23, Q: the host player picks the level of the stand-in bot (E03-REQ-21, E03-REQ-56).
- Decision: 2026-12-23, Q: a new player can join a running match between rounds (E03-REQ-25, E03-REQ-55, E03-REQ-57).
- Assumption: a new player gets a seat that a bot holds, not a stand-in for a dropped player, and the host player chooses which. "Between rounds" is the time from the result of a round to the start of the next one.
- Assumption: a player who leaves on purpose is handled like a dropped player (E03-REQ-24): the seat waits, the host player can ask for a stand-in, and the player can come back.
- Assumption: a stand-in bot plays until the player rejoins; the rejoin takes the seat back at once, also in the middle of a round (E03-REQ-22).
- Decision: 2026-12-23, from the review of story 1. The host checks the state version of a proposal when the proposal arrives (E03-REQ-15). A proposal that named the current version and then waits behind the move of another seat goes to the table like the move of a local player: the session of E01 hands such a move in again, and the rules engine checks it on the new game state (INV-1). The 4 exchanges of a round arrive this way.
- Assumption: a player is recognised at a rejoin by a random player id that the app makes one time and keeps on the phone. The first message of a joiner carries the id and the name of the player.
- Assumption: the host player sits at seat 0. Joiners get the seats 1, 2 and 3 in the order of their arrival, and the host player can move every player before the start (E03-REQ-05, E03-REQ-06).
- Assumption: a joiner that has lost the host waits 60 s and then reports the table as lost (E03-REQ-27). The number changes when the device tests show real reconnect times.
- Assumption: the app asks for the name of the player one time and remembers it. E04 lets the player change it in the settings.
- Assumption: each human player confirms the next round, as in a solo match. A bot and a stand-in bot confirm at once.
- Assumption: the link test of story 3 is a plain screen with a log, reached from the home screen. Story 4 removes it or moves it into a debug build.
- Assumption: a table snapshot may take up to 1 s from the host to a joiner. Story 3 measures size and delay on real phones and packs the bytes if the delay is longer (AD-8).
- Assumption: a seat that waits for its player and a seat with a stand-in bot are part of the table snapshot, so every phone shows them. This changes the JSON form of the seat holders. Story 2 decided on 2026-12-23: the 2 new fields of a seat holder are optional, the schema version stays at 2, and a saved solo match stays readable.
- From the E01 retrospective, for the slicing: the open window in the table loop after a driver change (R1) is E03-REQ-28 in story 2. The size of a table snapshot against the 2 kB that the spine first assumed (S5) is measured in story 3. Both entries are in `deferred-work.md`.
- Open question: paid Apple Developer Program (PRD OQ-5). Owner: Q, before friends with iPhones test this epic. A free account allows 3 iPhones, and each install ends after 7 days.
- Open question: which phones run the device gate of story 3. H1 needs one iPhone and one Android phone, H3 a third device, H6 a fourth. An iPhone build needs the Mac. Owner: Q, before story 3 starts.
- Parked: OKR-3 with a human partner (Notes of E02). It can be measured when story 4 is on the phones. Owner: Q.

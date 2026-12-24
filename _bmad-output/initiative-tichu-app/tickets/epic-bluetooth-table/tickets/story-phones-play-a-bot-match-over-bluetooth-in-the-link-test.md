---
id: 3
type: story
title: "Phones play a bot match over Bluetooth in the link test"
parent: epic-bluetooth-table
covers: [E03-REQ-31, E03-REQ-32, E03-REQ-33, E03-REQ-34, E03-REQ-35, E03-REQ-36, E03-REQ-37, E03-REQ-38]
okrs: [OKR-5, OKR-6]
invariants: [INV-3, INV-4]
context: [_bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md, _bmad-output/initiative-tichu-app/tech-evaluation-stack-and-link/tech-evaluation-stack-and-link.md, docs/link-test.md, _bmad-output/initiative-tichu-app/deferred-work.md]
after: [2]
refined: true
hitl: true
risk: high
---

# Phones play a bot match over Bluetooth in the link test

## Description

The link of stories 1 and 2 runs over Bluetooth Low Energy between real phones. A plain link test in the app plays matches with a bot at every seat and logs connect times, snapshot sizes, delays and drops. Q runs the device tests with it. The story takes the usable parts of the prototype into the app and removes the prototype.

This is the first story of the epic that needs real phones. Nothing of the Bluetooth link has run on a device yet: the prototype was built in CI only.

## Requirements

- **E03-REQ-31 — Bluetooth link:** The app shall connect the phones of a table over Bluetooth Low Energy with no other network.
- **E03-REQ-32 — Tables nearby:** WHEN a player looks for tables, the app shall list each open table in Bluetooth range with the name of its host player.
- **E03-REQ-33 — Reconnect:** WHEN the Bluetooth link to the host breaks, the app shall try to connect to the same table again until the player leaves.
- **E03-REQ-34 — Screen on:** WHILE a phone is at a table, the app shall keep the screen of the phone on.
- **E03-REQ-35 — Link test:** The app shall offer a link test that plays matches between phones over Bluetooth with a bot at every seat.
- **E03-REQ-36 (OKR-5, OKR-6) — Link test log:** The link test shall log the time of each connect, the size and delay of each table snapshot, and each drop.
- **E03-REQ-37 — Whole messages:** The Bluetooth link shall deliver each message with the same bytes that the sender gave.
- **E03-REQ-38 (OKR-5, OKR-6) — Device gate:** The Bluetooth link shall pass the device tests H1 to H4 and H6 of the tech evaluation in the link test.

## Invariants & Boundaries

- Binding invariants: `INV-3` (No server), `INV-4` (One game state)
- The Bluetooth transport implements the link interface of story 1 and nothing else of the table knows it (AD-9). It lives in `app/`, because it needs a plugin; `tichu_engine`, `tichu_bots` and `tichu_table` stay pure Dart.
- The table protocol, the host and the joiner of stories 1 and 2 are used as they are. A fault that the device tests find in them is fixed there with a test over the in-memory link.
- The host is the Bluetooth peripheral and each joiner is a central, as the tech evaluation chose. The plugin is `universal_ble`, as in the prototype.
- The release build keeps no INTERNET permission (INV-3); the CI check for it stays.
- The link test is a plain screen with a log. It gets no design and no German text review beyond the 2 languages of every text (INV-7); story 4 removes it or moves it to a debug build. It adds one entry to the home screen and changes no other screen, so that the work of E05 on the screens is not touched.
- The story removes `prototypes/ble_link` and the workflow `.github/workflows/ble-link-prototype.yml`.
- A failed device gate does not block the merge of the code: it is recorded, and the fallback of the tech evaluation applies. Only the transport of this story changes then (AD-9).

## Verification

| Case / ID | Input / Condition | Expected Observable Output | Check Method |
| --- | --- | --- | --- |
| E03-REQ-37 | Messages of 0, 1, one packet minus 1, one packet, 4,096 and 20,000 bytes through the framing, with frames of 20 to 509 bytes | Each message arrives with the same bytes; 2 messages in a row stay 2 messages | Unit test |
| E03-REQ-37 | A frame that is cut, doubled or from the middle of a message | The receiver reports a broken link for that peer and gives no wrong message to the table | Unit test |
| E03-REQ-31 | The transport on a fake of the Bluetooth plugin: a joiner connects, both sides send, the joiner leaves | The events and messages of the link interface, as the in-memory link gives them in story 1 | Unit test with a fake plugin |
| E03-REQ-31, INV-4 | A host and 2 joiners on the fake plugin play a match with the table host and table joiner of story 2 | Every game session shows the state version of the host after each move | Unit test with a fake plugin |
| E03-REQ-32 | 2 hosts advertise; a joiner looks for tables | The list has both tables with the names of their host players, each cut to the 8 bytes that an advertisement holds | Unit test with a fake plugin |
| E03-REQ-33 | The fake plugin breaks the connection of a joiner; later the host is in range again | The joiner end gives "peer disconnected", tries again until it is connected and gives "peer connected"; after `close` it tries no more | Unit test with a fake plugin and a test timer |
| E03-REQ-34 | A phone opens or joins a table in the link test; then it leaves | The screen lock is off while the phone is at the table and on again after | Widget test with a fake of the wake lock |
| E03-REQ-35 | The link test on the fake plugin: one host, 2 joiners, a bot at every seat, target 250 points | The match reaches its end on all 3; the log names the end and the score | Widget or unit test |
| E03-REQ-36 | The same run | The log has a line for each connect with its time, for each table snapshot with its size in bytes and its delay, and for each drop and rejoin; "Copy log" gives the whole log | Unit test with a fixed clock |
| INV-3 | The release APK of CI | No INTERNET permission; the Bluetooth permissions are there | CI step |
| E03-REQ-38, H1 | Q: iPhone as host and Android as joiner play a short link-test match (target 250 points); then "Reconnect 20 times" on the joiner; the roles swapped | The match ends on both phones with the same score; 20 of 20 reconnects give the seat back, in each direction | Q on 2 phones, log pasted into the thread |
| E03-REQ-38, H2 | The same run | Median time from "join" to "seated" under 10 s | Q, from the log |
| E03-REQ-38, H3 | One host and 2 joiners play a long link-test match (target 5,000 points) for 60 minutes, with each device as host | The log shows no session that lost the table; every drop recovers by itself within 15 s | Q, from the log |
| E03-REQ-38, H4 | A joiner turns Bluetooth off for 10 s and on; a joiner walks out of range and back | The joiner has its seat back within 15 s each time | Q, from the log |
| E03-REQ-38, H6 | The same as H3 with 3 joiners | Same as H3 | Q, when a fourth device is there |
| E03-REQ-36, AD-8 | The logs of the H3 run | The largest table snapshot in bytes and the longest delay are known; a delay above 1 s leads to packed bytes in this story | Q's log, read by the builder |

Verify: Q installs the build on an iPhone and an Android phone, runs the link test with each phone as host, and the log shows the pass marks of H1 to H4; H6 follows with 4 devices.

## References

- parent — _bmad-output/initiative-tichu-app/tickets/epic-bluetooth-table/epic-bluetooth-table.md, section Requirements
- architecture — _bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md (AD-8, AD-9; Assumptions, BLE link and Snapshot size)
- device tests — _bmad-output/initiative-tichu-app/tech-evaluation-stack-and-link/tech-evaluation-stack-and-link.md, section Spike and verification (H1 to H6)
- device test instructions — docs/link-test.md (replaces the README of the prototype, which this story removed)
- deferred work — _bmad-output/initiative-tichu-app/deferred-work.md, entries on the size of a table snapshot and on the drop gate

## Notes

- Decision: 2026-12-22, Q: "Assume it works. I did not have time to test it yet, but continue anyway." The story is built before any device test. Its link test replaces the tests T1 to T4 and T6 of the prototype, so Q tests one time.
- Question for Q: which devices run the gate. An iPhone needs a build from the Mac (free account: the install lasts 7 days). 2 Android phones can run everything except the mixed table of H1.
- Assumption: in the link test a bot plays every seat, also the seats of the host player and of the joiners: the bot of a joiner runs on the phone of the joiner and sends its moves as proposals. So the test has the traffic of a real match and needs no player.
- Assumption: the delay of a table snapshot is measured on the host: the time from the send of a snapshot to a short receipt of the joiner. The receipt is a message of the link test and not of the table protocol.
- Assumption: the list of tables shows the first 8 bytes of the name of the host player, because a Bluetooth advertisement has no room for more next to the service id. The full name comes with the seating after the join. A table that is gone stays in the list until the player looks again.
- Assumption: one table plays one match. The link test has 2 lengths: 250 points for a short match and 5,000 points for the hour of H3. The bots move about once a second, like the bots of a solo match.
- Assumption: H5 (screen lock and background) has no pass mark. The log of the link test shows what happens, and Q notes it.
- Assumption: the Mac is no test device of this story. The app has no macOS build; H3 runs with phones.
- From the review of story 2: the drop gate of CI never plays a rejoin while a message is on its way. The H3 and H4 runs do. A fault there gets a test over the in-memory link first.

---
title: 'Phones play a bot match over Bluetooth in the link test'
type: feature
ticket: '3'
created: '2026-12-23'
status: built
baseline_revision: '2a5d14d2817f958a6d66104a47b2782154ff42af'
route: full
route_source: auto
risk: high
review: quick
review_source: pinned
lenses_ran: [quick]
review_loop_iteration: 0
context:
  - _bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md
  - _bmad-output/initiative-tichu-app/tickets/epic-bluetooth-table/epic-bluetooth-table.md
  - _bmad-output/initiative-tichu-app/tickets/epic-bluetooth-table/tickets/story-phones-play-a-bot-match-over-bluetooth-in-the-link-test.md
  - _bmad-output/initiative-tichu-app/tech-evaluation-stack-and-link/tech-evaluation-stack-and-link.md
  - docs/link-test.md
  - _bmad-output/initiative-tichu-app/deferred-work.md
---

<frozen-after-approval reason="human-owned intent — do not modify unless human renegotiates">

## Intent

**Traces:** E03-REQ-31, E03-REQ-32, E03-REQ-33, E03-REQ-34, E03-REQ-35, E03-REQ-36, E03-REQ-37, E03-REQ-38, OKR-5, OKR-6, INV-3, INV-4, AD-8, AD-9

**Problem:** The table of stories 1 and 2 runs over an in-memory link only. No phone can open or join a table, and nothing of the Bluetooth link has run on a device: the prototype in `prototypes/ble_link` was built in CI and never started.

**Approach:** The app gets a Bluetooth Low Energy transport behind the `Link` interface of `tichu_table`: the host is a peripheral, each joiner is a central, messages travel as frames. The transport talks to the plugin `universal_ble` through 2 small port interfaces, so that unit tests run it on a fake radio. A plain link-test screen, reached from the home screen, lets a phone host or join a table and plays the match with a bot at every seat; it logs connects, the size and delay of each table snapshot, drops and rejoins. The prototype and its workflow are removed. Q runs the device tests H1 to H4 (and H6 with a fourth device) with the APK of CI.

Q chose "Build it now" on 2026-12-23: the story is built before any device test. Q has not read the story; its Notes mark the builder's choices as assumptions.

## Boundaries & Constraints

**Always:** AD-9: the transport implements `Link` and nothing else of the table knows Bluetooth; `tichu_engine`, `tichu_bots` and `tichu_table` get no dependency on Flutter or a plugin. The link contract of stories 1 and 2 holds on Bluetooth: whole messages in the order of sending (E03-REQ-37), `PeerDisconnected` before any event of a new connection, no message of an old connection after it, `PeerConnected` again when the transport is back. INV-3: the release APK has no INTERNET permission. INV-7: every text of the link-test screen is in the English and the German ARB file. Every Bluetooth call of the plugin is behind a port, so that each line of logic of the transport runs in a unit test.

**Never:** No change to `TableHost`, `TableJoiner`, the table protocol or any file of `tichu_table`, unless a test over the in-memory link shows a fault there first. No change to the match screen, the level screen or any screen but one entry on the home screen. No designed look for the link test. No packing of table snapshots (only if Q's logs show a delay above 1 s). No macOS build. No claim in a document that the Bluetooth link works on a device: only Q's logs can say that.

## I/O & Edge-Case Matrix

| ID | Scenario | Input / State | Expected Output / Behavior | Error Handling |
|----|----------|--------------|---------------------------|----------------|
| E03-REQ-37 | Framing | Messages of 0, 1, payload minus 1, payload, 4,096 and 20,000 bytes; frame lengths 20, 23, 185 and 509 | The frames rebuild the same bytes; 2 messages in a row stay 2 messages | A frame length that leaves no payload: `ArgumentError` |
| E03-REQ-37 | Broken frames | A frame shorter than its header, a frame that is missing, doubled, or from the middle of a message | The receiver gives no message and reports the stream of that peer as broken | The transport ends the connection to that peer, with a log line |
| E03-REQ-31 | Host link | A fake radio: a central subscribes, writes frames, unsubscribes; another one disconnects | `PeerConnected` at the subscription, `MessageReceived` for each whole message, `PeerDisconnected` at the unsubscription or the disconnect; `peers` follows | A write from a central that is not subscribed is ignored with a log line |
| E03-REQ-31 | Host send | `send` of 2 long messages to one peer in the same moment, and to 2 peers | The frames of one message are not mixed with frames of another for the same peer; each peer gets frames of at most its own notify length | `send` to a peer that is not connected: `StateError` |
| E03-REQ-31 | Host disconnect | `disconnect(peerId)` and `close()` | The peer gets a close frame after the frames that wait, and the joiner end ends the connection; the host end counts the peer as gone at once and ignores its later writes; `close` stops advertising | none |
| E03-REQ-31 | Joiner link | The joiner end connects to a table of the fake radio | Connect, service discovery, MTU request, subscription; then `PeerConnected('host')`; frames of at most MTU minus 3 bytes | A step that fails ends the attempt and the connection; the next attempt follows (see reconnect) |
| E03-REQ-33 | Reconnect | The radio breaks the connection; the host is reachable again after 3 failed attempts; with a test timer | `PeerDisconnected('host')` one time, then attempts with a pause between them: first the known device, then a scan for the table; `PeerConnected('host')` when one works | `close()` ends the attempts and the scan; no event after `close` |
| E03-REQ-33 | Break on purpose | `dropNow()` on the joiner end | The connection ends like a break of the radio, and the reconnect brings it back | none |
| E03-REQ-32 | Tables nearby | 2 hosts advertise with the service id; one device advertises another service | The finder lists the 2 tables with device id and name; a second advertisement of the same device does not double it | A host with no name is listed with an empty name |
| E03-REQ-32 | Name in the advertisement | Host player names "Q", "Maximilian", "Zoë-Ánna" | The advertised name is the longest prefix of the name that has at most 8 UTF-8 bytes and cuts no character | none |
| E03-REQ-31, INV-4 | Table over the fake radio | `TableHost` on the host link and 2 `TableJoiner` on joiner links, frame length 20 for one joiner; a match with random legal moves | Every session shows the state version of the host after each move, as in the tests of story 1 | none |
| E03-REQ-33, E03-REQ-22 | Rejoin over the fake radio | The radio breaks one joiner during the match and lets it back | The seat waits, the joiner connects again, says hello and has its seat and the current snapshot | none |
| E03-REQ-35 | Link test, host | "Host a table", 2 joiners join, "Start" with the short length | The host session and both joiner sessions reach the end of the match; a bot plays every seat, each on its own phone; the log has the score | Bluetooth off or no peripheral mode: a text on the screen and a log line, no exception |
| E03-REQ-35 | Link test, joiner | "Join a table", pick a table from the list | The phone is seated; its bot plays its seat by proposals; "Leave" closes the table joiner and returns to the start of the link test | A refusal or a lost table: its reason in the log and on the screen |
| E03-REQ-36 | Log | The same run with a fixed clock | One line for each connect with the time it took, for each table snapshot with its state version, its size in bytes and the delay to the receipt of each joiner, for each drop and each rejoin with the time it took; "Copy log" puts all lines on the clipboard | none |
| E03-REQ-38, H1 | Reconnect 20 times | The button on a joiner during a match | 20 times: break on purpose, wait for the seat and the snapshot of the rejoin, one log line with the time; then a summary with the count that worked, the median and the slowest | A rejoin that takes more than 60 s counts as failed |
| E03-REQ-34 | Screen on | The phone hosts or joins; then it leaves | The wake lock is on from the start of the role to its end | none |
| INV-3 | Permissions | The merged manifest of the release APK | The Bluetooth permissions of the prototype; no INTERNET | The CI step fails on INTERNET, as today |
| Clean-up | Prototype | The repository after the story | No `prototypes/ble_link`, no `.github/workflows/ble-link-prototype.yml`; the tech evaluation and the spine name the link test of the app as the place of the device tests | none |

</frozen-after-approval>

## Code Map

- `prototypes/ble_link/lib/framing.dart`, `ble_host.dart`, `ble_joiner.dart`, `joiner_controller.dart`, `main.dart` -- the never-run prototype: the calls of `universal_ble` 3.4.2, the service ids, the reconnect idea, the permission and wake-lock calls
- `prototypes/ble_link/android/app/src/main/AndroidManifest.xml`, `ios/Runner/Info.plist` -- the Bluetooth permissions and usage texts
- `packages/tichu_table/lib/src/link.dart` -- the `Link` contract and `MemoryLink` (the model for the behaviour of an end)
- `packages/tichu_table/lib/src/table_host.dart`, `table_joiner.dart` -- used as they are
- `packages/tichu_table/lib/src/simulation.dart` -- `_SeatPlayer`: how a bot plays a human seat through a game session
- `app/lib/home_screen.dart`, `app/lib/app.dart`, `app/lib/main.dart` -- where the entry and the dependencies of the link test go
- `app/lib/app_log.dart`, `app/lib/storage.dart` -- the log lines of the app and the stored values (`shared_preferences`)
- `app/lib/l10n/app_en.arb`, `app_de.arb` -- texts; `app/test/l10n_test.dart` checks both
- `app/pubspec.yaml`, `app/android/app/src/main/AndroidManifest.xml`, `app/ios/Runner/Info.plist`
- `.github/workflows/ci.yml` -- jobs `app`, `android` (permission check), `ios`; `.github/workflows/ble-link-prototype.yml`

## Tasks & Acceptance

**Execution:**
- [x] `app/lib/ble/framing.dart` -- frames and reassembly from the prototype, with a close frame and a broken-stream result instead of a silent drop -- E03-REQ-37
- [x] `app/lib/ble/ble_ports.dart` -- `BlePeripheralPort` and `BleCentralPort`: the few calls and streams that the transport needs, with plain Dart types
- [x] `app/lib/ble/ble_host_link.dart` -- `BleHostLink implements Link` on `BlePeripheralPort`: advertise with the cut name, peers by subscription, send queues, close frame -- E03-REQ-31, E03-REQ-32
- [x] `app/lib/ble/ble_joiner_link.dart` -- `BleJoinerLink implements Link` on `BleCentralPort`: connect, reconnect until `close`, `dropNow` -- E03-REQ-31, E03-REQ-33
- [x] `app/lib/ble/table_finder.dart` -- the list of tables nearby from the scan -- E03-REQ-32
- [x] `app/lib/ble/universal_ble_ports.dart` -- the 2 ports on `universal_ble`: calls and stream mapping only, no logic of its own
- [x] `app/lib/link_test/measuring_link.dart` -- a `Link` around a `Link` that logs each table snapshot with its size and sends or takes the receipts for the delay -- E03-REQ-36
- [x] `app/lib/link_test/link_test_controller.dart` -- the roles host and joiner, the bot of the own seat, start, leave, "Reconnect 20 times", the log, the wake lock through an injected switch -- E03-REQ-34, E03-REQ-35, E03-REQ-36, E03-REQ-38
- [x] `app/lib/link_test/link_test_screen.dart` -- the plain screen: role buttons, table list, status, length of the match, start, reconnect, leave, the log and "Copy log"
- [x] `app/lib/home_screen.dart`, `app/lib/app.dart`, `app/lib/main.dart` -- one entry "Link test" that opens the screen; the real ports and the wake lock are made in `main.dart` and passed in
- [x] `app/lib/l10n/app_en.arb`, `app_de.arb` and the generated files -- the texts of the link test
- [x] `app/pubspec.yaml`, `AndroidManifest.xml`, `Info.plist` -- `universal_ble`, `wakelock_plus`, the Bluetooth permissions and the usage text
- [x] `app/test/ble/` and `app/test/link_test/` -- a fake radio (`fake_ble.dart`) that joins fake peripheral and central ports with a frame limit per connection and a way to break a connection; every row of the matrix
- [x] `prototypes/ble_link/` and `.github/workflows/ble-link-prototype.yml` -- removed; `.github/workflows/ci.yml` -- the permission step also demands `BLUETOOTH_CONNECT`, `BLUETOOTH_SCAN` and `BLUETOOTH_ADVERTISE`
- [x] `_bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md`, `tech-evaluation-stack-and-link.md`, `README.md` at the root if it names the prototype -- the link test of the app is the place of the device tests; the Bluetooth link stays "not run on a device"
- [x] `docs/link-test.md` -- how Q runs H1 to H4 and H6 with the link test: install, steps per test, pass marks, what to paste into the thread (from the prototype README, for the new screen)

**Acceptance Criteria:**
- E03-REQ-37: WHEN the Bluetooth link delivers a message, the message shall have the same bytes that the sender gave.
- E03-REQ-33: WHEN the Bluetooth link to the host breaks, the app shall try to connect to the same table again until the player leaves.
- E03-REQ-35: WHEN a host and 2 joiners run the link test on the fake radio, every phone shall reach the end of the match with the score of the host.
- WHEN `flutter test` runs in `app`, every test of the baseline revision shall pass unchanged.
- WHEN `dart test` runs in `packages/tichu_table`, every test of the baseline revision shall pass unchanged.

## Implementation Notes

Written by the implementer on 2026-12-23. Nothing here ran on a phone.

**What ran on this machine (Flutter 3.50.3, no Android SDK, no Xcode).**
- `flutter pub get`: exit 0. Resolved `universal_ble` 3.5.1 and `wakelock_plus` 1.8.2.
- `(cd app && flutter analyze)`: "No issues found!".
- `(cd app && flutter test)`: 469 tests pass. The baseline had 270; no test file of the baseline is changed.
- `(cd packages/tichu_table && dart analyze --fatal-infos && dart test)`: no issues, 376 tests pass. The package is not changed.
- `git status --short prototypes .github`: 103 deleted files (102 of the prototype and its workflow), `ci.yml` modified.
- `grep -rn "INTERNET" app/android/app/src/main/AndroidManifest.xml`: no line (exit 1).
- Not run: the Android build, the iOS compile, the new permission step of `ci.yml` (it needs `aapt2`), and every line of `universal_ble_ports.dart`.

**Tests.** New: `app/test/ble/` (framing 46, host link 29, joiner link 31, table finder 6, table over the fake radio 2, permissions 3) and `app/test/link_test/` (measuring link 19, controller 44, screen and home entry 19). Each matrix row has a test, except the real plugin ports and the device rows. The row "Permissions" has a test of the source manifest and of `Info.plist` only; the merged manifest of the APK is the step of CI. The row "Clean-up" has no test: `git status` shows it. The 2 integration tests of the table over the fake radio and most tests of the controller passed at their first run, because the units under them existed. Their bite was checked with mutations of the code, not by a red run: about 40 single-line changes, and each made a test fail except one that removed a `return` with no effect that a caller can see.

**Decisions beyond the Design Notes.**
- Ports. `BleCentralPort` has the steps `connect`, `discoverServices`, `requestMtu`, `subscribe` as 4 calls, and `startScan`, `scanResults`, `stopScan` in place of one `scan()`. So the order of the steps is logic of the transport and runs in tests. `BlePeripheralPort` has 3 streams (`subscriptions`, `disconnects`, `advertisingFailures`) in place of one event stream, and `hostingState()` with 5 values in place of "why hosting is not possible": `ready`, `unknown`, `bluetoothOff`, `noPermission`, `noPeripheralMode`. The values mirror `PeripheralReadinessState` of the plugin, so the real port maps and decides nothing.
- Framing. Message ids start at 0 for each connection and go up by 1. This finds a missing and a doubled message of one frame, which the frame index cannot. The frame length is held between 20 and 512 bytes: Android 15 rejects a value above 512 bytes, and an MTU of 517 would give 514.
- Host end. A broken frame stream and a failed notification forget the peer, report `PeerDisconnected` and send a close frame if they can. `disconnect` and `close` report nothing, as `MemoryLink` does.
- Joiner end. One scan always lasts the full 7 s. A table with an empty name is matched by device id only. The prototype's fallback "the only host in range" is not there. No `disconnect` call after a loss that the radio reported.
- `advertisedName` cuts by Unicode code points, not by grapheme clusters (no new dependency).
- Measuring link. One log line for each snapshot with all joiners in it (`snapshot 12: 947 B, a after 80 ms, b after 95 ms`), `gone` for a joiner that left before its receipt, and `snapshot 12 received: 947 B` at a joiner. The receipt has 5 bytes: 0 and the state version in 4 bytes. One summary line when the role ends: `snapshots sent: n, largest x B, longest delay y ms`, or `snapshots received: n, largest x B`. The delay holds the way of the snapshot and the way back of the receipt.
- Hosting. The controller first asks for the permissions of the central port, then reads the hosting state. An iPhone answers `unknown` for a moment after the first call and `addService` of the plugin throws until the state is known; the plugin has no event for it. So the controller asks again every 100 ms for at most 2 s. `noPermission` before the start does not stop the host: on Android it is the answer until `startAdvertising` has asked for the advertise permission. A start that fails after `noPermission` shows the permission text.
- "Reconnect 20 times". A round is done when a table snapshot arrives on the new link, which is the snapshot of the rejoin. It works after the end of the match too, where the snapshot has the same state version. A round that fails ends the run: the table joiner gives up after the same 60 s, so there is no link for a next round.
- A refusal and a closed or lost table end the role by themselves, with the reason on the screen. A refused joiner keeps its link, and the joiner end would connect and ask again every second (see `deferred-work.md`).
- The log of the link test is a list of its own with no limit; `AppLog` keeps 500 lines. Each line starts with the time of day of the phone (`HH:mm:ss.mmm`). The log lines are English in both languages and are not in the ARB files: they go into the project thread. Every other text of the screen is in both ARB files.
- The screen has 2 start buttons ("Start: 250 points", "Start: 5000 points") in place of a length choice and one start button.
- `TichuApp` has the optional parameter `linkTest` (`LinkTestParts`: the 2 ports and the wake lock). `main.dart` passes it. Without it the home screen has no entry, so every test of the baseline runs unchanged. `home_screen.dart` got one optional field and one `TextButton`.
- The key of the player id (`playerIdKey`) is in `storage.dart`. The id is 16 hex characters from `Random.secure()`.
- `SeatBot` (the bot of the own seat) is a public class in `link_test_controller.dart`, so that its tests can use a fake session.
- Clean-up. `git rm` removed the 102 tracked files of the prototype and its workflow. The directory then still held 49 MB of files that git ignored (`.dart_tool`, `build`, `.idea`, the Gradle wrapper); they are deleted from the disk too. `analysis_options.yaml` lost the comment line that named the prototype. In `ci.yml` the `paths-ignore` line of the deleted workflow is gone; `prototypes/**` stays.
- The comment in `AndroidManifest.xml` no longer holds the word INTERNET. The baseline comment had it, so the grep of the Verification section printed a line before this story.
- `app/README.md` got 2 lines. The spine and the tech evaluation got `updated: "2026-12-23"`.

**API of `universal_ble`: 3.4.2 (prototype) to 3.5.1.** No signature of a call that the prototype made changed. A failed `connect` now throws a `ConnectionException`. Read from the source of 3.5.1 and used here: `getAvailabilityState()` and its 5 states, the advertise permission that `startAdvertising` asks for on Android, the Android adapter name that `startAdvertising` sets to `localName` and restores at the stop, `getMaximumNotifyLength()` that is null on Android until an MTU change was seen.

**Surprises.**
- The generated files `app/lib/l10n/app_localizations*.dart` are not checked in: `app/.gitignore` ignores them. `flutter gen-l10n` built them here; `l10n_untranslated.json` is still `{}`.
- In a widget test a future of a controller never completes when the test awaits it, and the end of a stream subscription completes only in real async. The screen tests drive the phones with `settle` (a turn of the real event loop and a pump, 4 times). The clock of the screen is the real one there.
- A long match (5,000 points) on the fake radio took 57 minutes of test time with one seed: 51 rounds, 3,876 state versions. On phones it takes longer, but another deal can end before the 60 minutes of H3. `docs/link-test.md` says what to do then.
- The log of the host of that match has 3,886 lines and 290 kB. "Copy log" puts all of it on the clipboard. Whether an Android clipboard and the project thread take that much is not known.
- H3 names the Mac as third node. The app has no macOS build, so H3 needs 3 phones.

**What only a phone can confirm.**
1. iOS: the hosting state is `unknown` only for a moment, and 2 s are enough.
2. Android: `UniversalBle.requestPermissions()` grants scan and connect, and `startAdvertising` asks for advertise. A host with no advertise permission gets the prompt and not the text "no permission".
3. Android: a failure of the advertising comes after the start, as an event. The host then only has the log line `advertising failed`; the screen still shows the table as open.
4. Flags, the 128-bit service id and 8 bytes of name fit into one advertisement on both systems.
5. Android sets the Bluetooth name of the phone to the advertised name and restores it at the stop.
6. The subscription to the notify characteristic is the signal for a new peer on both systems, and its end or the end of the connection for a peer that is gone. A second subscription event of a connected peer is ignored.
7. The device id of a write and of a subscription event have the same form.
8. Android knows the notify length of a joiner at its subscription, because the joiner asks for the MTU before. Without it the host sends frames of 20 bytes, and a snapshot of 4 kB needs about 300 notifications.
9. iOS answers `requestMtu(517)` with its own number; the frame length follows it.
10. Writes with response keep their order, and a notification future completes when the radio took the frame.
11. `disconnect` ends a connect that is still on its way.
12. The connect timeout of 15 s and the pass mark of 15 s of H4 fit together.
13. Android allows 5 scan starts in 30 s. A scan lasts 7 s and a pause 1 s. With Bluetooth off the scan start fails and the joiner tries again each second; whether failed starts count is not known.
14. An iPhone shows the advertised name of an Android host and the other way round. A joiner knows its table again by the name or the device id.
15. A host and a joiner agree where a connection ends. If the host misses the end and the same device subscribes again, the first message breaks the frame stream and costs one more reconnect.
16. What a locked screen and the background do (H5). The app declares no background mode.
17. The wake lock of `wakelock_plus` works with no permission.
18. `aapt2 dump permissions` prints `name='android.permission.X'`; the new CI step reads that form.

**Left open.**
- The usage texts in `Info.plist` are English only.
- A joiner that waits for a seat of a running match has no control in the link test: the host cannot seat it there.
- A bug that stops the match of the host has a log line of the table and no text of its own on the screen.
- The location permissions of the prototype for Android 11 and older are in the manifest (`ACCESS_COARSE_LOCATION` to API 28, `ACCESS_FINE_LOCATION` to API 30): the plugin demands one for a scan there. Such a phone shows a location prompt.

**After the move onto the master with E05 and after the review** (2026-12-23, by the main session; the Review Triage Log has the findings):

- The story was built on the master before E05. It now sits on the master with the new look. The entry "Link test" is a text button below the buttons of the home menu; `main.dart` keeps `registerFontLicences()`. The link-test screen takes the colours of the new theme and is otherwise as plain as before.
- Note 3 above changed: `BlePeripheralPort.start` completes when the phone advertises, and with an exception when the radio refuses. The real port waits for the first state of the plugin (10 s at most).
- New in the ports: `BleCentralPort.radioOn`. The joiner end ends its connection when Bluetooth of the phone goes off.
- New in the controller: the role `leaving` between a role and the start, `shortLog`, `logError`, `note`. New on the screen: "Copy short log", a line that says what a copy did, no way back while a role runs, uncaught errors in the log.
- `maxMessageLength` (64 kB) in `framing.dart`: `splitIntoFrames` refuses a longer message, and the reassembler breaks the stream of one.
- The test "leaving the screen ends the role" (written in this story) is replaced by 2 tests: no way back while a role runs, and a screen that goes away with a role ends it.
- Checks after the patches are in the hand-over of the main session.

## Plan Change Log

- 2026-12-23, review, no loopback. Design Notes, "Ports": the central port has a stream of the Bluetooth state of the phone, and the start of the peripheral port waits for the advertising. KEEP: the real ports hold as little as they can; every decision that a test can reach is in the link ends.
- 2026-12-23, review, no loopback. Design Notes, "Framing": a message has at most 64 kB. KEEP: a frame that does not fit breaks the stream, and no message is dropped silently.
- 2026-12-23, review, no loopback. Design Notes, "Link test": a role that ends is `leaving` until its radio and its wake lock are done, and the screen has a short log. KEEP: one table plays one match; the log keeps its lines when a role ends.
- 2026-12-23, review. The plan pins one quick review. The diff has 7,000 lines and an adapter that no test runs, so 2 reviewers of the same lens ran with split scopes: transport, plugin adapter and platform files; link test, wiring, instructions and the verification table.

## Review Triage Log

Pass 1, 2026-12-23, lens `quick`, 2 reviewers (A: transport, plugin adapter, platform files; B: link test, wiring, instructions): 17 findings. high 3, medium 6, low 8, false 0. Patches by the main session. A test was written first and seen to fail where the row says "red first".

| # | Finding | Verdict | Route | Evidence |
|---|---------|---------|-------|----------|
| A1 | A joiner whose Bluetooth goes off may never notice the break: the plugin reports no end of the connection then (read in the plugin source), and the fake radio always did | high | patch | Red first: a fake phone that switches Bluetooth off with no connection event kept its peer. `BleCentralPort.radioOn` is new, and the joiner end ends the connection on "off". The second half (a connect by a stale address after Bluetooth is back may take 15 s) is inferred and stays for H4; entry in `deferred-work.md`. |
| A2 | An Android phone with a long Bluetooth name may fail to advertise at the first try, and the failure came on a stream only, so the host showed an open table | high if true | patch + deferred | The cause is inferred from the Android source, not seen. Patched what is certain: the start of the real port waits for "advertising" or "error" and fails loudly (no test: the adapter has none). `docs/link-test.md` tells Q to tap again and report. The scan-response layout is in `deferred-work.md` until a phone shows the fault. |
| B1 | "Leave" and a new role at once: the old role's wake lock "off" and radio stop landed after the new role's start | high | patch | Red first (role was `none` at once). The role is `leaving` until the close is done, and no role starts or leaves in that time. |
| A3 | Bluetooth off and on at an Android host closes the service for good, with no log line | medium | patch + deferred | The real port reports an advertising that ends without `stop()` as a failure, so the log has `advertising failed: the advertising ended by itself` (no test). A host that starts again is story 5: the host drop ends the table in v1. Entry in `deferred-work.md`. |
| A4 | The list of tables used the plugin's `name`, which drops every character that is not ASCII | medium | patch | Read in the plugin source. The real port reads `rawName` (no test). The names of the link test are ASCII; story 4 brings real names. |
| B2 | The log only grows, "Copy log" says nothing, and a clipboard that refuses a long text loses the hour | medium | patch | "Copy short log" leaves out the lines of single snapshots and ends with the line about all of them (controller test red first). The screen says how many lines went out, and a refusal of the clipboard is a text and a log line (screen tests written with the code, not seen red). The clipboard limit of Android is inferred. |
| B3 | A link that breaks again before the rejoin restarts the clock of `rejoined after` | medium | patch | Red first (1000 ms instead of 2000 ms). The clock starts at the first break since the last rejoin. |
| B4 | An uncaught error on a phone reaches no log | medium | patch | `logError` (controller test red first), and the screen routes `PlatformDispatcher.onError` to it while it is open and puts the old handler back (screen test written with the code). Errors of the widget tree (`FlutterError.onError`) are not routed: the test binding owns that handler. |
| B5 | `docs/link-test.md` against the code: English labels only, the summary line came after the copy step, the pass mark of H2 on the wrong number, nothing on the 60 s limit and on how to switch Bluetooth off, the back gesture drops the log, expectations written as facts | medium | patch | The file is rewritten on these points. The back arrow and the back gesture do nothing while a role runs (`PopScope`; screen test written with the code). |
| A5 | A send that fails after `disconnect` dropped the peer a second time: a wrong log line and 2 close frames | low | patch | Red first (2 lines `no close frame`). `_sendFailed` leaves a central alone that the caller has ended. |
| A6 | The reassembler had no size limit: any device in range could make the host hold 33 MB per peer | low | patch | Red first, 2 tests. `maxMessageLength` is 64 kB on both sides. |
| A7 | Frames that arrive before `subscribe()` completes are dropped silently | low | rejected | Not reachable: the host speaks only after the hello of the joiner, which comes after the subscription. No change. |
| A8 | The message id is used up before `splitIntoFrames` can throw | low | rejected | Only for a message that the split refuses, which is a bug of the caller and ends the program path anyway. No change. |
| A9 | A scan that Android refuses is logged natively only | low | patch | A line in `docs/link-test.md`. The adapter cannot see it. |
| B6 | Verification rows weaker than they read: the finder test advertises names that are cut already; the delay lines of the full match are all 0 ms | low | rejected | The cut is proven by the tests of `advertisedName` and by the host test of the controller. Delays above 0 are proven in `measuring_link_test.dart` with scripted receipts. No change. |
| B7 | A first "Host a table" on an iPhone can fail while the permission prompt is open | low | patch | A line in `docs/link-test.md`. Inferred, for the first device run. |
| B8 | A device transfer could copy the player id to a second phone | low | deferred | Not with sideloaded test builds. `android:allowBackup` belongs to the app shell (E04); entry in `deferred-work.md`. |

## Design Notes

**Ports.** `universal_ble` offers static calls. The transport must run in tests with no radio, so it talks to 2 interfaces that hold exactly what it needs:
- `BlePeripheralPort`: `start(serviceId, the 2 characteristic ids, localName)`, `stop()`, a stream of events (subscribed, unsubscribed, disconnected, each with a device id), a stream of writes (device id, bytes), `notify(deviceId, bytes)`, `maxNotifyLength(deviceId)`, and what the screen needs to say why hosting is not possible (Bluetooth off, no peripheral mode).
- `BleCentralPort`: `scan(serviceId)` as a stream of (device id, name), `stopScan()`, `connect(deviceId)` that ends with the usable write length, a stream of frames of the notify characteristic, a stream of the connection state, `write(deviceId, bytes)`, `disconnect(deviceId)`, `requestPermissions()`.
Keep the real ports (`universal_ble_ports.dart`) free of decisions: a wrong line there shows only on a phone. Read the changelog of `universal_ble` between 3.4.2 (prototype) and the version that `flutter pub get` resolves, and name API changes in Implementation Notes.

**Framing.** The prototype's frame is message id (2 bytes), frame index (2), frame count (2), payload. Keep it. Add one kind of frame that says "the sender closes this connection" (a frame count of 0 is free for it). The reassembler returns a result with 3 cases: nothing yet, a whole message, broken. On "broken" the transport ends the connection of that peer; the reconnect and the rejoin of story 2 repair the table. A silent drop of one message would leave a joiner with a hole in its snapshots that nothing repairs.

**Host end.** A central is a peer from its subscription to the notify characteristic, as in the prototype: it is the one signal that iOS and Android both give. A peripheral cannot end the connection of a central on every platform, so `disconnect(peerId)` sends the close frame, forgets the peer and ignores what it writes later. Sends to one peer run one after the other; a send that fails ends that peer.

**Joiner end.** The peer id of the host is the constant `'host'`: the device id of a phone can change between 2 connections. `connect(table)` is called once; from then on the end keeps the connection alive until `close()`: after a break it waits a short pause, tries the known device id, and after a failed try scans for a table with the same name or device id (an Android phone can change its address). The pause and the scan time come from a timer factory (`TimerFactory` of `tichu_table`) so that tests need no clock. Android allows 5 scan starts in 30 s: one scan lasts at least 7 s. A close frame from the host ends the connection like a break; whether the end comes back is the decision of the caller (`TableJoiner` closes its link when the table has ended or is lost).

**Measuring link.** A wrapper used at both ends of the link test. It decodes each message with `TableMessage.fromBytes` only to see whether it is a `SnapshotMessage`. Joiner side: for each snapshot it sends a receipt, a message that is no table message (first byte 0, then the state version), and does not show it to the table joiner. Host side: it takes the receipts out of the event stream, so the table host never sees them, and logs `snapshot <version>: <bytes> B, <peer> after <ms> ms`. The clock is injected.

**Link test.** One table plays one match. Lengths: 250 points and 5,000 points. Each phone plays its own seat with the heuristic bot through its game session, as `_SeatPlayer` of the simulation runner does, with a pause of 1 s before each move; empty seats get the heuristic bot of the host (bot pace 1 s). The host starts the match with the button, with 1 to 3 joiners seated. The player id is a random text that the app makes one time and stores with `shared_preferences`; the player name of the link test is `Phone ` plus the first 4 characters of the id. The controller is a `ChangeNotifier` with no Flutter widget in it; the wake lock is a function that the app passes in.

**"Reconnect 20 times".** Uses `dropNow()` and waits until the table joiner is connected again and the session has a newer snapshot. It measures the whole rejoin, which is what OKR-6 and H2 care about.

**Tests.** `fake_ble.dart` is the radio of the tests: fake peripheral ports and fake central ports that find each other by service id, carry frames with a per-connection length limit, deliver in a later microtask, and can break a connection or make connects fail. With it the tests run the real `BleHostLink`, `BleJoinerLink`, `TableHost` and `TableJoiner`. The widget test of the screen uses the same fake. No test touches `universal_ble`.

**What cannot be checked here.** This machine has no Android SDK and no Xcode: `flutter analyze` and `flutter test` run, a device build does not. The APK and the iOS compile are checked by CI after the push. Say plainly in Implementation Notes what ran and what did not.

- Working rules of this repository: write the test of a matrix row first and see it fail, then the code; one test at a time. Format only the files you touch (`dart format <file>`); never run `dart format .` at the repository root. Resolve packages with `flutter pub get` at the repository root. In Flutter 3.50 import `package:material_ui/material_ui.dart`, not `package:flutter/material.dart`. Layout tests load the Roboto font with `loadPhoneFont` (see `app/test/support.dart`). An exception means a bug: no code catches an exception to go on silently; a failure of the radio is expected input of the transport and is handled and logged. Do not commit, do not push, do not change a ticket file or the frozen block of this plan; if the frozen block is wrong, stop and say so in Implementation Notes. Tick each task in this plan when it is done and write decisions and surprises into Implementation Notes.

## Verification

**Commands** (each with `export PATH=/opt/flutter-sdk/flutter/bin:$PATH`, from the repository root unless a directory is named):
- `flutter pub get` -- expected: resolves; note the versions of `universal_ble` and `wakelock_plus`
- `(cd app && flutter analyze)` -- expected: no issues
- `(cd app && flutter test)` -- expected: all tests pass, the 270 of the baseline unchanged
- `(cd packages/tichu_table && dart analyze --fatal-infos && dart test)` -- expected: no issues, 376 tests pass (the package is not changed)
- `git status --short prototypes .github` -- expected: the prototype and its workflow are deleted, `ci.yml` is changed
- `grep -rn "INTERNET" app/android/app/src/main/AndroidManifest.xml` -- expected: no line

**Manual checks:**
- Not possible on this machine: the Android build, the iOS compile and every run on a phone. CI builds after the push; Q runs `docs/link-test.md`.

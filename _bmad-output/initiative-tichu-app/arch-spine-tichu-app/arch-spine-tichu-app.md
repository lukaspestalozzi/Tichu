---
title: "Tichu mobile app: architecture spine"
template: arch-spine
label: "Architecture Spine"
version: 1.0.0
status: final
created: "2026-12-22"
updated: "2026-12-23"
sources:
  - "../prd-tichu-app/prd-tichu-app.md"
  - "../tech-evaluation-stack-and-link/tech-evaluation-stack-and-link.md"
  - "../../../docs/link-test.md"
  - "Q, project thread, 2026-12-12 and 2026-12-22"
  - "https://storage.googleapis.com/flutter_infra_release/releases/releases_linux.json"
  - "https://pub.dev/packages/universal_ble"
  - "https://pub.dev/packages/material_ui"
  - "https://pub.dev/packages/shared_preferences"
---

# Tichu mobile app: architecture spine

## Table of Contents

- [Context and inherited invariants](#context-and-inherited-invariants)
- [Coupling radar](#coupling-radar)
- [Design paradigm and boundaries](#design-paradigm-and-boundaries)
- [AI and probabilistic boundaries](#ai-and-probabilistic-boundaries)
- [Invariants and decisions](#invariants-and-decisions)
- [Consistency conventions](#consistency-conventions)
- [Stack](#stack)
- [Structural seed and operations](#structural-seed-and-operations)
- [Contract index](#contract-index)
- [Capability map](#capability-map)
- [Explicitly deferred decisions](#explicitly-deferred-decisions)
- [Open questions](#open-questions)
- [Assumptions](#assumptions)

## Context and inherited invariants

Readers: Q and the coding agents that build the epics. This document fixes the points where two epics could build parts that do not fit together. Each epic decides everything else.

Inputs: the [initiative ticket](../initiative-tichu-app.md), the [PRD](../prd-tichu-app/prd-tichu-app.md) and the [tech evaluation](../tech-evaluation-stack-and-link/tech-evaluation-stack-and-link.md). No parent architecture exists. The repository held no app code then except the throwaway prototype in `prototypes/ble_link/`, which story 3 of E03 removed.

What the PRD fixes for this document:

| ID | Short handle | Bound that the architecture must meet |
|----|--------------|----------------------------------------|
| OKR-1 | Crash-free matches | Passable 1,000 and Good 10,000 simulated matches in a row with no crash |
| OKR-2 | Bot ladder | Passable 55 % and Good 65 % win rate against the level below, over 1,000 simulated matches |
| OKR-3 | Bot against humans | Passable 4 of 10 and Good 6 of 10; the bots see only what a human in the same seat sees |
| OKR-4 | Bot move time | Passable 10 s and Good 5 s for the longest bot move on a phone |
| OKR-5 | Bluetooth match completion | Passable 3 of 5 and Good 5 of 5 matches with no unrecovered drop |
| OKR-6 | Time to table | Passable 60 s and Good 30 s from "create game" until 4 players are seated |
| INV-1 | Legal moves only | The rules engine rejects every illegal move |
| INV-2 | Declared bot information | The app shows which information each bot can access |
| INV-3 | No server | A complete match runs with no internet connection |
| INV-4 | One game state | All phones show the same game state after each move |
| INV-5 | Headless engine | The rules engine and the bots run with no user interface |
| INV-6 | Bot time limit | The app plays a legal fallback move when a bot exceeds 10 s |
| INV-7 | Two languages | Every user-visible text exists in English and in German |

The type names in the code are the shared nouns of the PRD: Match, Round, Seat, Team, Bot, Game state, Table, Host, Move.

Q's decisions that this document builds on:

- 2026-12-12: a table must work without Wi-Fi, so the link is Bluetooth Low Energy (BLE). Q has no language preference. The prototype is written in Flutter.
- 2026-12-22: Q had no time for the device tests and said to assume that the prototype works. Flutter and the BLE star are the working choice. See the Assumptions section.
- 2026-12-22: Q accepted this spine as written. A decision changes when it causes a problem.

This document settles OQ-1 (app stack) and OQ-2 (Bluetooth approach) of the PRD as working choices.

## Coupling radar

The sweep covers every "Saved for this epic" note in the PRD. Each row is a pattern that more than one epic touches.

| Signal | Source note | Epics that touch it | Settled by |
|--------|-------------|---------------------|------------|
| A saved solo match and the data on the Bluetooth link hold the same game data | E01 "the game is saved and resumes" | E01, E03 | AD-8 |
| A match runs in 3 places: on one phone, on the host's phone and in the simulation | E01 check, E02 check, E03 check | E01, E02, E03 | AD-4 |
| Bots of several levels, and later bots that see more than a human | E02 "multiple difficulty levels", "explicit unfair bots" | E01, E02, E03, E04 | AD-7 |
| The game ends when the host drops in v1; a later version survives the drop | E03 "4a with later expansion to b" | E01, E03 | AD-5 |
| A bot takes the seat of a dropped player and gives it back | E03, UJ-3 | E01, E03 | AD-4, AD-5 |
| The host assigns seats and teams | E03 | E03, E04 | AD-5 (seat holders travel in the snapshot) |
| The same game screen serves solo play and Bluetooth play | E01, E03, E04 "Needs the screens from E01 and E03" | E01, E03, E04 | AD-6 |
| Target points and bot choice are set in one place and used by every match | E04 check | E01, E04 | Conventions: match setup |

## Design paradigm and boundaries

The paradigm is a functional core with a thin shell. The rules engine is a set of pure functions over an immutable game state. One table loop drives every match. The Flutter app shows the state and passes the player's moves on.

A solo match is a table with no joiners. A simulated match is a table with 4 bots and no screen.

```mermaid
flowchart TD
  app["app (Flutter): screens, EN and DE texts, storage, BLE transport"]
  table["tichu_table (pure Dart): table loop, seat drivers, game session, link interface, simulation runner"]
  bots["tichu_bots (pure Dart): bot interface, bots"]
  engine["tichu_engine (pure Dart): cards, moves, game state, seat view, scoring, JSON"]
  app --> table
  app --> bots
  app --> engine
  table --> bots
  table --> engine
  bots --> engine
```

An arrow means "depends on". No package depends on the app. The three packages do not import Flutter or a plugin.

| Module | Owns | Does not do |
|--------|------|-------------|
| `tichu_engine` | Match, Round, Seat, Team, Move, game state, the legal moves, the seat view, scoring, the JSON form | Input and output, time, randomness without a seed, text for users |
| `tichu_bots` | The bot interface, the bot specification, every bot | Changes to the game state, calls to Flutter |
| `tichu_table` | The table loop, the seat drivers, the bot time limit, the game session, the link interface, the table protocol, the simulation runner | Rules of the game, Bluetooth calls |
| `app` | Screens, texts, settings, the saved match, the BLE transport, the place where bots run | Rule checks, changes to the game state |

The app has no accounts and no roles. The only authority is the host's table (AD-5).

Hooks that prove the OKR measures:

| Measure | Hook |
|---------|------|
| OKR-1 | The simulation runner counts finished matches. On a crash the runner prints the seed and exits with an error code. |
| OKR-2 | The simulation runner prints the match win rate for each pair of bot levels. |
| OKR-3 | Q counts by hand. The result screen shows the winner of each match. |
| OKR-4 | The table records the thinking time of each bot move, with no bot pace in it. The app shows the longest time of each bot seat in the bot report of a match, in the release build. |
| OKR-5, OKR-6 | Q counts by hand. The app log records the times "table opened" and "4 seats held". |

## AI and probabilistic boundaries

The bots are the only part with uncertain output. A stronger bot can use search or a trained model.

- The rules engine stays in charge. A bot proposes a move, and the engine checks the move like a move from a human (INV-1).
- IF a bot gives no move within 10 s or gives an illegal move, THEN the table plays the fallback move of the engine (INV-6, AD-7).
- The gate for a new bot is the simulation of OKR-2. The gate for the strongest bot is Q's count for OKR-3.
- Every bot runs on the phone. A bot does not call a network service (INV-3). The app has no metered service and no spend cap to set.
- A trained model, if E02 uses one, is a data file that Dart code loads. Training tools stay outside the app.

## Invariants and decisions

Each decision was checked against the Passable and Good bounds of OKR-1 to OKR-6 and against INV-1 to INV-7. The last line of each block names the check.

### AD-1 — Flutter and Dart, one codebase [ADOPTED]

- **Binds:** all
- **Prevents:** Rules or bots that exist twice, once for each platform.
- **Rule:** All code of the app, the engine, the bots and the table is Dart. Platform code exists only inside plugins.
- **Why:** The tech evaluation scores Flutter 4.15 against 3.70 for Kotlin Multiplatform. Q chose Flutter for the prototype on 2026-12-12.
- **Check:** INV-5 holds because Dart runs on Linux with no phone. No OKR bound depends on this choice.

### AD-2 — The engine is pure Dart and the only writer of game state

- **Binds:** all
- **Prevents:** A screen, a bot or the link code that changes the game state on a path of its own. An engine that needs a phone for a test.
- **Rule:** `tichu_engine` imports no Flutter package and no plugin. The engine never changes a game state object; it returns a new one. The function `apply(state, seat, move)` is the only way to get a next game state. `apply` returns the next state or a rejection with a reason code.
- **Rule:** The engine also gives the legal moves of a seat and one fallback move for a seat that must act.
- **Check:** INV-1 and INV-5 hold by structure. The simulation of OKR-1 calls the same `apply` as the app.

### AD-3 — A match repeats from its seed

- **Binds:** E01, E02
- **Prevents:** A simulation crash that nobody can reproduce. Win rates that change between two runs of the same bots.
- **Rule:** The engine takes all randomness from the seed in the match setup. The engine reads no clock and keeps no global state. A bot takes all randomness from the seed in its bot specification.
- **Rule:** The simulation runner prints the seed and the bot specifications of every failed match.
- **Check:** OKR-1 and OKR-2 are measured in simulation, and both need repeatable runs. E02 decides how a bot with a time budget stays repeatable in simulation.

### AD-4 — One table loop for solo, Bluetooth and simulation

- **Binds:** E01, E02, E03
- **Prevents:** Three match loops (solo, host, simulation) that handle turns, time limits or errors in different ways.
- **Rule:** `tichu_table` owns the only loop that runs a match. The loop asks the driver of a seat for a move, passes the move to `apply`, and publishes a new table snapshot (AD-5).
- **Rule:** A seat driver is one of three kinds: local human, remote human, bot. The table can replace the driver of a seat at any time. The table then cancels the open request and asks the new driver.
- **Rule:** A solo match has 1 local human and 3 bots. A simulated match has 4 bots. A Bluetooth match adds remote humans.
- **Check:** The crash count of OKR-1 covers the loop that the phones use. The driver change gives the bot take-over and the rejoin of UJ-3 (OKR-5).

### AD-5 — The host writes; joiners receive full snapshots

- **Binds:** E01, E03
- **Prevents:** Phones that each compute the game state and drift apart. A second mechanism for the rejoin.
- **Rule:** Only the table on the host's phone calls `apply`. After each accepted move and each change of a seat holder, the host raises the state version by 1. The host then sends a full table snapshot to every joiner.
- **Rule:** A table snapshot holds the state version, the game state and the holder of each seat. The game state keeps the finished tricks of the current round, each with its plays and the seat that took it. A screen reads from them what the open trick no longer shows: a led Dog, the seat that took a trick, a Dragon trick that was given away, the play that ends a round. A joiner replaces its snapshot when a snapshot with a higher state version arrives. A joiner never changes its snapshot itself.
- **Rule:** A joiner sends a move as a proposal. The host answers with a new snapshot or with a rejection.
- **Why:** One mechanism serves normal play, the rejoin and a later host hand-over, because each phone holds the full state. The other option sends only moves and replays them on each phone. That option uses fewer bytes and breaks without notice when two phones run different engine versions.
- **Check:** INV-4 holds because every phone shows the host's snapshot. The PRD allows the full state on each phone ("Never: protection against a tampered app"). The size and the delay of a snapshot over BLE are not measured (see Assumptions).

### AD-6 — Screens talk to a game session

- **Binds:** E01, E03, E04
- **Prevents:** A game screen that is built on the local engine and must be written again for Bluetooth.
- **Rule:** A screen reads the seat view from a game session and sends moves to the game session. A screen never calls `apply`.
- **Rule:** The game session has two implementations: local (solo and host) and remote (joiner). Sending a move is asynchronous. A screen shows a move as done only when the game session publishes a new snapshot.
- **Rule:** The seat view is an engine function of the game state and a seat. The seat view holds what a human in that seat may see.
- **Check:** INV-4 on the joiner's phone depends on this rule. E01 builds the screen once, and E03 adds the remote session.

### AD-7 — A bot gets a declared view and a time limit

- **Binds:** E01, E02, E03
- **Prevents:** A bot that reads hidden cards without a declaration. A bot that blocks the screen or stops the match.
- **Rule:** Every bot specification declares one information access value. The first value is "seat view". The table builds the bot's input from that value. A bot with "seat view" receives the same seat view as a human in that seat.
- **Rule:** A bot specification is plain data: bot id, level, seed, information access. The table snapshot carries the bot specification, so every phone can show the declaration.
- **Rule:** The bot interface is asynchronous, and a bot is built from its bot specification alone. The app can then run a bot outside the user-interface thread with no change to the bot.
- **Rule:** The table gives a bot a time budget with each request. The table stops waiting after 10 s and plays the fallback move of the engine. The table treats an illegal bot move the same way and logs a bot fault. In simulation a bot fault counts as a failed match.
- **Check:** INV-2 and the seat rule of OKR-3 hold by structure. The 10 s limit is the Passable bound of OKR-4 (INV-6). E02 sets the time budget inside the Good bound of 5 s.

### AD-8 — One serialised form of game data

- **Binds:** E01, E03
- **Prevents:** A save format and a link format that encode the same data in two ways.
- **Rule:** `tichu_engine` owns the JSON form of the game state, the move and the match setup. `tichu_table` owns the JSON form of the table snapshot. Each form carries a schema version.
- **Rule:** The saved match is a table snapshot. The link sends table snapshots. No other code encodes game data. The link may pack the JSON bytes (for example with compression) and must not change the content.
- **Check:** The save and resume of CAP-2 and the snapshot of AD-5 use the same tested code.

### AD-9 — A link interface, with a BLE star as the first transport [ADOPTED]

- **Binds:** E03
- **Prevents:** Table code that depends on a Bluetooth library. Multi-phone logic that only 4 real phones can test.
- **Rule:** `tichu_table` defines the link interface: send bytes to a peer, and receive the events "peer connected", "peer disconnected" and "message". The table protocol uses only the link interface.
- **Rule:** The BLE transport lives in the app. The host's phone is the GATT peripheral, and each joiner is a central. An in-memory link exists for tests. All E03 logic except the BLE transport passes in CI with the in-memory link.
- **Why:** The tech evaluation scores the BLE star 3.80 against 3.70 for local Wi-Fi. Q requires a table without Wi-Fi.
- **Check:** INV-3 holds because BLE needs no network. OKR-5 and OKR-6 depend on the device tests H1 to H6, which have not run (see Assumptions). If the tests fail, only the transport changes.

## Consistency conventions

| Concern | Convention |
|---------|------------|
| Names | Dart style: `lower_snake_case` files, `UpperCamelCase` types. Type names use the shared nouns of the PRD. Code and comments are in English. |
| Seats and teams | Seats have the numbers 0 to 3 in play order. Seats 0 and 2 form one team, seats 1 and 3 the other. |
| Match setup | One plain-data object holds the seed and the target points. The bot specification of each bot seat is not in the match setup: it lives in the holders of the table snapshot (AD-7), because `tichu_bots` depends on the engine. The settings screen writes the defaults; the table reads the match setup at the start of a match. |
| Rejections | The engine returns a rejection as a value with a reason code. The app turns the reason code into text. |
| Errors | An exception means a bug. No code catches an exception to continue silently. The simulation runner records the seed and fails. |
| User-visible text | Every text is in `app_en.arb` and `app_de.arb` (Flutter `gen-l10n`). The packages return codes, never text. German uses Swiss spelling (ss, not ß). CI fails when a key lacks a translation. |
| App state | Controllers are `ChangeNotifier` or `ValueNotifier` objects. The app uses no state-management package. |
| Storage | One storage service in the app wraps `shared_preferences`. Each stored value carries a schema version. The app drops a saved match with an unknown schema version and tells the player. |
| Saving | The app saves the table snapshot of a solo match after each accepted move. |
| Time | The engine has no clock. Time stamps exist only in logs, in ISO 8601 UTC. |
| Logging | The packages do not print. Each package writes log lines to a callback that the caller passes in. The app keeps the lines in memory and offers "copy log" in a debug build. |
| Network | The app makes no network call. The release manifest for Android has no `INTERNET` permission. The app has no analytics and no crash reporting service. |
| Versions on the link | The first message of a joiner carries the protocol version and the schema version. The host refuses a joiner with a different value. |
| Tests | Each package runs under `dart test` on Linux. The app runs under `flutter test`. |

## Stack

Versions were checked on 2026-12-22 against the Flutter release list and the pub.dev package API.

| Name | Version |
|------|---------|
| Flutter (stable) | 3.50.4, released 2026-12-21 |
| Dart | 3.14.4 (ships with Flutter 3.50.4) |
| Dart pub workspace | Part of the Dart SDK; checked with `dart pub get` on Dart 3.14.3 |
| `material_ui` | 1.14.0 (Flutter 3.50 deprecates `package:flutter/material.dart`) |
| `flutter_localizations`, `intl` | The versions that Flutter 3.50.4 pins |
| `shared_preferences` | 2.5.6, the version that pub resolves for `^2.5.6` in the workspace |
| `universal_ble` | 3.5.1, the version that pub resolves for `^3.5.1` in the workspace since story 3 of E03 (the prototype was built with 3.4.2) |
| `wakelock_plus` | 1.8.2, the version that pub resolves for `^1.8.2` in the workspace |
| `test` | 1.32.0, the version that `flutter_test` of Flutter 3.50.4 allows in the workspace |
| `lints`, `flutter_lints` | 6.1.0, 6.0.0 |
| Android floor | API 24, the Flutter 3.50 default |
| iOS floor | iOS 15.0, the Flutter 3.50 default |

## Structural seed and operations

**Deployment and environments.** The app has no server, no cloud account and no database. The phone is the only environment.

- Android: CI builds a release APK and stores it as a build artifact. Q installs the file by sideload.
- iOS: Q builds from Xcode on the Mac with a free Apple account (PRD OQ-5). CI only compiles the iOS build to catch errors.

**Gates before a build goes to a phone.**

| Gate | When | Bound |
|------|------|-------|
| `dart analyze`, `dart test`, `flutter test` | Every push | No finding, no failed test |
| Simulation, 1,000 matches | Every push that touches a package | No crash (OKR-1 Passable) |
| Simulation, 10,000 matches | On demand, before Q installs a new version | No crash (OKR-1 Good) |
| Bot ladder simulation | When a bot changes (E02) | OKR-2 Passable |

**Operational envelope.** The app keeps one saved solo match and the settings. A lost saved match is acceptable, so no backup exists. A table has at most 4 phones. No dependency is metered. GitHub Actions is free for this public repository. The only possible cost is the Apple Developer Program (PRD OQ-5).

**Directory scaffold.**

```
pubspec.yaml               workspace root
app/                       Flutter app
  lib/                     screens, l10n, storage
    ble/                   Bluetooth transport behind the link interface
    link_test/             link test: the place of the device tests H1 to H6
packages/
  tichu_engine/            rules engine
  tichu_bots/              bot interface and bots
  tichu_table/             table loop, game session, link interface, protocol
    bin/simulate.dart      simulation runner
docs/link-test.md          how to run the device tests with the link test
```

**Core entities.**

```mermaid
erDiagram
  TABLE ||--|| MATCH : runs
  MATCH ||--|| MATCH_SETUP : "starts from"
  MATCH ||--|{ ROUND : "is a series of"
  MATCH ||--|{ SEAT : "has 4"
  TEAM ||--|{ SEAT : "joins 2"
  SEAT |o--o| BOT : "held by"
  SEAT |o--o| HUMAN : "held by"
  SEAT ||--o{ MOVE : proposes
  ROUND ||--o{ MOVE : "changes with"
  TABLE ||--|| TABLE_SNAPSHOT : publishes
  TABLE_SNAPSHOT ||--|| GAME_STATE : holds
```

## Contract index

No contract file exists yet. The owning epic writes each contract in its own design document.

| Contract | Status | Owning epic | Canonical path |
|----------|--------|-------------|----------------|
| Engine API: game state, move, `apply`, legal moves, fallback move, seat view | Built | E01 | `packages/tichu_engine/lib/tichu_engine.dart` |
| JSON form of game state, move and match setup (schema version 2) | Built | E01 | `packages/tichu_engine/lib/src/json.dart` and the `toJson` / `fromJson` of each type |
| Bot interface and bot specification | Built | E01 (E02 extends) | `packages/tichu_bots/lib/tichu_bots.dart` |
| Game session and table snapshot, with the JSON form of the snapshot (schema version 2) | Built | E01 | `packages/tichu_table/lib/tichu_table.dart` |
| Link interface and table protocol (protocol version 1) | Built | E03 | `packages/tichu_table/lib/src/link.dart` (link interface, with a peer that connects again after a break; in-memory link with `drop` and `reconnect`) and `packages/tichu_table/lib/src/table_protocol.dart` (messages and their byte form, with the seating of a player that waits for a seat and the message `TableEnded`), both exported by `packages/tichu_table/lib/tichu_table.dart` |

## Capability map

| Epic | Capabilities | Code location | Governing IDs |
|------|--------------|---------------|---------------|
| E01 Rules engine and solo match | CAP-1, CAP-2, first part of CAP-3 and CAP-4 | `tichu_engine`; `tichu_table` (loop, local session, simulation runner); `tichu_bots` (interface, random bot); `app` (game screen, saved match) | AD-1 to AD-8 |
| E02 Bot ladder | CAP-3, CAP-4 | `tichu_bots`; simulation runner; bot execution in `app` | AD-3, AD-4, AD-7 |
| E03 Bluetooth table | CAP-5, CAP-6 | `tichu_table` (protocol, remote session, driver change); `app` (BLE transport, table screens) | AD-4, AD-5, AD-6, AD-8, AD-9 |
| E04 App shell | CAP-7 | `app` (settings, texts) | AD-6, conventions on text, storage and match setup |
| E05 UI and UX overhaul | CAP-2, CAP-7 | `app` (look of every screen, match table) | AD-6, AD-8, conventions on text |

## Explicitly deferred decisions

| Decision | Owner | Trigger |
|----------|-------|---------|
| Data model of cards and combinations; how the engine lists legal moves; the rule text that settles edge cases | E01 design | Start of E01 |
| The exact fallback move | E01 design | Start of E01 |
| Layout of the game screen and card faces (the published Tichu artwork is not ours to use) | E01 for a plain version, E04 for the look | Start of E01 |
| Bot algorithms, number of levels (PRD OQ-3), time budget, use of a trained model | E02 design | Start of E02 |
| How the app runs a bot outside the user-interface thread | E02 design; decided in story 4 of E02: the app starts a new isolate for each request to a search bot and builds the bot there from its bot specification (`app/lib/app_bots.dart`). The other bots answer in the thread of the table. | The first bot that needs more than one screen frame for a move |
| Messages of the table protocol, packing of snapshots for BLE, reconnect timing | E03 design | The messages in story 1 of E03, which needs no radio (decision of 2026-12-23 in the Notes of E03); packing and reconnect timing in story 3, with the device tests H1 to H6 |
| How a joiner is recognised at a rejoin | E03 design | Start of E03 |
| Default seating that keeps the time to table inside OKR-6 | E03 design | Start of E03 |
| A second transport (local Wi-Fi) | E03 | Only if the BLE device tests fail |
| A match that survives the loss of the host | A later version (PRD scope "Later") | After v1; AD-5 keeps the full state on each phone |
| Unfair bots | A later version | After E02; AD-7 already carries the information access value |

## Open questions

- App id for the stores (now `dev.tichu.tichu_app` on Android and `dev.tichu.tichuApp` on iOS as placeholders): Q decides before the first TestFlight or store upload.
- Paid Apple Developer Program (PRD OQ-5): Q decides before friends with iPhones test E03.
- Device tests H1 to H6: no test has run. Q runs them with the link test of the app, as `docs/link-test.md` says, when two phones are at hand (H6 needs 4 devices). Story 3 of E03 built the Bluetooth transport and the link test before any device test (Q, 2026-12-23); the prototype is removed. Stories 1 and 2 run over the in-memory link and do not need the result.

## Assumptions

Q has not confirmed these items. Each one stands until a test or Q changes it.

- **BLE link (AD-9, OKR-5, OKR-6):** The BLE star works between iPhone and Android as the tests H1 to H6 demand. No device test has run: the Bluetooth link is not run on a device. The transport of the app (`app/lib/ble/`) runs in unit tests on a fake radio only. The prototype was built in CI for Android, macOS and iOS, was never started, and is removed. The place of the device tests is the link test of the app (`docs/link-test.md`). Q said on 2026-12-22 to assume that the prototype works.
- **Snapshot size (AD-5):** A table snapshot is a few kB of JSON; no upper bound is proven. Measured on 2026-12-23 in the snapshot test of `tichu_table` over 11 simulated matches: the longest snapshot has 4,266 characters. The finished tricks of the round take most of it; each finished round of the match adds about 90. An estimate for a round in which every play is one card is about 5 kB, which is more than the measured matches show. The prototype's echo test uses 4 kB. The delay over BLE is not measured. E03 measures the real size and delay and may pack the bytes (AD-8).
- **Simulation speed (OKR-1 gates):** Measured on 2026-12-22: 1,000 simulated matches take 24 s in CI and about 50 s on the development machine. The gate stays in the CI run of each push.
- **Rule text:** "Standard rules" means the rules and the FAQ of the publisher, Fata Morgana. The rule reference of E01 names the sources and the 4 rules that Q decided.

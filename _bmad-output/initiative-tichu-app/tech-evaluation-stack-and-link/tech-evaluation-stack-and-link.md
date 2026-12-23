---
title: "Tech evaluation: app stack and phone-to-phone link"
template: tech-evaluation
version: 1.0.0
status: draft
created: "2026-12-12"
updated: "2026-12-23"
sources:
  - "../prd-tichu-app/prd-tichu-app.md"
  - "criteria.md"
  - "digests/stack.md"
  - "digests/link.md"
---

# Tech evaluation: app stack and phone-to-phone link

## Table of Contents

- [Executive summary](#executive-summary)
- [Decision scope and disqualifiers](#decision-scope-and-disqualifiers)
- [Candidates](#candidates)
- [Evaluation matrix](#evaluation-matrix)
- [TCO and lock-in](#tco-and-lock-in)
- [Spike and verification](#spike-and-verification)
- [Recommendation](#recommendation)
- [What this evaluation does not know](#what-this-evaluation-does-not-know)

## Executive summary

Two decisions from the PRD are open: the app stack (OQ-1) and the link between the phones (OQ-2). All facts below were retrieved on 2026-12-12. The two research digests hold every source: [stack](digests/stack.md), [link](digests/link.md).

| Decision | Recommended | Runner-up | Confidence |
|---|---|---|---|
| App stack | Flutter (score 4.15 of 5) | Kotlin Multiplatform (3.70) | medium-high |
| Link | Bluetooth Low Energy (BLE) GATT, star with the host in the middle (3.80) | Local Wi-Fi network (3.70) | medium |

What decided it:

- **Link.** BLE is the only link with shipped apps that connect an iPhone and an Android phone with no network around them. Google's Nearby Connections does not do it: its iOS build works over shared Wi-Fi only. Apple's Multipeer Connectivity is Apple-only. Nobody has shown Wi-Fi Aware working between an iPhone and an Android phone.
- **The link scores are almost a tie.** A local Wi-Fi network is simpler to build and more stable, but everyone must be on the same network first. If a table must work on a train or in a mountain hut, BLE is the only candidate left. Q has to confirm that requirement.
- **Stack.** Flutter has one maintained library (`universal_ble`) that does both BLE roles on iOS, Android and macOS. Kotlin Multiplatform has one too, but the part we need is 5 months old. React Native has no established one, and its JavaScript engine is a poor fit for bot search on the phone.

Cost: all candidates are free and open source. The only possible fee is the Apple Developer Program (USD 99 per year), and it is not needed for the prototype.

Next step: a throwaway prototype that proves the BLE link on Q's iPhone, Android phone and Mac before any architecture is written. No phone test was part of this research; every library claim is the library's own.

## Decision scope and disqualifiers

The criteria and weights were written and committed before the research ran: [criteria.md](criteria.md). They come from the PRD. Scores were given afterwards and the weights were not changed.

**Stack.** Disqualifiers: no build for both platforms; the rules engine cannot run headless on a Linux machine (headless engine, INV-5); the chosen link cannot be used on both platforms; cannot be built and installed with a Mac and a free Apple account.

| Criterion | Weight |
|---|---|
| Link support on both platforms | 25 % |
| One codebase for a solo developer with coding agents | 20 % |
| Headless simulation speed and tooling | 15 % |
| Bot path: search in background threads, model inference on the phone | 15 % |
| Build and test on Linux CI | 10 % |
| Ecosystem health | 10 % |
| Fit with Q's existing skills | 5 % |

**Link.** Disqualifiers: does not connect an iPhone to an Android phone; needs a server or internet (no server, INV-3); cannot hold 4 phones; needs hardware or a membership that friends cannot be expected to have.

| Criterion | Weight |
|---|---|
| Proven iPhone-to-Android interoperability | 30 % |
| Reliability of a 4-phone table (OKR-5) | 20 % |
| Time to table and setup friction (OKR-6) | 15 % |
| Library maturity | 15 % |
| Room for a game that survives a host drop | 10 % |
| Build effort | 10 % |

One gap in the locked list: "works with no network around" is not a disqualifier, because the PRD says "over Bluetooth" and never says why. See the recommendation.

## Candidates

### Link

| Candidate | Verified facts | Status |
|---|---|---|
| BLE GATT | iOS and Android apps can both advertise a service and run a GATT server in the foreground. bitchat (open source, in both app stores) runs every phone in both roles and keeps 6 to 8 links per phone. Ditto and Bridgefy also ship BLE between the platforms. A table needs 3 links. | In |
| Local Wi-Fi network (Bonjour/mDNS discovery, TCP) | Apple's own support engineers recommend it for iPhone-to-Android on the same Wi-Fi. iOS shows a local-network permission prompt. Since iOS 18 an iPhone hotspot blocks traffic between its clients over IPv4. Needs no internet. | In, with a condition: a shared network must exist |
| Google Nearby Connections | Repository README: "not an officially supported Google product"; for iOS, "the only medium supported is Wi-Fi LAN"; BLE on iOS is "possible, but not implemented". An issue asking for iOS BLE support (August 2026) has no answer. | Out as an offline link. On shared Wi-Fi it adds nothing over the candidate above. |
| Apple Multipeer Connectivity | Apple: "only works between Apple devices" (statement from 2017; no Android implementation found). | Out: no Android |
| Wi-Fi Aware | Apple supports it from iOS 26 on iPhone 12 and later, and requires pairing. In Apple's developer forum no poster got a data connection to Android working (2025 threads). | Out: iPhone-to-Android not demonstrated |
| Bridgefy SDK | BLE mesh for both platforms, but needs a licence key and internet once to validate it. | Out: breaks "no server" |
| Wi-Fi Direct, Bluetooth Classic | Not usable from iOS apps for this (thin evidence, one source). | Out |

### Stack

| Candidate | Current version | BLE with both roles on iOS and Android | Status |
|---|---|---|---|
| Flutter | 3.50.3, 2026-12-10; four feature releases in 2026 | `universal_ble` 3.4.2 (2026-11-27): central and peripheral in one package, also on macOS; about 156,000 downloads per month. Second option: `bluetooth_low_energy` 6.2.1, no release for 11 months. The best-known library, `flutter_blue_plus`, cannot act as peripheral. | In |
| Kotlin Multiplatform with Compose Multiplatform | Kotlin 2.5.0, Compose Multiplatform 1.13.0, both December 2026; iOS UI declared stable in May 2025 | Blue Falcon 3.8.2 (2026-12-10) documents a GATT server on Android, iOS and macOS. That module was first published in July 2026. Kable is central only; Nordic's library is Android only. | In |
| React Native | 0.89.0, 2026-12-09 | Both established libraries (`react-native-ble-plx`, `react-native-ble-manager`) are central only. `munim-bluetooth` 0.11.1 claims both roles; it is pre-1.0, one year old, with one maintainer. | In |
| Native twice (Swift and Kotlin, no shared UI) | n/a | Direct use of the platform APIs; everything written twice. | In as the baseline |
| Game engine (Godot, Unity) | n/a | One search found no maintained BLE peripheral plugin. Not examined further. | Not evaluated |

No stack is disqualified. All can be installed with a free Apple account (medium confidence: Apple's capability list has no Bluetooth entry that needs the paid program).

## Evaluation matrix

### Link

| Criterion (weight) | BLE GATT star | Local Wi-Fi network |
|---|---|---|
| iPhone-to-Android proof (30 %) | **5.** Three shipped products, one fully open source. | **4.** Standard technology, recommended by Apple; fewer shipped peer-to-peer examples found. |
| 4-phone reliability (20 %) | **3.** Capacity is enough. Android reports random connection errors (status 133) that need retries. No one has published drop rates for 30 to 60 minute sessions. | **4.** TCP on a good network is stable, but some routers and hotspots isolate clients. |
| Time to table (15 %) | **4.** No network setup. Scan and connect times between the platforms are not published. | **2.** Someone has to provide a network and the others join it by hand. |
| Library maturity (15 %) | **4.** `universal_ble` in Flutter. | **4.** [ASSUMPTION: socket and mDNS packages exist in every stack; not researched.] |
| Room for host hand-over (10 %) | **3.** Possible when every phone can take both roles, as bitchat shows. More work. | **4.** Any phone can open a socket. |
| Build effort (10 %) | **2.** Message fragmentation, a serial operation queue, reconnect logic and permissions on two platforms. | **4.** Sockets and a discovery call. |
| **Weighted total** | **3.80** | **3.70** |

The totals are too close to settle it. What separates the two is where they work: BLE works anywhere, the Wi-Fi option only where a network exists.

Host as peripheral or as central: no source compares the two between phones, so this part is reasoning. If the host is the peripheral, only the host's phone needs peripheral support, which is the weaker capability on older Android phones. If the host is the central, all three joiners need it. So the host should be the peripheral in v1. [ASSUMPTION: inference, to be tested in the prototype.]

### Stack

| Criterion (weight) | Flutter | Kotlin Multiplatform | React Native | Native twice |
|---|---|---|---|---|
| Link support (25 %) | **4.** One maintained library for both roles, also on the Mac. Not yet tested by us. | **3.** Library exists; the peripheral part is 5 months old. Fallback is hand-written code per platform. | **2.** Only a young one-maintainer library; otherwise native modules on both sides. | **1** |
| One codebase (20 %) | **5** | **4.** Shared UI is stable; more platform glue. | **4** | **1** |
| Headless simulation (15 %) | **4.** Plain Dart on Linux; speed close to Java and to Node with JIT in public benchmarks (2024 to 2025). | **5.** The JVM is the fastest tier here. | **4.** Node with JIT on CI. | **3** |
| Bot path (15 %) | **4.** Isolates for background search. The phone runs the same compiled Dart as CI. Maintained ONNX runtime package; the official TensorFlow Lite package has had no release for 13 months. | **3.** Fine on Android. On iOS the code runs as Kotlin/Native, which users report as 4 to 10 times slower than the JVM (anecdotal). No shared inference wrapper found. | **2.** On the phone, Hermes interprets bytecode. No benchmark for CPU-heavy code was found; Node without JIT is 8 to 57 times slower in one benchmark. Simulation speed on CI would not predict speed on the phone. | **3** |
| Linux CI (10 %) | **4.** [ASSUMPTION: unit tests and Android builds run on Linux; not retrieved in this run.] | **4.** JVM tests and Android builds on Linux; iOS targets need a Mac (verified). | **4** | **2** |
| Ecosystem health (10 %) | **4.** Quarterly releases; 93 % satisfaction in the mid-2026 survey; more outside than Google contributors. | **4.** Growing; iOS stable since 2025. | **4.** Fast releases; the 2025 to 2026 architecture change broke older native modules. | **4** |
| Q's skills (5 %) | **3** (not known) | **3** (not known) | **3** (not known) | **3** |
| **Weighted total** | **4.15** | **3.70** | **3.15** | **2.10** |

"Q's skills" is scored the same for all because Q has not said. It cannot change the order: even with 5 for Kotlin and 1 for Dart the totals are 4.05 against 3.80.

The two things that separate Flutter from Kotlin Multiplatform are the age of the BLE peripheral library and the unknown speed of Kotlin/Native on the iPhone. Both are testable. If the prototype shows `universal_ble` failing, the gap closes.

## TCO and lock-in

| | Flutter | Kotlin Multiplatform | React Native |
|---|---|---|---|
| Licence cost | none | none | none |
| Apple Developer Program | optional, USD 99 per year, for TestFlight | same | same |
| Exit cost if the stack fails | Engine and bots are Dart and would be rewritten. | Engine is Kotlin and could stay under native UIs. | Engine is TypeScript and could move to a web app. |
| Exit cost if the BLE library fails | Second library exists; then platform channels with native code. | Hand-written code per platform, which Kotlin makes direct. | Native modules on both sides. |

The link has low lock-in if the architecture hides it behind one interface ("send this message to that seat"). A second transport, such as local Wi-Fi, can then be added later without touching the game. The same interface allows a fake in-memory transport, so 4 simulated phones can play a match in CI.

## Spike and verification

A throwaway prototype, written in the recommended stack, that does nothing but connect phones and pass messages. Q has 1 iPhone, 1 Android phone and a Mac. `universal_ble` supports macOS, so the Mac is the third node. A fourth node needs one more phone, borrowed for an evening.

| # | Hypothesis | Pass |
|---|---|---|
| H1 | iPhone as host and Android as joiner exchange a 4 kB message in both directions, and the same with the roles swapped. | 20 of 20 connection attempts succeed in each direction. |
| H2 | Time from "create" to "connected" fits the time-to-table target (OKR-6). | Median under 10 s per joiner. |
| H3 | One host holds 2 joiners (iPhone, Android, Mac in each host role) for a full match length. | 60 minutes with a message every 10 s; every drop recovers by itself within 15 s. |
| H4 | A joiner that loses the link comes back. | Bluetooth off and on, and walking out of range: reconnect within 15 s. |
| H5 | Behaviour when the screen locks or the app goes to the background for 30 s is known. | Recorded; no pass mark. |
| H6 | One host holds 3 joiners. | Same as H3, once a fourth device is available. |

What flips the choice:

- H1 or H3 fails with `universal_ble`, and also with `bluetooth_low_energy`: Kotlin Multiplatform with Blue Falcon gets the same test before any hand-written native code.
- H3 fails on every library: BLE cannot carry a match. The local Wi-Fi link becomes the v1 link, and "works with no network around" is dropped.

The prototype needs no paid Apple account. Installs expire after 7 days.

Update of 2026-12-23: the prototype was built in CI and never started on a device. It is removed. Story 3 of E03 built the Bluetooth transport into the app, and the link test of the app is now the place of the tests H1 to H6. `docs/link-test.md` has the steps. The pass marks of the table stay. No test has run: the Bluetooth link is not run on a device.

The link test differs from the plan above in 3 points:

- It sends the table snapshots of a real match in place of the 4 kB echo and the message every 10 s. A snapshot goes from the host to each joiner about once a second and has about 1 kB to 4 kB. The messages from a joiner to the host are small.
- "Connect" in H1 and H2 is the whole rejoin: the link, the seat and the table snapshot.
- The app has no macOS build, so the Mac is no node. H3 needs 3 phones and H6 needs 4.

## Recommendation

1. **Link: BLE GATT, host as peripheral, behind a transport interface.** It is the only candidate with proof for mixed tables that works anywhere. Accepted downsides: the highest build effort of the candidates, and reliability that only the prototype can show.
2. **Stack: Flutter**, with the rules engine and bots as a pure Dart package that has no Flutter dependency. Accepted downside: if Flutter is abandoned later, the engine is rewritten.
3. **Before committing to either: run the prototype.** It tests the weakest point of both recommendations at once.

Revisit when: the prototype fails as described above; Q says a table only needs to work where Wi-Fi exists (then the simpler Wi-Fi link wins on effort); or Q already works in Kotlin and prefers it, in which case Kotlin Multiplatform is a defensible choice, at the cost of a younger BLE library.

Q's decisions on 2026-12-12:

- A table must work where there is no Wi-Fi. This rules out the local Wi-Fi link as the v1 link and leaves BLE.
- Q has no language preference, so the "Q's skills" criterion stays equal for all stacks.
- The prototype is written in Flutter. The stack and the link are confirmed or dropped when the prototype results are in.

Q's decision on 2026-12-22:

- Q had no time for the device tests and said to assume that the prototype works and to continue. Flutter and the BLE star are now the working choice for the architecture.
- [ASSUMPTION: the BLE link works between iPhone and Android as tested by H1 to H6. No device test has run. The prototype builds in CI for Android, macOS and iOS, and that is all that is verified.] The tests stay open and run before E03 is planned.

Q's decision on 2026-12-23:

- The Bluetooth link of the app (story 3 of E03) is built before any device test. The assumption above stays open: the transport runs in unit tests on a fake radio, and no device test has run. Q runs H1 to H6 with the link test of the app.

## What this evaluation does not know

- No library was run on a phone. Role support is what each README claims.
- No published numbers exist for scan and connect times between iPhone and Android, for drop rates over an hour, or for connection limits on iOS.
- The share of Android phones in use that cannot act as BLE peripheral was not found. If a friend's Android phone cannot, that phone can join but not host.
- No benchmark was found for Kotlin/Native on iOS or for Hermes on CPU-heavy code. Both scores rest on anecdotes and a proxy.
- No offline multiplayer game with mixed iPhone and Android tables was found as a reference. The proof for BLE comes from messaging and sync apps.
- GitHub stars and issue counts could not be read, so library popularity rests on registry download numbers only.

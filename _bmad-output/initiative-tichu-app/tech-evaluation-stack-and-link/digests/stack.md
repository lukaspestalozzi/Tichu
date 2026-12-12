# Digest: app stack (Flutter vs KMP/Compose vs React Native)

All sources were retrieved on 2026-12-12. Registry numbers (pub.dev, npm, Maven Central) are from the registry APIs on that day. "README" links are the raw README of the default branch on that day. Source keys such as [S1] are listed under "Sources".

## 1. Versions and cadence

| | Current stable | Released | Cadence in 2026 |
|---|---|---|---|
| Flutter | 3.50.3 (Dart 3.14.3) | 2026-12-10 | Four feature releases: 3.41 (02-11), 3.44 (05-18), 3.47 (08-12), 3.50 (11-11), each with 3 to 10 hotfixes [S1]. The 2027 schedule lists Feb, May, Aug, Nov [S2]. |
| Kotlin | 2.5.0 | 2026-12-02 | 2.4.20 on 09-07, 2.4.21 on 10-08 [S3]. |
| Compose Multiplatform | 1.13.0 | 2026-12-01 | 1.12.0 on 08-24, patches 09-22 and 10-15 [S4]. |
| React Native | 0.89.0 | 2026-12-09 | 0.84 on 02-11, 0.89 on 12-09: five minors in ten months. With 0.89, "0.86.x moves to unsupported" [S7][S8][S9]. |
| Expo SDK | 58.1.3 | 2026-12-12 | Not examined further [S7b]. |

Compose Multiplatform for iOS: JetBrains declared it stable with version 1.8.0 (blog URL dated 2025/05) [S5]. The KotlinConf'26 summary calls Compose Multiplatform "fully stable and production-ready on mobile and desktop" [S6].

## 2. BLE libraries: peripheral and central role

| Library | Latest, date | Roles on iOS + Android | Signals and limits |
|---|---|---|---|
| **Flutter** | | | |
| universal_ble | [3.4.2, 2026-11-27](https://pub.dev/api/packages/universal_ble) | Central and peripheral in one package. Peripheral mode (advertise, addService, notify) on Android, iOS, macOS, Windows since 2.0.0; Linux and Web unsupported ([README](https://raw.githubusercontent.com/Navideck/universal_ble/main/README.md), [changelog](https://raw.githubusercontent.com/Navideck/universal_ble/main/CHANGELOG.md)) | 167 likes, 155,819 downloads per 30 days, 160/160 points ([score](https://pub.dev/api/packages/universal_ble/score)). No L2CAP mention found. |
| flutter_blue_plus | [2.3.16, 2026-11-29](https://pub.dev/api/packages/flutter_blue_plus) | **Central only**: "It supports BLE Central Role only" ([README](https://raw.githubusercontent.com/chipweinberger/flutter_blue_plus/master/packages/flutter_blue_plus/README.md)) | 1,277 likes, 394,502 downloads. For-profit use needs a paid commercial license. |
| ble_peripheral | [2.4.0, 2024-12-12](https://pub.dev/api/packages/ble_peripheral) | Peripheral only | README: "merged into universal_ble and is no longer maintained separately" ([README](https://raw.githubusercontent.com/rohitsangwan01/ble_peripheral/main/README.md)). |
| bluetooth_low_energy | [6.2.1, 2026-01-17](https://pub.dev/api/packages/bluetooth_low_energy) | Central and peripheral (CentralManager, PeripheralManager) ([README](https://raw.githubusercontent.com/yanshouwang/bluetooth_low_energy/master/bluetooth_low_energy/README.md)) | 131 likes, 20,739 downloads. No release for 11 months. iOS advertising carries only name and service UUIDs. No L2CAP mention. |
| flutter_ble_peripheral | [3.2.2, 2026-12-12](https://pub.dev/api/packages/flutter_ble_peripheral) | Peripheral only. Advertising plus a fixed GATT server with one notify and one write characteristic; the central side is a separate package ([README](https://raw.githubusercontent.com/juliansteenbakker/flutter_ble_peripheral/master/README.md)) | 64 likes, 5,562 downloads. |
| **KMP** | | | |
| Kable | [0.46.1, 2026-12-07](https://repo1.maven.org/maven2/com/juul/kable/kable-core/maven-metadata.xml) | **Central only by absence**: the README documents scanning and remote peripherals; no advertising or GATT server API ([README](https://raw.githubusercontent.com/JuulLabs/kable/main/README.md)) | Popularity not retrievable. |
| Blue Falcon | [3.8.2, 2026-12-10](https://repo1.maven.org/maven2/dev/bluefalcon/blue-falcon-peripheral/) | Central engines plus module `blue-falcon-peripheral`: "Production GATT-server backends are available on Android, iOS, and macOS", multi-central sessions ([README](https://raw.githubusercontent.com/Reedyuk/blue-falcon/master/README.md)) | Peripheral module first published 2026-07-20 (3.5.1), so about five months old. L2CAP server documented (Android 10+, iOS 11+). Popularity not retrievable. |
| Nordic Kotlin BLE Library | [2.0.0-beta13, 2026-12-10](https://repo1.maven.org/maven2/no/nordicsemi/kotlin/ble/client-core/) | Both roles, **Android only**: title "Kotlin BLE Library for Android" ([README 2.0](https://raw.githubusercontent.com/NordicSemiconductor/Kotlin-BLE-Library/version/2.0/README.md)) | Still beta. No iOS implementation mentioned. |
| **React Native** | | | |
| react-native-ble-plx | [3.5.1, 2026-02-18](https://registry.npmjs.org/react-native-ble-plx) | **Central only**: "It does NOT support … communicating between phones using BLE (Peripheral support)" ([README](https://raw.githubusercontent.com/dotintent/react-native-ble-plx/master/README.md)) | |
| react-native-ble-manager | [14.1.0, 2026-12-11](https://registry.npmjs.org/react-native-ble-manager) | **Central only by absence** of any peripheral API in the README ([README](https://raw.githubusercontent.com/innoveit/react-native-ble-manager/master/README.md)) | New Architecture only from RN 0.76. |
| munim-bluetooth | [0.11.1, 2026-11-17](https://registry.npmjs.org/munim-bluetooth) | Central, peripheral GATT server and L2CAP on iOS and Android, per its own README table ([README](https://raw.githubusercontent.com/munimtechnologies/munim-bluetooth/main/README.md)) | First release 2025-11-12, 58 versions, one npm maintainer, pre-1.0. Needs Nitro modules, RN 0.78+, no Expo Go. |
| react-native-multi-ble-peripheral | [0.1.8, 2025-11-29](https://registry.npmjs.org/react-native-multi-ble-peripheral) | Peripheral only | npm description is "test". |
| react-native-ble-advertiser | [0.0.17, 2022-09-27](https://registry.npmjs.org/react-native-ble-advertiser) | Advertising only | Stale. `react-native-peripheral` and `react-native-ble-peripheral` last released in 2019. |

Open-issue counts and GitHub stars could not be retrieved (GitHub API and npm download API were blocked).

## 3. Headless engine and raw compute

- Dart: the Dart SDK runs standalone on Linux, as JIT or as AOT executable. Benchmarks Game (Dart 3.7.0, Feb 2025): AOT was faster than JIT in 7 of 10 tasks; AOT vs Node.js 23.8 is close (n-body 6.79 s vs 8.55 s, fannkuch 11.93 s vs 11.07 s, binary-trees 9.57 s vs 8.61 s) [S11][S12].
- Kotlin: a Linux host can build "any supported target, except for Apple targets" [S13]. The JVM target is therefore the CI path. iOS targets build and test on macOS hosts only [S13].
- plb2 (Apple M1; Dart 3.2.4, OpenJDK 20, Node 21.5): Dart JIT, Java and Node are within about 2.5x of each other (nqueen 3.62 / 3.92 / 3.73 s; matmul 2.74 / 1.14 / 2.88 s). Node with JIT disabled needed 55 s and 163 s for the same tasks, 8 to 57 times slower [S14].
- Hermes: its README says the production path is ahead-of-time bytecode where "the interpreter runs it. This is how React Native apps run"; a baseline JIT is "optional" [S15]. Hermes V1 is the default since RN 0.84 [S9]. The only published numbers found are load-time gains of 2.5% to 9% in one app [S10]. No CPU-bound Hermes benchmark was found. The plb2 no-JIT figures are a proxy only.
- Kotlin/Native vs JVM: no official benchmark found. One Kotlin Slack thread (Nov 2025) gives user reports: "less than 10" times slower than JVM, "sometimes only around 4 times", and "GC is still years behind JVM" [S16]. This is thin and anecdotal.
- Consequence for React Native: simulations in Node on CI use a JIT; the phone uses Hermes. CI speed does not predict phone speed.

## 4. Bot path: background compute and on-device ML

| | Background compute | ML inference packages |
|---|---|---|
| Flutter | Isolates with message passing; `Isolate.run` for a worker; not on Flutter web (Dart 3.14 docs) [S17] | [tflite_flutter 0.12.1, 2025-10-28](https://pub.dev/api/packages/tflite_flutter) (publisher tensorflow.org, no release for 13 months); [flutter_onnxruntime 1.10.0, 2026-11-29](https://pub.dev/api/packages/flutter_onnxruntime) (community, 53,598 downloads); [executorch_flutter 0.9.1, 2026-11-15](https://pub.dev/api/packages/executorch_flutter) (community, 893 downloads) |
| KMP | No source retrieved | Android artifacts only: [onnxruntime-android 1.32.0, 2026-11-13](https://repo1.maven.org/maven2/com/microsoft/onnxruntime/onnxruntime-android/maven-metadata.xml); [executorch-android 1.5.1, 2026-10-01](https://repo1.maven.org/maven2/org/pytorch/executorch-android/maven-metadata.xml). No KMP wrapper was checked. |
| React Native | [react-native-worklets 0.14.1, 2026-12-01](https://registry.npmjs.org/react-native-worklets) ("The React Native multithreading library"); Nitro native modules | [react-native-fast-tflite 3.0.1, 2026-04-21](https://registry.npmjs.org/react-native-fast-tflite); [onnxruntime-react-native 1.24.3, 2026-03-05](https://registry.npmjs.org/onnxruntime-react-native) (eight minors behind the Android artifact); [react-native-executorch 1.0.0, 2026-12-07](https://registry.npmjs.org/react-native-executorch) |

## 5. Build and delivery

- Free Apple account: Xcode creates a free "Personal Team" for signing. The app "expires after 7 days"; limits are 3 apps per iPhone and 3 registered devices. Background Modes are available to free accounts. Push, in-app purchase, Sign in with Apple, NFC, iCloud and associated domains need the paid program. TestFlight needs the paid program [S18].
- Apple's capability list has no Bluetooth row; Bluetooth is therefore not a signing capability on that list [S19]. The cell values of that table could not be read.
- Expo cloud builds: iOS can be compiled from Linux, but installing such a build on an iPhone needs the paid program; simulator builds do not [S18].
- KMP: "Building final binaries for Apple targets on Linux and Windows is also not possible" [S13].
- Flutter-specific and KMP-specific confirmation of the Personal Team flow was not retrieved.

## 6. Ecosystem facts, 2025 to 2026

- Flutter: 2026 roadmap (2026-02-24) states "non-Google contributors now outnumber those of us employed by Google" and calls the roadmap intent, not a guarantee [S20]. Q2 2026 survey (2026-08-06, 3,500+ respondents): 93% satisfied; 83% trust Flutter, 62% trust Google to meet their needs; Canonical now leads the desktop roadmap [S21].
- React Native: 0.82 (2025-10-08) runs only on the New Architecture [S10]. 0.84 (2026-02-11) made Hermes V1 and precompiled iOS binaries the default [S9]. 0.89 removes more legacy APIs and makes Swift Package Manager the default for new projects [S8]. Older native modules must support the New Architecture.
- KMP: KotlinConf'26 summary: top apps using KMP "more than doubling over the past year"; over 3,500 libraries on klibs.io; Swift Export moves to Alpha in Kotlin 2.4 [S6].

## 7. AI coding agents

- MobileDev-Bench (arXiv, 2026-03-26): 307 Android-native, 63 Flutter and 14 React Native tasks; models resolved 3.39% to 5.21% overall; no per-framework rates [S22].
- JetBrains Kotlin benchmark (URL dated 2026/07): 105 tasks, best agent 85.71%; no KMP tasks yet; no comparison with other languages [S23].
- Flutter (2026-04-01): an MCP tool for hot reload exists; no measured results [S24]. In the Q2 2026 survey 32% of respondents use Claude Code [S21].
- React Native 0.89: DevTools features "are available to agents debugging over CDP" [S8].
- No evidence found that compares agent effectiveness across the three stacks.

## Other contenders

One search for Godot and Unity BLE peripheral plugins returned one Unity asset and no Godot plugin; neither was examined. No evidence found that a game engine or a native-twice approach beats A to C on the peripheral role or on headless simulation.

## Unverified beliefs

- Kotlin on the JVM performs like Java in plb2.
- `flutter build ios` needs macOS; `dart test` needs no device.
- The Personal Team flow works the same for Flutter and KMP as described for Expo.
- Kotlin coroutines run on several threads on iOS.
- The Flock fork of Flutter (2024) has little activity.
- iOS restricts BLE advertising in the background.

## Evidence gaps

- No CPU-bound benchmark for Hermes or for Kotlin/Native on iOS.
- No issue counts, stars or npm downloads for any BLE library.
- No test of any peripheral library on real phones; all role claims are the libraries' own statements.
- L2CAP: no statement found for universal_ble or bluetooth_low_energy.
- Web pages were read through a summarising fetch tool; quotes were not checked against the raw HTML.

## Surprises

- The most downloaded Flutter BLE library is central only and needs a paid license for commercial use.
- A KMP library (Blue Falcon) documents peripheral role and L2CAP server on both platforms, but only since mid-2026.
- Both established React Native BLE libraries are central only; the one both-role library is a one-maintainer package first released in November 2025.
- The official TensorFlow Lite plugin for Flutter has had no release since October 2025.
- Flutter developers trust Flutter (83%) clearly more than Google (62%).

## Sources

- [S1] Google, Flutter release index (JSON), entries to 2026-12-10
- [S2] Flutter docs, SDK archive, updated 2026-11-20
- [S3] Maven Central, kotlin-stdlib listing
- [S4] Maven Central, compose-gradle-plugin listing
- [S5] JetBrains blog, Compose Multiplatform 1.8.0, May 2025
- [S6] JetBrains blog, KotlinConf'26 keynote highlights, May 2026
- [S7] npm registry, react-native; [S7b] npm registry, expo
- [S8] React Native blog, 0.89, 2026-12-09
- [S9] React Native blog, 0.84, 2026-02-11
- [S10] React Native blog, 0.82, 2025-10-08
- [S11] Benchmarks Game, Node.js vs Dart AOT, Dart 3.7.0 (Feb 2025)
- [S12] Benchmarks Game, Dart AOT vs Dart JIT, Dart 3.7.0 (Feb 2025)
- [S13] Kotlin docs, Kotlin/Native target support, 2026-11-24
- [S14] attractivechaos, plb2 README, undated
- [S15] Meta, Hermes README (branch static_h), undated
- [S16] Kotlin Slack archive, thread of 2025-11-02 to 2025-11-16
- [S17] Dart docs, Isolates, updated 2026-12-11
- [S18] Expo blog, Apple Developer Program free vs paid, 2026 (no exact date)
- [S19] Apple, Supported capabilities (iOS), undated
- [S20] Flutter blog, 2026 roadmap, 2026-02-24
- [S21] Flutter blog, Q2 2026 survey, 2026-08-06
- [S22] Fakorede et al., MobileDev-Bench, arXiv 2603.24946v1, 2026-03-26
- [S23] JetBrains blog, Kotlin benchmark for AI coding agents, July 2026
- [S24] Flutter blog, Dart and Flutter and AI in 2026, 2026-04-01

[S1]: https://storage.googleapis.com/flutter_infra_release/releases/releases_linux.json
[S2]: https://docs.flutter.dev/release/archive
[S3]: https://repo1.maven.org/maven2/org/jetbrains/kotlin/kotlin-stdlib/
[S4]: https://repo1.maven.org/maven2/org/jetbrains/compose/compose-gradle-plugin/
[S5]: https://blog.jetbrains.com/kotlin/2025/05/compose-multiplatform-1-8-0-released-compose-multiplatform-for-ios-is-stable-and-production-ready/
[S6]: https://blog.jetbrains.com/kotlin/2026/05/kotlinconf26-keynote-highlights/
[S7]: https://registry.npmjs.org/react-native
[S7b]: https://registry.npmjs.org/expo
[S8]: https://reactnative.dev/blog/2026/12/09/react-native-0.89
[S9]: https://reactnative.dev/blog/2026/02/11/react-native-0.84
[S10]: https://reactnative.dev/blog/2025/10/08/react-native-0.82
[S11]: https://benchmarksgame-team.pages.debian.net/benchmarksgame/fastest/node-dartexe.html
[S12]: https://benchmarksgame-team.pages.debian.net/benchmarksgame/fastest/dartexe-dartjit.html
[S13]: https://kotlinlang.org/docs/native-target-support.html
[S14]: https://raw.githubusercontent.com/attractivechaos/plb2/master/README.md
[S15]: https://raw.githubusercontent.com/facebook/hermes/static_h/README.md
[S16]: https://slack-chats.kotlinlang.org/t/32673186/it-s-been-a-few-years-since-i-was-following-kotlin-native-su
[S17]: https://dart.dev/language/isolates
[S18]: https://expo.dev/blog/apple-developer-program-explained-free-vs-paid
[S19]: https://developer.apple.com/help/account/reference/supported-capabilities-ios/
[S20]: https://flutter.dev/blog/flutter-darts-2026-roadmap
[S21]: https://flutter.dev/blog/flutter-q2-2026-survey
[S22]: https://arxiv.org/html/2603.24946v1
[S23]: https://blog.jetbrains.com/kotlin/2026/07/introducing-the-kotlin-benchmark-for-ai-coding-agents
[S24]: https://flutter.dev/blog/how-dart-and-flutter-are-thinking-about-ai-in-2026

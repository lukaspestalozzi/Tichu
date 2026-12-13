# Digest: phone-to-phone link (iPhone + Android, no server)

Research run: 2026-12-12. Access date for every source: 2026-12-12. Sources are numbered [Sx] and listed at the end with publisher and date. Some pages were served from stored copies (oldest 2026-09-27); these are marked in the source list. Reports older than about 3 years are marked **old**.

## Summary per candidate

| Candidate | iPhone-to-Android without shared network | Evidence |
|---|---|---|
| 1 BLE GATT | Yes, shipped (bitchat, Bridgefy, Ditto) | solid |
| 2 Nearby Connections | No: iOS build supports Wi-Fi LAN only | solid (repo README), docs conflict |
| 3 Multipeer Connectivity | No | solid, source from 2017 |
| 4 Wi-Fi Aware | Not demonstrated; forum reports show failures | medium (forums, 2025) |
| 5 Local IP + mDNS | Only where a shared network exists; iPhone hotspot has limits | medium |
| 6 Wi-Fi Direct, Bluetooth Classic | Not available to iOS apps for this | thin to medium |

## 1. BLE GATT between iOS and Android

**Roles.** An iOS app can advertise and run a GATT server through `CBPeripheralManager`. It may advertise only a local name and service UUIDs: 28 bytes in the foreground, plus 10 bytes in the scan response for the local name only. In the background the local name is dropped and UUIDs move to an overflow area that only iOS scanners see [S1, **old**, 2013; background rule repeated in S2, 2026]. iOS cannot set manufacturer data; an iPhone in the foreground sends about 20 advertisements per second [S3, 2024]. Android has GATT server and advertising APIs, but "Older device chipsets might not support BLE peripheral mode" and Bluetooth 4.1 devices are central only [S4, 2026-12-01]. No figure for how many current phones lack it was found.

**Connection limits.** Apple: "There is a limit, but the numbers are not published", and it varies per device [S5, Oct 2024]. Android: no official number found; a Samsung forum answer says it depends on the chip [S6, undated]. A blog reports developer experience of 7 to 10 on iOS and 10 to 20 on Android [S7, 2024]. bitchat ships with 6 central links on iOS and 8 connections on Android [S8, S9]. A table of 4 needs 3.

**Permissions.** Android 12+: runtime `BLUETOOTH_SCAN`, `BLUETOOTH_ADVERTISE`, `BLUETOOTH_CONNECT`; `neverForLocation` on SCAN removes the location requirement; Android 11 and lower need `ACCESS_FINE_LOCATION` [S10, 2026-12-04]. bitchat-android still requests location "required for BLE scanning" [S9]. iOS needs `NSBluetoothAlwaysUsageDescription` [S11].

**MTU and throughput.** Android default 23, maximum 517; since Android 14 the OS negotiates 517 by itself for GATT clients and ignores later `requestMtu` calls [S12, 2024]. iOS negotiates automatically with no API; one blog states most devices negotiate 517 since iOS 16 [S13, 2026, single source]. bitchat fragments at 469 bytes ("~512 MTU minus protocol overhead") on both platforms [S8]. Throughput: about 18 KB/s at MTU 185 and 45 KB/s at 517 [S13]; "tens of KB/s of real world throughput" [S3]. A game state of a few kB fits.

**Connection interval.** iOS minimum 15 ms and not settable by the app; Android minimum 7.5 ms through `requestConnectionPriority` [S13].

**Scan and connect time.** No measured iOS-to-Android figures were found. Related facts: Android connection attempts time out after about 30 s (10 s seen on Samsung); Android allows 5 `startScan` calls per 30 s per app [S12].

**Pitfalls.** Status 133 is the most common Android connection error, "can sometimes be very random", and the fix is `close()` plus retry; GATT operations must be queued serially; Android 13 had bonding bugs [S12]. One Android phone rotated its MAC on every connection; changing the Android device name has system-wide effects [S3]. Identify peers by a random app-chosen ID, not by address [S3].

**L2CAP channels.** `CBL2CAPChannel` exists since iOS 11 and macOS 10.13 [S14]. Android has `listenUsingL2capChannel` since Android 10 [S15, S3]. Ditto uses L2CAP between platforms with GATT fallback down to Android 6 [S3]. One forum report: an insecure channel between iPhone and Android works; the secure variant fails unless the phones are paired [S16, undated]. Evidence is thin: two field reports.

## 2. Topology: host as peripheral or host as central

No source was found that compares the two for iOS and Android. This is an evidence gap. What the sources do show:

- Shipped cross-platform apps avoid the choice: in bitchat "every device is simultaneously a GATT central and peripheral" [S8]; Ditto peers are equal and pick the central by a random tie-break [S3].
- Peripheral support is the weaker capability on Android [S4]. Central support is universal.
- Punch Through notes that a peripheral typically serves one central at a time, while an Android central connects to several peripherals [S12]. This is a general statement about accessories, not about phones.

Inference (not evidence): host-as-peripheral needs peripheral support on one phone only; host-as-central needs it on all three joiners. Implementing both roles, as bitchat does, also serves a later host hand-over.

## 3. Google Nearby Connections on iOS

- Repository README: "This is not an officially supported Google product" [S17].
- Connections README, macOS and iOS build: "The only medium supported is Wi-Fi LAN." The medium table marks every BLE row for iOS as "possible, but not implemented" [S18].
- Open issue #4522 "Any plans for iOS BLE support?" (2026-08-28), no maintainer reply seen [S19, S20].
- The official Swift guide (updated 2026-10-01) lists a Bluetooth usage key "to discover and advertise nearby devices over Bluetooth Low Energy" and a Wi-Fi Hotspot option [S11]. This conflicts with the README. No report of a working BLE-only iOS-to-Android connection was found.
- Swift package targets iOS 13+ [S21]. A third-party index lists the latest tagged release as v0.0.1-ios from 2021-11-16 [S22]; the GitHub releases page was not read.
- Android side: the API stops switching radios on by itself in late 2026 [S23]; an open issue reports advertising failures on Android 17 [S19].
- The Flutter plugin `nearby_connections` 4.3.0 describes itself as Android only [S24].

Result: on current evidence iOS-to-Android works only when both phones share a Wi-Fi network.

## 4. Apple Multipeer Connectivity

Apple DTS: "The on-the-wire protocol used by peer-to-peer Wi-Fi networking is not documented for third-party use, so this technique only works between Apple devices", and "The high-level protocol used by Multipeer Connectivity is not documented for third-party use" [S25, Feb 2017, **old**]. Multipeer uses Bonjour internally [S26]. No Android implementation was found.

## 5. Wi-Fi Aware

- Apple: framework available from iOS 26.0, iPhone 12 and later. Needs the `com.apple.developer.wifi-aware` entitlement and pairing through DeviceDiscoveryUI or AccessorySetupKit before any connection. The documentation speaks of "Wi-Fi Aware certified accessories" [S27, S28]. No regional limit is stated there.
- Interoperability with Android: in Apple's forum thread (June to September 2025) no poster reached a working data path. Apple's guidelines require Wi-Fi Aware 4.0; in one test only a Galaxy S25 reported pairing support, and pairing with iOS 26 still failed [S29]. A second thread reports that Android uses service name and password while iOS uses PIN pairing; Apple's answer was to file an enhancement request [S30]. A later thread still seeks testers [S31].
- bitchat-android has a Wi-Fi Aware transport; the iOS README lists none [S8, S9].
- Free Apple account: not determined. Android device share: no figure found. Cross-platform libraries: none found.

## 6. Local IP network with mDNS

- iOS shows a local-network alert on the first Bonjour or outgoing local operation. The app needs `NSLocalNetworkUsageDescription` and `NSBonjourServices`. Listening for incoming TCP needs no permission, but registering a Bonjour service does. Custom multicast needs an extra entitlement; plain Bonjour does not [S26, rev. 2026-10-06].
- iPhone Personal Hotspot since iOS 18: clients cannot reach each other over IPv4; Apple says to use IPv6 link-local. Broadcast discovery stopped working for the reporter. Apple DTS: "Personal Hotspot is intended as a user-level feature, not an API" [S32].
- Apple DTS recommends Bonjour plus unicast for iPhone-to-Android on the same Wi-Fi [S33, 2021, **old**]. Berty uses mDNS for this case [S34].
- Android hotspot behaviour and router client isolation: no primary source was read.
- Friction: someone must own a network and the others must join it by hand; this works against the 30-second target.

## 7. Shipped apps and projects

| Project | Link | Mixed iOS and Android | Source |
|---|---|---|---|
| bitchat | BLE GATT mesh, both roles; Noise encryption | Yes; Android "fully protocol-compatible with the iOS version"; in both stores | S8, S9 |
| Ditto (SDK) | BLE L2CAP, GATT fallback | Yes, per conference talk | S3 |
| Bridgefy (SDK) | BLE mesh | Yes, but needs an API key and internet once to validate the licence | S35 |
| Berty | BLE and mDNS | Claimed; mixed BLE not verified | S34 |
| Briar | Bluetooth, Wi-Fi | README lists Google Play only; no iOS | S36 |
| Nearby Connections | Wi-Fi LAN on iOS | Only on shared Wi-Fi | S18 |

No offline multiplayer game with mixed platforms was found.

## 8. Libraries (short)

| Stack | Package | Latest | Roles per own description |
|---|---|---|---|
| Flutter | flutter_blue_plus | 2.3.16, 2026-11-29 | connects to BLE devices |
| Flutter | bluetooth_low_energy | 6.2.1, 2026-01-17 | central and peripheral |
| Flutter | flutter_ble_peripheral | 3.2.2, 2026-12-12 | peripheral, advertising |
| Flutter | ble_peripheral | 2.4.0, 2024-12-12 | peripheral; 2 years without release |
| Flutter | universal_ble | 3.4.2, 2026-11-27 | cross-platform BLE |
| React Native | react-native-ble-plx | 3.5.1, 2026-02-18 | BLE library |
| React Native | react-native-ble-manager | 14.1.0, 2026-12-11 | BLE module |
| React Native | munim-bluetooth | 0.11.1, 2026-11-17 | central, peripheral, L2CAP; version 0.x |
| React Native | react-native-peripheral | 0.0.3, 2019 | abandoned |
| Kotlin | Kable (kable-core) | 0.46.1, 2026-12-07 | not checked |
| Kotlin | Nordic Kotlin BLE (client-android, advertiser-android) | 2.0.0-beta13, 2026-12-10 | Android artifacts; beta |

Sources: pub.dev, npm and Maven Central registry APIs [S24]. Known issues were not researched.

## 9. Testing with 1 iPhone and 1 Android phone

- iOS Simulator: Bluetooth is "not supported" [S37]. It also does not support local network privacy [S26].
- Android Emulator (33.1.4.0+): virtual Bluetooth controller Netsim. Emulators on one Netsim process talk to each other and to Bumble virtual devices; a USB dongle can be bridged with caveats [S38]. No radio behaviour.
- bitchat-android: "BLE mesh behavior is difficult to emulate; ... radio-level behavior needs real devices" [S9].
- Mac as extra node: Core Bluetooth, including L2CAP, exists on macOS [S14]; bitchat ships one universal app for iOS and macOS [S8]. A Mac build of the link layer is therefore a realistic third node.
- Fourth node (suggestion, not tested by any source): an old Android phone, or an Android emulator with a bridged dongle [S38].
- google/nearby: "Linux has no mediums implemented" [S18].

## Unverified beliefs

- iOS caches GATT services of a peer and needs a Service Changed indication after changes.
- An iPhone negotiates MTU 185 with many peers (only seen as a table row in S13).
- Bluetooth Classic on iOS needs the MFi programme; Wi-Fi Direct has no iOS API (S18 marks Wi-Fi Direct on iOS as not possible, without reasons).
- Wi-Fi Aware on iOS exists because of the EU Digital Markets Act (forum commenter in S30 only).
- flutter_blue_plus and Kable are central only.
- A Linux laptop with BlueZ can act as GATT peripheral or central.
- Nearly all Android phones sold since about 2017 support advertising.

## Evidence gaps

- No comparison of host-as-peripheral against host-as-central between phones.
- No measured scan and connect times, and no drop statistics for sessions of 30 to 60 minutes.
- No published connection limits for iOS; none official for Android.
- Share of Android phones without peripheral mode; share with Wi-Fi Aware.
- Whether a free Apple account can sign the Wi-Fi Aware entitlement.
- mDNS on Android hotspots; host-to-client traffic on iPhone hotspots.
- Current release state of google/nearby for iOS.
- Any mixed-platform offline game.
- Leads found but not read: Espressif blog on Wi-Fi Aware from ESP to iPhone (2026-08, https://developer.espressif.com/blog/2026/08/wifi-aware-esp-to-iphone/); Apple forum threads 853064 (Wi-Fi Aware, Android path), 788807 (Wi-Fi Aware entitlement signing failure) and 801718 (iOS 26 truncates the advertised local name).

## Surprises

- Nearby Connections does not solve cross-platform offline play: the iOS build has no BLE medium [S18], although Google's own guide suggests it [S11].
- In the sources read, no working iPhone-to-Android Wi-Fi Aware connection is documented, more than a year after iOS 26 [S29, S30, S31].
- iPhone hotspots block client-to-client IPv4 since iOS 18 [S32].
- Android 14+ sets MTU 517 by itself, and iOS 16+ reportedly reaches 517 too [S12, S13]; the common "185 on iOS" figure was not confirmed.
- Bridgefy, sold as an offline SDK, needs internet for licence validation [S35].
- The strongest open reference for this exact link (bitchat) is public domain and runs both roles on every device [S8, S9].

## Sources

- S1 Apple, Core Bluetooth Programming Guide, best practices for peripherals, 2013-09-18: https://developer.apple.com/library/content/documentation/NetworkingInternetWeb/Conceptual/CoreBluetooth_concepts/BestPracticesForSettingUpYourIOSDeviceAsAPeripheral/BestPracticesForSettingUpYourIOSDeviceAsAPeripheral.html
- S2 Offline Protocol, 2026-10-01: https://www.offlineprotocol.com/learning/bluetooth-le/how-do-iphone-and-android-message-over-bluetooth
- S3 T. Karpiniec, "Building Cross-Platform Offline-First Apps with BLE", 2024-05-17: https://octet-stream.net/b/scb/building-cross-platform-offline-first-apps-with-ble.html
- S4 Android Open Source Project, Bluetooth Low Energy, 2026-12-01: https://source.android.com/docs/core/connect/bluetooth/ble
- S5 Apple Developer Forums, DTS reply, Oct 2024 (copy of 2026-10-26): https://developer.apple.com/forums/thread/766537
- S6 Samsung Developer Forum, undated: https://forum.developer.samsung.com/t/samsung-smarphones-bluetooth-le-peripheral-device-maximum/23431
- S7 Uy Nguyen, 2024-06-30: https://uynguyen.github.io/2024/06/30/Best-practice-iOS-vs-Android-Bluetooth/
- S8 bitchat (iOS, macOS) README, WHITEPAPER.md, TransportConfig.swift, main branch: https://raw.githubusercontent.com/permissionlesstech/bitchat/main/README.md
- S9 bitchat-android README and AppConstants.kt, main branch: https://raw.githubusercontent.com/permissionlesstech/bitchat-android/main/README.md
- S10 Android Developers, Bluetooth permissions, 2026-12-04: https://developer.android.com/develop/connectivity/bluetooth/bt-permissions
- S11 Google, Nearby Connections Swift get started, 2026-10-01: https://developers.google.com/nearby/connections/swift/get-started
- S12 Punch Through, Android BLE guide, updated 2024-04-17: https://punchthrough.com/android-ble-guide/
- S13 Uy Nguyen, 2026-04-12: https://uynguyen.github.io/2026/04/12/Reliable-BLE-Data-Transfer-MTU-Throughput-Chunking/
- S14 Apple, CBL2CAPChannel (copy of 2026-11-12): https://developer.apple.com/documentation/corebluetooth/cbl2capchannel.md
- S15 AOSP mirror, BluetoothAdapter.java, android10-release: https://raw.githubusercontent.com/aosp-mirror/platform_frameworks_base/android10-release/core/java/android/bluetooth/BluetoothAdapter.java
- S16 Apple Developer Forums, L2CAP iOS and Android, undated: https://developer.apple.com/forums/thread/675960
- S17 google/nearby README, main: https://raw.githubusercontent.com/google/nearby/main/README.md
- S18 google/nearby connections README, main: https://raw.githubusercontent.com/google/nearby/main/connections/README.md
- S19 google/nearby issue list (copy of 2026-11-01): https://www.github.com/google/nearby/issues
- S20 google/nearby issue 4522, 2026-08-28 (copy of 2026-09-27): https://github.com/google/nearby/issues/4522
- S21 google/nearby Package.swift, main: https://raw.githubusercontent.com/google/nearby/main/Package.swift
- S22 Swift Package Registry: https://swiftpackageregistry.com/google/nearby
- S23 Android Developers Blog, Nearby Connections changes, undated: https://developer.android.com/blog/posts/upcoming-changes-to-the-nearby-connections-api?authuser=3
- S24 Registries: https://pub.dev/api/packages/bluetooth_low_energy , https://registry.npmjs.org/munim-bluetooth , https://repo1.maven.org/maven2/com/juul/kable/kable-core/maven-metadata.xml (same pattern for the other packages)
- S25 Apple Developer Forums, DTS reply, Feb 2017: https://developer.apple.com/forums/thread/71774
- S26 Apple, TN3179 Understanding local network privacy, rev. 2026-10-06: https://developer.apple.com/documentation/technotes/tn3179-understanding-local-network-privacy.md
- S27 Apple, Wi-Fi Aware framework: https://developer.apple.com/documentation/wifiaware.md
- S28 Apple, Adopting Wi-Fi Aware: https://developer.apple.com/documentation/wifiaware/adopting-wi-fi-aware.md
- S29 Apple Developer Forums, Wi-Fi Aware iOS 26 and Android, Jun to Sep 2025 (copy of 2026-10-20): https://developer.apple.com/forums/thread/790195
- S30 Apple Developer Forums, incompatibility with Android, undated: https://developer.apple.com/forums/thread/800453
- S31 Apple Developer Forums, call for testers, undated: https://developer.apple.com/forums/thread/845528
- S32 Apple Developer Forums, Personal Hotspot in iOS 18, undated: https://developer.apple.com/forums/thread/773086
- S33 Apple Developer Forums, DTS reply, Jun 2021: https://developer.apple.com/forums/thread/682292
- S34 Berty README, master: https://raw.githubusercontent.com/berty/berty/master/README.md
- S35 Bridgefy SDK READMEs: https://raw.githubusercontent.com/bridgefy/sdk-ios/master/README.md , https://raw.githubusercontent.com/bridgefy/sdk-android/main/README.md
- S36 Briar README, master: https://raw.githubusercontent.com/briar/briar/master/README.md
- S37 Apple, Simulator Help, differences between simulated and physical devices: https://help.apple.com/simulator/mac/current/en.lproj/devb0244142d.html
- S38 Google Bumble documentation, Android platform: https://google.github.io/bumble/platforms/android.html

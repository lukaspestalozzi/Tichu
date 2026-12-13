# BLE link prototype

A throwaway Flutter app that answers one question: can an iPhone, an Android phone and a Mac hold a Bluetooth Low Energy link that is good enough for a Tichu table? It connects devices and passes test messages. It contains no game.

The tests and pass marks come from the tech evaluation, section "Spike and verification":
`_bmad-output/initiative-tichu-app/tech-evaluation-stack-and-link/tech-evaluation-stack-and-link.md`.

## State

- Checked in the cloud session on 2026-12-12 with Flutter 3.50.3: `flutter analyze` reports no issues, and the 3 unit tests pass (message framing, session over a fake link).
- CI builds it on every push (`.github/workflows/ble-link-prototype.yml`). The first run on 2026-12-13 passed: Android APK, macOS app, and an unsigned iOS compile. The APK and the macOS app are artifacts of each run.
- Not checked: the app has never run on a device. Expect to fix things on the first run.

## Install from CI

Open the latest "BLE link prototype" run under the repository's Actions tab and download the artifacts.

- Android: unzip `ble-link-android-apk` and install `app-release.apk`. Each CI build has a new debug signature, so uninstall the old app first.
- macOS: unzip `ble-link-macos-app`. The app is not notarized, so macOS blocks the first start; allow it under System Settings, Privacy & Security. Whether Bluetooth works in this build is not tested. If it does not, build on the Mac as described below.
- iPhone: CI cannot deliver an installable build. Use the steps below with the Mac.

## Build and run

You need Flutter 3.50 or newer, Xcode, and the Android SDK.

```sh
cd prototypes/ble_link
flutter pub get
flutter devices                    # lists the ids of the Mac and the phones
flutter run -d macos
flutter run -d <android-id> --release
flutter run -d <iphone-id> --release
```

Use `--release` on the phones. A debug build on an iPhone only starts from the cable, and the tests need the phones away from the Mac.

iPhone with a free Apple account:

1. Open `ios/Runner.xcworkspace` in Xcode. Under Signing & Capabilities, pick your Personal Team.
2. If Xcode rejects the bundle id `dev.tichu.bleLink`, change it to any id that is yours.
3. On the iPhone, turn on Developer Mode (Settings, Privacy & Security). After the first install, trust the developer under Settings, General, VPN & Device Management.
4. The install expires after 7 days. Run the command again to renew it.

If the Mac build cannot use Bluetooth, open `macos/Runner.xcworkspace` and set the same team there. This was not tested.

Each device shows a name such as `TI-3FA2` in the title bar. Allow the Bluetooth prompts.

## What the buttons do

| Button | Role | What it does |
|---|---|---|
| Host a table | host | Advertises the table and accepts joiners. |
| Join a table | joiner | Scans for hosts and lists them. "Join" connects, then sends one small echo to prove both directions, and logs the time. |
| Echo 4 kB | both | Sends 4096 random bytes to each peer, waits until the same bytes come back, and logs the time. |
| Soak 60 min | both | Sends a small echo to each peer every 10 s for 60 minutes and logs a summary. |
| Connect ×20 | joiner | Disconnects and reconnects 20 times, and logs how many attempts worked, the median and the slowest. |
| Leave | joiner | Disconnects on purpose. |
| Copy log | both | Copies the whole log to the clipboard. |

The screen stays on while a role is active.

## Tests

Run each test once per host device. Start with the two phones; add the Mac as second joiner for T3.

| Test | Steps | Pass |
|---|---|---|
| T1 Both directions (H1) | Host on device A, join from device B. Press "Echo 4 kB" on both. Then press "Connect ×20" on B. Swap the roles and repeat. | Both echoes say OK. 20 of 20 connects OK in each direction. |
| T2 Time to connect (H2) | Read "median" from the "Connect ×20" summary, and "Joined ... in ... ms" from the first join. | Median under 10 000 ms. |
| T3 One hour, two joiners (H3) | Host on one device, join from the other two. Press "Soak 60 min" on the host. Leave the devices on the table. Repeat with each device as host. | "failed 0" in the summary, or every failure is followed by a "Reconnected after" line under 15 000 ms. |
| T4 Drop and return (H4) | While joined: turn Bluetooth off on the joiner for 10 s, then on. Then carry the joiner out of range and come back. | "Reconnected after ... ms" under 15 000 ms after Bluetooth is back or the phone is in range again. |
| T5 Background (H5) | While joined, lock the joiner's screen for 30 s, then unlock. Do the same on the host. Then switch to another app for 30 s. | No pass mark. The log shows what happened. |
| T6 Three joiners (H6) | Same as T3 with a fourth device. | Same as T3. |

After each test, press "Copy log" on every device and paste the logs into the project thread, with a line that says which device was the host.

## Things to watch for

- An Android host that never appears in the iPhone's host list, or the other way round.
- A host whose name shows as "(no name)". The joiner then cannot recognise it after a drop if several hosts are in range.
- "Direct connect failed ... scanning" lines. They show that the phone's address changed or that the system forgot the device.
- A warning on the host that it "cannot notify one joiner alone". Results with two joiners are then not valid.

## Code map

| File | Content |
|---|---|
| `lib/link.dart` | The `Link` interface that hides the transport, and the service ids. |
| `lib/framing.dart` | Splits a message into frames of BLE packet size and rebuilds it. |
| `lib/ble_host.dart` | Host end: BLE peripheral with one service. |
| `lib/ble_joiner.dart` | Joiner end: BLE central. |
| `lib/session.dart` | Hello and echo messages, the echo and soak tests. Works on any `Link`. |
| `lib/joiner_controller.dart` | Join, reconnect after a drop, the repeated-connect test. |
| `lib/main.dart` | The one screen. |

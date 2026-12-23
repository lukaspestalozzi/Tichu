# Link test: the Bluetooth tests on phones

The link test is a screen of the Tichu app. A phone hosts or joins a table over Bluetooth, and a bot plays the match at every seat. The screen writes a log. With it you run the device tests H1 to H6 of the tech evaluation (`_bmad-output/initiative-tichu-app/tech-evaluation-stack-and-link/tech-evaluation-stack-and-link.md`, section "Spike and verification").

## State

- Checked on 2026-12-23 in the cloud session with Flutter 3.50.3: `flutter analyze` reports no issues and the tests of the app pass. The tests run the Bluetooth code on a fake radio.
- Not checked: the Bluetooth link has never run on a phone. The Android build and the iOS compile of this version have not run yet; CI runs them after the push. Expect to fix things on the first run.

## What you need

- H1, H2, H4, H5: 2 phones.
- H3: 3 phones. With 2 phones, run it with 1 joiner and say so in the thread.
- H6: 4 phones.
- The app has no macOS build, so the Mac is no test device.

## Install

Android:

1. Open the latest "CI" run of the branch under the repository's Actions tab.
2. Download the artifact `tichu-android-apk` and unzip it.
3. Install `app-release.apk`. If Android refuses, uninstall the old Tichu app first. A saved solo match is lost then.

iPhone (needs the Mac, Xcode and Flutter 3.50 or newer):

1. Open `app/ios/Runner.xcworkspace` in Xcode. Under Signing & Capabilities, pick your Personal Team. If Xcode rejects the bundle id, change it to any id that is yours.
2. On the iPhone, turn on Developer Mode (Settings, Privacy & Security).
3. Connect the iPhone and run:
   ```sh
   cd app
   flutter pub get
   flutter devices
   flutter run -d <iphone-id> --release
   ```
4. After the first install, trust the developer on the iPhone under Settings, General, VPN & Device Management.
5. With a free Apple account the install expires after 7 days. Run the command again to renew it.

## The screen

On the home screen, tap "Link test". The controls are on the left and the log is on the right.

| Button | What it does |
|---|---|
| Host a table | Opens a table and advertises it. The phone has seat 0. |
| Join a table | Lists the tables nearby. Tap a table to join it. |
| Start: 250 points | Host only. Starts a short match of a few rounds. A round takes about a minute. |
| Start: 5000 points | Host only. Starts a long match. In a test with no radio it took 57 minutes. |
| Reconnect 20 times | Joiner only, after the match has started. Breaks the link 20 times and measures each rejoin. |
| Leave | Ends the role. A host closes its table. |
| Copy log | Copies the whole log to the clipboard. |

Good to know:

- Each phone has a name such as `Phone 3fa2`. The list of tables shows the first 8 characters of the name of the host.
- Allow the Bluetooth prompts at the first tap on "Host a table" or "Join a table".
- The screen stays on while a phone hosts or has joined.
- The log stays after "Leave". The arrow at the top left closes the link test and drops the log, so copy the log first.
- One table plays one match. For a second match, tap "Leave" on the host and start again.

## Tests

Run each test once with each phone as host.

### H1: both directions, 2 phones

1. Phone A: tap "Host a table".
2. Phone B: tap "Join a table", then tap the table of phone A. Wait for the line "Linked to the host." and the seats.
3. Phone A: tap "Start: 250 points".
4. Phone B: tap "Reconnect 20 times". Wait until the button shows this text again.
5. Wait until both phones show "The match has ended."
6. Copy the log on both phones (see "What to paste").
7. Tap "Leave" on both phones. Swap the roles and repeat.

Pass:

- Both logs have a line `match ended:` with the same score.
- The log of phone B has the line `reconnects: 20 of 20 worked`.

### H2: time to connect

No new run. Read the log of the joiner of H1:

- `seat 1 after ... ms`: the time from the tap on the table to the seat.
- `reconnects: ... median ... ms`: the median of the 20 rejoins.

Pass: the median is under 10000 ms. Write the first number into the thread too.

### H3: one hour, 2 joiners, 3 phones

1. Phone A: tap "Host a table".
2. Phones B and C: join the table of phone A.
3. Phone A: tap "Start: 5000 points". Note the time.
4. Leave the phones on the table for 60 minutes. If the match ends earlier, note the time, tap "Leave" on phone A and repeat the steps 1 to 3 for the rest of the hour.
5. After 60 minutes, tap "Leave" on phone A. The other phones show "The host closed the table."
6. Copy the log on every phone.
7. Repeat with each phone as host.

Pass:

- No phone shows "The table is lost".
- In the logs of the joiners, each line `link to the host lost` is followed by a line `rejoined after ... ms` with less than 15000 ms.

Also read the line `snapshots sent: ..., longest delay ... ms` near the end of the log of the host. It has no pass mark. A delay above 1000 ms is a finding for the thread.

### H4: drop and return, 2 phones

1. Host on phone A, join from phone B, tap "Start: 5000 points" on phone A.
2. Phone B: turn Bluetooth off. Wait 10 s. Turn Bluetooth on and note the time of the phone clock with seconds.
3. Wait for the line `rejoined after ... ms` in the log of phone B.
4. Carry phone B out of range until its screen shows "No link to the host". Come back and note the time when you are next to phone A again.
5. Wait for the next line `rejoined after ... ms`.
6. Copy the log on both phones.

Pass: each `rejoined` line has a time stamp at most 15 s after the time that you noted. The number in the line counts from the loss of the link, so it also holds the time with Bluetooth off or out of range.

### H5: background, 2 phones

1. Host on phone A, join from phone B, tap "Start: 5000 points" on phone A.
2. Phone B: lock the screen with the power button for 30 s, then unlock.
3. Phone A: the same.
4. Phone B: switch to another app for 30 s, then come back.
5. Copy the log on both phones.

No pass mark. The logs show what happened.

### H6: 3 joiners, 4 phones

As H3, with 3 joiners.

## What to paste into the project thread

After each test, tap "Copy log" on every phone and paste each log into the thread. Add:

- the test (H1 to H6) and which phone was the host,
- the model and the system version of each phone,
- for H4, the times that you noted.

The log of a host after one hour has about 4,000 lines and 300 kB. If the thread does not take it, paste it into a text file and attach the file.

## Things to watch for

- A table that never appears in the list of the other phone.
- A table with "no name" in the list. The joiner then finds it after a drop only while the host keeps its Bluetooth address.
- Lines `connect to ... failed` and `the scan found the table with the new device id`: the address of the host changed, or the system forgot the device.
- A line `frames of 20 bytes to ...` in the log of a host: the host does not know the packet size of that joiner, and its snapshots are slow.
- A line `advertising failed` in the log of a host.
- Lines `move rejected`. One now and then is normal. Many in a row are a finding.
- An Android host sets the Bluetooth name of the phone to the advertised name while it hosts. If the phone keeps that name after "Leave", say so in the thread.

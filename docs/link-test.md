# Link test: the Bluetooth tests on phones

The link test is a screen of the Tichu app. A phone hosts or joins a table over Bluetooth, and a bot plays the match at every seat. The screen writes a log. With it you run the device tests H1 to H6 of the tech evaluation (`_bmad-output/initiative-tichu-app/tech-evaluation-stack-and-link/tech-evaluation-stack-and-link.md`, section "Spike and verification").

## State

- Checked on 2026-12-23 in the cloud session with Flutter 3.50.3: `flutter analyze` reports no issues and the tests of the app pass. The tests run the Bluetooth code on a fake radio.
- Not checked: the Bluetooth link has never run on a phone. Every number and every behaviour of a phone in this file is an expectation, from the tests on the fake radio or from the source of the Bluetooth plugin. Expect to fix things on the first run.

## What you need

- H1, H2, H4, H5: 2 phones.
- H3: 3 phones. With 2 phones, run it with 1 joiner and say so in the thread.
- H6: 4 phones.
- The app has no macOS build, so the Mac is no test device.

## Install

Android:

1. Open the latest "CI" run of the branch under the repository's Actions tab.
2. Download the artifact `tichu-android-apk` and unzip it.
3. Install `app-release.apk`. A build installs over an older one: every build since story 3 of the app shell is signed with the same key and carries the number of its CI run, which the settings screen shows as "Build". Android refuses when the installed app has another key (a build from before that story, or a debug build) or a higher build number (a later CI run than the APK). A release build from a development machine has build number 1 and installs over nothing. Uninstall the old Tichu app then. The saved solo match, the settings and the player name are lost with it.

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

On the home screen, tap "Link test" ("Verbindungstest" on a German phone). The controls are on the left and the log is on the right. This file uses the English texts; the table has the German ones. The lines of the log are English on every phone.

| Button | On a German phone | What it does |
|---|---|---|
| Host a table | Tisch eröffnen | Opens a table and advertises it. The phone has seat 0. |
| Join a table | Tisch beitreten | Lists the tables nearby. Tap a table to join it. |
| Start: 250 points | Start: 250 Punkte | Host only. Starts a short match of a few rounds. |
| Start: 5000 points | Start: 5000 Punkte | Host only. Starts a long match. On the fake radio it took 57 minutes. |
| Reconnect 20 times | 20-mal neu verbinden | Joiner only, after the match has started. Breaks the link 20 times and measures each rejoin. |
| Leave | Verlassen | Ends the role. A host closes its table. |
| Copy short log | Kurzes Protokoll kopieren | Copies the log without the lines of single table snapshots. Its last line sums them up. |
| Copy log | Protokoll kopieren | Copies the whole log. |

Good to know:

- Each phone has a name such as `Phone 3fa2`. The list of tables shows the first 8 characters of the name of the host.
- Allow the Bluetooth prompts at the first tap on "Host a table" or "Join a table". If the first tap on an iPhone ends with "Bluetooth did not work", tap again after the prompt.
- The app asks the phone to keep the screen on while it hosts or has joined.
- While a phone hosts or has joined, the arrow at the top left and the back gesture do nothing. Tap "Leave" first.
- The log stays after "Leave". It is gone when you close the link test, so copy it before that.
- After a copy the screen says "Copied: ... lines". If it says "Not copied", the log was too long for the clipboard of the phone: use "Copy short log".
- One table plays one match. For a second match, tap "Leave" on the host and start again.
- After "Leave" the buttons come back when the radio has closed. That can take a moment.

## Tests

Run each test once with each phone as host.

### H1: both directions, 2 phones

1. Phone A: tap "Host a table".
2. Phone B: tap "Join a table", then tap the table of phone A. Wait for the line "Linked to the host." and the seats.
3. Phone A: tap "Start: 250 points".
4. Phone B: tap "Reconnect 20 times". Wait until the button shows this text again.
5. Wait until both phones show "The match has ended."
6. Tap "Leave" on phone A. Phone B then shows "The host closed the table."
7. Tap "Copy log" on both phones and paste each log (see "What to paste").
8. Swap the roles and repeat.

Pass:

- Both logs have a line `match ended:` with the same score.
- The log of phone B has the line `reconnects: 20 of 20 worked`.

### H2: time to connect

No new run. Read the log of the joiner of H1:

- `seat 1 after ... ms`: the time from the tap on the table to the seat. Each run gives this number once.
- `reconnects: ... median ... ms`: the median of the 20 rejoins.

Pass: the first number is under 10000 ms in each direction. The second number has no pass mark of its own; it shows how long a rejoin takes.

### H3: one hour, 2 joiners, 3 phones

1. Phone A: tap "Host a table".
2. Phones B and C: join the table of phone A.
3. Phone A: tap "Start: 5000 points". Note the time.
4. Leave the phones on the table for 60 minutes. If the match ends earlier, note the time, tap "Leave" on phone A and repeat the steps 1 to 3 for the rest of the hour.
5. After 60 minutes, tap "Leave" on phone A. The other phones show "The host closed the table."
6. Tap "Copy short log" on every phone and paste each log.
7. Repeat with each phone as host.

Pass:

- No phone shows "The table is lost".
- In the logs of the joiners, each line `link to the host lost` is followed by a line `rejoined after ... ms` with less than 15000 ms.

Also read the line `snapshots sent: ..., longest delay ... ms` at the end of the log of the host. It has no pass mark. A delay above 1000 ms is a finding for the thread; I may then ask for the whole log.

### H4: drop and return, 2 phones

1. Host on phone A, join from phone B, tap "Start: 5000 points" on phone A.
2. Phone B: turn Bluetooth off. Wait 10 s. Turn Bluetooth on and note the time of the phone clock with seconds.
3. Wait for the line `rejoined after ... ms` in the log of phone B.
4. Carry phone B out of range until its screen shows "No link to the host". Come back within 40 s and note the time when you are next to phone A again.
5. Wait for the next line `rejoined after ... ms`.
6. Tap "Leave" on phone A, then "Copy log" on both phones.

Pass: each `rejoined` line has a time stamp at most 15 s after the time that you noted. The number in the line counts from the first loss of the link, so it also holds the time with Bluetooth off or out of range.

Notes:

- A joiner gives the table up after 60 s with no link. It then shows "The table is lost: ..." and its role ends. Keep each break shorter than that.
- On Android, turn Bluetooth off in the quick settings, so the app stays open.
- On an iPhone, use the Settings app and come back to Tichu at once. As far as I know, the Bluetooth button of the Control Centre only cuts accessories off and leaves Bluetooth on. The way through Settings puts the app in the background for a moment, which is the case of H5. Say in the thread which way you used.

### H5: background, 2 phones

1. Host on phone A, join from phone B, tap "Start: 5000 points" on phone A.
2. Phone B: lock the screen with the power button for 30 s, then unlock.
3. Phone A: the same.
4. Phone B: switch to another app for 30 s, then come back.
5. Tap "Leave" on phone A, then "Copy log" on both phones.

No pass mark. The logs show what happened.

### H6: 3 joiners, 4 phones

As H3, with 3 joiners.

## Match test: drops, and 5 matches with 4 phones

This test uses the real match screens, not the link test: "Play with friends" ("Mit Freunden spielen") on the home screen. It has run on the fake radio only. Do H1 to H4 first; if they fail, this test fails too.

### Drop and return, 3 phones or more

1. Phone A: tap "Play with friends", then "Create a table". The other phones join it. Tap "Start match" on phone A.
2. Phone B: turn Bluetooth off. Expected: phone B says "No link to the table. The phone tries again." On the other phones the seat of phone B says "waits", and when its turn comes the table says "The table waits for ...".
3. Phone A: tap the seat of phone B and choose a bot. Expected: the seat says "Bot for ..." and the match goes on.
4. Phone B: turn Bluetooth on within 60 s of step 2. Expected: phone B has its seat and its hand again.
5. Phone B: close the app fully, open it again, and tap "Back to the table". Expected: the match shows again with no further tap.
6. One more phone, if you have it: join the table while the match runs. Expected: at the end of the round, phone A shows "... waits for a seat." with the button "Give a seat".

If a step goes another way, write down the step, the phones and what each screen said.

### 5 matches with 4 phones

1. 4 players sit down with 4 phones. One taps "Create a table", 3 join, and the match starts with no bot.
2. Play the match to the end.
3. Before you tap "Home", note the 2 lines at the match result of the host: "Drops: ..., rejoins: ..." and "Table full after ... s" (the time from "Create a table" until 4 players were seated). A screenshot is enough. The host should have typed a player name before, because the name sheet is not part of the time.
4. Repeat until 5 matches are played, if you can with another host each time.

Paste the notes of the 5 matches into the project thread, with the model and the system version of each phone. For a match that did not finish, say what the phones showed.

## What to paste into the project thread

After each test, copy the log on every phone and paste each log into the thread. Add:

- the test (H1 to H6) and which phone was the host,
- the model and the system version of each phone,
- for H4, the times that you noted.

Use "Copy short log" after the long matches of H3 and H6. On the fake radio the whole log of a host had about 4,000 lines and 390 kB after one hour, and the short one a small part of that. If the thread does not take a log, paste it into a text file and attach the file.

## Things to watch for

- A table that never appears in the list of the other phone. An Android phone can refuse a scan when the app started several in half a minute, and the app does not learn of it. Tap "Leave", wait 30 s and try again before you report it.
- "Bluetooth did not work." after "Host a table" on an Android phone, with `Data too large` in the log. The phone then had a long Bluetooth name when the app set the short one. Tap "Host a table" again and say in the thread whether the second try worked.
- A line `uncaught error:` with lines of a stack below it. That is a bug in the app; paste the log.
- A table with "no name" in the list. The joiner then finds it after a drop only while the host keeps its Bluetooth address.
- Lines `connect to ... failed` and `the scan found the table with the new device id`: the address of the host changed, or the system forgot the device.
- A line `frames of 20 bytes to ...` in the log of a host: the host does not know the packet size of that joiner, and its snapshots are slow.
- A line `advertising failed` in the log of a host. With `the advertising ended by itself` the phone stopped the table, for example because its Bluetooth went off. An Android host does not come back from that: tap "Leave" and host again.
- Lines `move rejected`. The tests on the fake radio have none, so each one is worth a word in the thread.
- An Android host sets the Bluetooth name of the phone to the advertised name while it hosts. If the phone keeps that name after "Leave", say so in the thread.

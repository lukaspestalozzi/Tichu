---
id: 3
type: story
title: "An update installs over the old app"
parent: epic-app-shell
covers: [E04-REQ-21, E04-REQ-22, E04-REQ-23, E04-REQ-24, E04-REQ-25]
okrs: []
invariants: [INV-7]
context: [_bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md, _bmad-output/initiative-tichu-app/deferred-work.md, .github/workflows/ci.yml]
after: [2]
refined: true
hitl: true
risk: medium
---

# An update installs over the old app

## Description

The CI signs every release APK with one key that lies in the repository, and gives each build the number of its CI run as its version code. So the APK of a later run installs over an earlier one and the phone keeps the saved match, the settings and the player. The app stays out of the backup of an Android phone, and the settings screen shows the build number.

## Requirements

- **E04-REQ-21 — One signing key:** The CI shall sign the release APK of every run with the same key.
- **E04-REQ-22 — Update in place:** WHEN a player installs the APK of a later CI run over an earlier one, the phone shall keep every stored value of the app.
- **E04-REQ-23 — App id:** The Android app and the iPhone app shall carry the app id that Q names.
- **E04-REQ-24 — No phone backup:** The Android app shall keep its stored values out of the backup of the phone.
- **E04-REQ-25 — Build number:** The settings screen shall show the number of the CI run that built the app.

## Invariants & Boundaries

- Binding invariants: `INV-7` (Two languages): the line with the build number is in `app_en.arb` and `app_de.arb`.
- The key is public on purpose (Q, 2026-12-24, "1a"): the key file and its password are in the repository. Its certificate names no person. The build file says in a comment what the key is for and that a store release needs another one.
- The app id stays `dev.tichu.tichu_app` on Android and `dev.tichu.tichuApp` on the iPhone (Q, 2026-12-24, "2b"). No file of the iPhone project changes.
- Must not change: the permissions of the release APK and their CI check (INV-3, E03-REQ-31); the artifact name `tichu-android-apk`; the debug build, which keeps the debug key.
- No new package dependency: the app gets the build number at build time, not from a plugin.
- Non-goal: the backup of an iPhone (epic, Boundaries).

## Verification

| Case / ID | Input / Condition | Expected Observable Output | Check Method |
| --- | --- | --- | --- |
| E04-REQ-21 | The release APK of a CI run | Its signing certificate is the certificate of the key file in the repository | CI step: the SHA-256 of the certificate of the APK (`apksigner`) equals the fingerprint of the key file, which is written in the workflow |
| E04-REQ-22 | The release APK of CI run N | Its version code is N, so a later run has a higher one | CI step on the output of `aapt2 dump badging` |
| E04-REQ-22 | Q installs the APK of a later run over an earlier one, both with the new key | No uninstall; "Continue" still offers the saved match; the settings and the player name are as before | Q on the phone, at the end |
| E04-REQ-23 | The release APK | Its package is `dev.tichu.tichu_app` | CI step on the output of `aapt2 dump badging` |
| E04-REQ-24 | The merged manifest of the release APK | `allowBackup` is false, and the rules for Android 12 and newer take every stored value out of the cloud backup and out of the transfer to a new phone | CI step on the manifest in the APK; the rules file by inspection |
| E04-REQ-25 | A build with build number 123; a build with none | The settings screen shows "Build 123"; a build with no number shows "Local build"; both languages; fits 568 x 320 | Widget test, layout test |
| Older checks | The CI steps for the permissions | Pass unchanged | CI |

Verify: Q installs the APK of one CI run, starts a solo match and leaves it, installs the APK of a later run over it with no uninstall, and continues the saved match; the settings screen shows the new build number.

## References

- parent — _bmad-output/initiative-tichu-app/tickets/epic-app-shell/epic-app-shell.md, section Requirements and the 2 Decisions of 2026-12-24 in the Notes
- architecture — _bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md (convention Network; Operational envelope)
- deferred work — _bmad-output/initiative-tichu-app/deferred-work.md, the entry on the stored player id in a phone backup
- CI — .github/workflows/ci.yml, job android
- Android — https://developer.android.com/identity/data/autobackup (read 2026-12-24): on Android 12 and newer `allowBackup="false"` stops the cloud backup but on some phones not the transfer to a new phone; `dataExtractionRules` covers both

## Notes

- Decision: 2026-12-24. Q: "1a 2b". A key file in the public repository signs the release APK, and the app id stays.
- Assumption: the first APK with the new key does not install over an APK of an earlier build, which has the debug key of its CI runner. Q uninstalls the old app one last time; the saved match and the player are lost once.
- Assumption: the build number is the run number of the workflow `ci.yml` (`github.run_number`). It is the version code of the APK and reaches the app as a compile-time value. A re-run of a CI run has the same number.
- Assumption: a build from a machine with no CI shows "Local build", in German "Lokaler Build".
- Assumption: the line with the build number stands at the left of "Back" on the settings screen, where story 2 left room.
- Assumption: the APK of a branch whose CI run is older than the installed build does not install over it (Android refuses a lower version code). Q installs builds in the order of their runs.

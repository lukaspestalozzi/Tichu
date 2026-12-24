---
title: 'An update installs over the old app'
type: feature
ticket: '3'
created: '2026-12-24'
status: in-progress
baseline_revision: 'ed834cd92417eedee39775a09f23d55633454ce3'
route: full
route_source: auto
risk: medium
review: quick
review_source: pinned
lenses_ran: []
review_loop_iteration: 0
context:
  - _bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md
  - _bmad-output/initiative-tichu-app/deferred-work.md
  - .github/workflows/ci.yml
  - _bmad-output/initiative-tichu-app/tickets/epic-app-shell/epic-app-shell.md
  - _bmad-output/initiative-tichu-app/tickets/epic-app-shell/tickets/story-an-update-installs-over-the-old-app.md
---

<frozen-after-approval reason="human-owned intent — do not modify unless human renegotiates">

## Intent

**Traces:** E04-REQ-21, E04-REQ-22, E04-REQ-23, E04-REQ-24, E04-REQ-25, INV-7

**Problem:** Each CI run signs the release APK with the debug key of its runner, and every build has version code 1. So Android refuses an update, Q uninstalls the app for each new build, and the saved match, the settings and the player are lost. The stored player id can also travel to a second phone in a backup, and no screen says which build runs.

**Approach:** A key file in the repository signs the release build (Q, 2026-12-24: "1a"). The CI passes its run number as the build number: it is the version code of the APK, and the settings screen shows it. The manifest takes the app out of the Android backup and out of the transfer to a new phone. CI steps check the certificate, the version code, the package and the backup flag of the APK. The app id stays (Q: "2b").

## Boundaries & Constraints

**Always:** INV-7: the texts of the build line are in both arb files. The key is public on purpose: its certificate names no person, and a comment at the signing config says what the key is for and that a store release needs another one. The CI checks read the APK that the job uploads. A check that cannot read its input fails; it never passes on empty output.

**Never:** No secret in the repository settings and no key outside the repository. No change of the app id, of the iPhone project, of the permissions or of their CI check, of the artifact name, or of the signing of a debug build. No new package dependency. No name, address or domain of a person in the certificate or in a file.

## I/O & Edge-Case Matrix

| ID | Scenario | Input / State | Expected Output / Behavior | Error Handling |
|----|----------|--------------|---------------------------|----------------|
| E04-REQ-21 | One key | The release APK of a CI run | The SHA-256 of its signing certificate equals that of the key file in the repository | `apksigner` or `keytool` prints no digest: the step fails |
| E04-REQ-22 | Version code | The release APK of CI run N | `versionCode='N'` | No `package:` line: the step fails |
| E04-REQ-23 | App id | The release APK | `package: name='dev.tichu.tichu_app'` | As above |
| E04-REQ-24 | No backup | The manifest in the release APK | `allowBackup` is false and `dataExtractionRules` is set; the rules exclude every domain of the app from `cloud-backup` and from `device-transfer` | The attribute is missing: the step fails |
| E04-REQ-25 | Build line | The app built with `BUILD_NUMBER=123`; built with none | "Build 123"; "Local build" (German: "Build 123", "Lokaler Build"); the line fits beside "Back" at 568 x 320 | A value that is no number counts as none |
| E04-REQ-22 | Update on a phone | Q installs a later run over an earlier one | No uninstall, stored values kept | Q's check at the end; not checked in CI |

</frozen-after-approval>

## Code Map

- `app/android/app/build.gradle.kts` -- `buildTypes.release` signs with the debug config; 2 TODO comments of the Flutter template on the app id and the signing.
- `app/android/.gitignore` -- ignores `**/*.jks` and `**/*.keystore`.
- `app/android/app/src/main/AndroidManifest.xml` -- `<application>` with no `allowBackup`.
- `.github/workflows/ci.yml` -- job `android`: `flutter build apk --release`, the permission check with `aapt2`, the upload. The header comment of the file describes each job.
- `app/lib/settings_screen.dart` -- the row with "Back" (`Align` at the right, comment "The place at the left of "Back" is for one more line").
- `app/lib/l10n/app_en.arb`, `app_de.arb`; `app/test/settings_screen_test.dart`, `app/test/layout_test.dart` (the settings screen at both sizes), `app/test/l10n_test.dart`.
- `docs/link-test.md` line 23 -- "If Android refuses, uninstall the old Tichu app first."
- `_bmad-output/initiative-tichu-app/deferred-work.md` -- the open entry on `allowBackup` and the player id.

## Tasks & Acceptance

**Execution:**
- [ ] `app/android/app/sideload.jks` (new), `app/android/.gitignore`, `app/android/app/build.gradle.kts` -- the key file (RSA 2048, valid 10,000 days, `CN=Tichu sideload`), the exception in the ignore file, the signing config of the release build -- E04-REQ-21.
- [ ] `app/android/app/src/main/AndroidManifest.xml`, `app/android/app/src/main/res/xml/data_extraction_rules.xml` (new) -- no backup -- E04-REQ-24.
- [ ] `app/lib/build_number.dart` (new), `app/lib/settings_screen.dart`, the 2 arb files, tests -- the build line, test first -- E04-REQ-25.
- [ ] `.github/workflows/ci.yml` -- the build number in the build command, and the checks of the certificate, the version code, the package and the backup flag -- E04-REQ-21 to 24.
- [ ] `docs/link-test.md`, `deferred-work.md` -- the install step, and the entry on the backup marked as resolved.

**Acceptance Criteria:**
- E04-REQ-21: the job `android` shall fail when the APK is signed with another certificate than that of `sideload.jks`.
- E04-REQ-22: the job `android` shall fail when the version code of the APK is not the run number.
- E04-REQ-25: the settings screen shall show the build number that the build passed in.
- Older tests and CI steps shall pass with no change of an expectation.

## Implementation Notes

## Plan Change Log

## Review Triage Log

## Design Notes

- The main session builds this story itself: it is small, and its proof is the CI run, which no subagent can start. The review is independent as for the other stories.
- The build number reaches Dart as `--dart-define=BUILD_NUMBER=<n>` and is read with `int.fromEnvironment`. `--build-number=<n>` sets the version code. Both come from `github.run_number` in one place of the workflow.
- The widget cannot change a compile-time value in a test, so the text is a function of an optional number and the screen takes the number as a parameter with the compile-time value as its default.
- The rules file excludes the domains `root`, `file`, `database`, `sharedpref` and `external` in both sections. The app stores shared preferences only; the other domains are closed so that a later file is not backed up by accident.
- `allowBackup="false"` alone closes Android 11 and older and the cloud backup; the rules close the transfer to a new phone on Android 12 and newer (Android docs, read 2026-12-24).

## Verification

**Commands:**
- `cd app && flutter gen-l10n && flutter analyze && flutter test` -- expected: no issues, all pass
- `dart format --output=none --set-exit-if-changed <touched files>` -- expected: exit 0
- `keytool -list -v -keystore app/android/app/sideload.jks -storepass <password>` -- expected: one entry, SHA-256 printed
- The CI run of the pull request: jobs packages, app, android green; the new steps print what they compared. The machine has no Android SDK: the Gradle change and the 4 checks run in CI only.

**Manual checks (if no CLI):**
- On a phone, by Q at the end: the line "Verify" of the story.

---
title: 'An update installs over the old app'
type: feature
ticket: '3'
created: '2026-12-24'
status: built
baseline_revision: 'ed834cd92417eedee39775a09f23d55633454ce3'
route: full
route_source: auto
risk: medium
review: quick
review_source: pinned
lenses_ran: [quick]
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
- [x] `app/android/app/sideload.jks` (new), `app/android/.gitignore`, `app/android/app/build.gradle.kts` -- the key file (RSA 2048, valid 10,000 days, `CN=Tichu sideload`), the exception in the ignore file, the signing config of the release build -- E04-REQ-21.
- [x] `app/android/app/src/main/AndroidManifest.xml`, `app/android/app/src/main/res/xml/data_extraction_rules.xml` (new) -- no backup -- E04-REQ-24.
- [x] `app/lib/build_number.dart` (new), `app/lib/settings_screen.dart`, the 2 arb files, tests -- the build line, test first -- E04-REQ-25.
- [x] `.github/workflows/ci.yml` -- the build number in the build command, and the checks of the certificate, the version code, the package and the backup flag -- E04-REQ-21 to 24.
- [x] `docs/link-test.md`, `deferred-work.md` -- the install step, and the entry on the backup marked as resolved.

**Acceptance Criteria:**
- E04-REQ-21: the job `android` shall fail when the APK is signed with another certificate than that of `sideload.jks`.
- E04-REQ-22: the job `android` shall fail when the version code of the APK is not the run number.
- E04-REQ-25: the settings screen shall show the build number that the build passed in.
- Older tests and CI steps shall pass with no change of an expectation.

## Implementation Notes

Built by the main session, 2026-12-24.

- The key: `app/android/app/sideload.jks`, made with `keytool -genkeypair` (PKCS12, alias `sideload`, RSA 2048, valid 10,000 days until 2054-05-11, owner `CN=Tichu sideload`). SHA-256 of its certificate: `87a398ee69837292b088454b5db3dd75692a73a2c9698cd2e0d3da32d742004c`. The password `tichu-sideload` stands in `build.gradle.kts` and in the CI step. `app/android/.gitignore` has one exception for the file.
- The 2 TODO comments of the Flutter template in `build.gradle.kts` are replaced by comments on Q's 2 decisions.
- The build line: `app/lib/build_number.dart` (`ciBuildNumber`, `buildText`); `SettingsScreen` takes `buildNumber` with the compile-time value as its default. Texts `settingsBuild` ("Build {number}" in both languages: the word is used in German too) and `settingsLocalBuild`. The test of `l10n_test.dart` that wants German to differ from English names `settingsBuild` as a third text that is the same on purpose.
- The line has the smallest text size of the design, on the wood, at the left of "Back". The layout test of the settings screen now wants the build line on the screen and left of "Back", in place of the check that the room is free.
- CI: one step with 4 checks after the permission check. The format of the lines of `apksigner verify --print-certs` and of `aapt2 dump xmltree` is from memory, not from a run on this machine (no Android SDK): the first CI run of the pull request is the test of the step itself.
- Tests seen failing first: the 3 tests of the group "E04-REQ-25" (compile error: no parameter `buildNumber`). The `l10n_test.dart` case failed with the new texts before its list of same texts was extended. The changed layout check passed at once.
- Not done here and not possible in CI: the update on a phone (row 6 of the matrix), which is Q's check.

## Plan Change Log

- 2026-12-24, after the review (row 2): the acceptance line "Older tests and CI steps shall pass with no change of an expectation" meets the frozen row of E04-REQ-25, which wants "Build 123" in German too. An older test of `l10n_test.dart` wants every text of the settings to differ between the 2 languages, but for the names of the 2 languages. Its list of texts that are the same on purpose has one more entry, `settingsBuild`. Kept: every other text of the settings must still differ.
- 2026-12-24, after the review (row 6): the CI step compares the certificate of the APK with a fingerprint that is written in the workflow, not with the key file of the same checkout. The Verification table of the story said "equals that of the key file (`keytool`)"; the fingerprint in the workflow is that of the key file, checked with `keytool` on this machine.

## Review Triage Log

Pass 1, 2026-12-24, lens `quick`: 8 findings. high 0, medium 1, low 6, maybe-false 1. Routes: 6 patch, 2 reject.

| # | Finding | Verdict | Route | Evidence |
|---|---------|---------|-------|----------|
| 1 | The rules file does not exclude the 4 `device_` domains, though its comment says that every other domain is closed | low | patch | True by the syntax of the Android docs. No stored value was open: the app uses the domain `sharedpref`. The file now excludes all 9 domains in both sections. |
| 2 | An older test of `l10n_test.dart` changed, against the acceptance line on older tests | low | patch | True, and needed by the frozen row of E04-REQ-25. The record is corrected: Plan Change Log entry 1. No loopback: the German word is "Build" too. |
| 3 | The layout test lost the older check that "Back" stands in the right half | low | patch | True. The check is back, beside the new one. |
| 4 | The new layout check holds by construction, and "Build N" is laid out at 800 x 360 only | low | patch | True. New test: "Build 1234567" at 568 x 320 with a large phone font, in both languages, on one line and inside its row. It passed at once: the line is short. |
| 5 | Nothing checks that the build number reaches the screen of a CI build: the name `BUILD_NUMBER` stands in the workflow and in `build_number.dart` | low | reject | True. A wrong name shows "Local build" on every CI build and breaks nothing else. Q's check of the story reads the build number on the phone. A guard would need a test run with the define in the job `android`. |
| 6 | The certificate check compares the APK with the key file of the same checkout, so a commit that swaps the key file passes and ends every update | medium | patch | True. The step now compares with the fingerprint `87a398ee…2004c` written in the workflow; `keytool` and the password are gone from the step. Plan Change Log entry 2. |
| 7 | The acceptance lines "the job shall fail when…" are unproven: the Gradle change and the 4 checks have run nowhere | maybe-false | reject | The reviewer found no fault by reading. The CI run of the pull request shows the passing direction, and the step prints what it compared; the result is written under this table. The failing direction is shown by reading only: each check is one string compare or one `grep -q`. |
| 8 | `docs/link-test.md` names 2 cases in which Android refuses and leaves out a debug build and a release build from a development machine | low | patch | True. The step names the 2 causes (another key, a higher build number) with these cases. |

Checks by the main session, 2026-12-24: full `flutter test` in `app` 958 pass before the review patches; after them `flutter analyze` no issues, `settings_screen_test.dart` and `l10n_test.dart` 31 pass, the layout tests of the settings screen 6 pass; format check on the 5 touched Dart files clean; the workflow file and the 2 XML files parse. The Gradle change and the CI step have run on no machine before the pull request: the CI run of the pull request is their test. No phone has run the story.

CI of the pull request, 2026-12-24 (run 51619201812 on commit 65e82db):

- Attempt 1: the job `android` failed before Gradle read the build file of the app. Maven Central answered "429 Too Many Requests" when Gradle resolved the Flutter plugin loader. Not a fault of the change; the job was started again one time.
- Attempt 2: the build passed, and `apksigner` printed `V2 Signer: certificate SHA-256 digest: 87a398ee…2004c`, the fingerprint of the key file. The new step failed all the same: its pattern wanted the line form `Signer #1 certificate SHA-256 digest:`, which this version of `apksigner` does not print for this APK. The step found no digest and failed, as it must on empty input. This answers row 7 for the first check, in the failing direction.
- Fix: the step takes the digest from every line of a signer, in both line forms, and wants exactly the one fingerprint; 2 different digests never equal it. The pattern is tried on this machine against the lines of attempt 2, against 2 signers and against no line. The separate check for a second signer is gone.

## Design Notes

- The main session builds this story itself: it is small, and its proof is the CI run, which no subagent can start. The review is independent as for the other stories.
- The build number reaches Dart as `--dart-define=BUILD_NUMBER=<n>` and is read with `int.fromEnvironment`. `--build-number=<n>` sets the version code. Both come from `github.run_number` in one place of the workflow.
- The widget cannot change a compile-time value in a test, so the text is a function of an optional number and the screen takes the number as a parameter with the compile-time value as its default.
- The rules file excludes all 9 domains of the syntax in both sections (5 at first, the 4 `device_` domains after the review). The app stores shared preferences only; the other domains are closed so that a later file is not backed up by accident.
- `allowBackup="false"` alone closes Android 11 and older and the cloud backup; the rules close the transfer to a new phone on Android 12 and newer (Android docs, read 2026-12-24).

## Verification

**Commands:**
- `cd app && flutter gen-l10n && flutter analyze && flutter test` -- expected: no issues, all pass
- `dart format --output=none --set-exit-if-changed <touched files>` -- expected: exit 0
- `keytool -list -v -keystore app/android/app/sideload.jks -storepass <password>` -- expected: one entry, SHA-256 printed
- The CI run of the pull request: jobs packages, app, android green; the new steps print what they compared. The machine has no Android SDK: the Gradle change and the 4 checks run in CI only.

**Manual checks (if no CLI):**
- On a phone, by Q at the end: the line "Verify" of the story.

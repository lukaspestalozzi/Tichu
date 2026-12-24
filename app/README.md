# tichu_app

The Tichu app for Android and iOS. It shows a match and passes the moves of the player to a game session of `tichu_table`. The rules live in `tichu_engine`.

- `lib/main.dart`: start, landscape only.
- `lib/home_screen.dart`: "New match".
- `lib/match/`: the match screen, its controller and the card faces.
- `lib/ble/`: the Bluetooth transport behind the `Link` interface of `tichu_table`. Only `universal_ble_ports.dart` calls the plugin `universal_ble`, and no test runs that file.
- `lib/link_test/`: the link test, a plain screen behind "Link test" on the home screen. `docs/link-test.md` says how to run the device tests with it.
- `lib/l10n/app_en.arb`, `app_de.arb`: every text of the app. `flutter gen-l10n` builds `app_localizations*.dart` from them; `flutter pub get` does the same.

Checks: `flutter analyze` and `flutter test` in this folder.

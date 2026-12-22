# tichu_app

The Tichu app for Android and iOS. It shows a match and passes the moves of the player to a game session of `tichu_table`. The rules live in `tichu_engine`.

- `lib/main.dart`: start, landscape only.
- `lib/home_screen.dart`: "New match".
- `lib/match/`: the match screen, its controller and the card faces.
- `lib/l10n/app_en.arb`, `app_de.arb`: every text of the app. `flutter gen-l10n` builds `app_localizations*.dart` from them; `flutter pub get` does the same.

Checks: `flutter analyze` and `flutter test` in this folder.

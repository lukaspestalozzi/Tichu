import 'package:material_ui/material_ui.dart';
import 'package:tichu_table/tichu_table.dart' show GameSession;

import 'home_screen.dart';
import 'l10n/app_localizations.dart';
import 'solo.dart';

/// Makes the game session of a new match.
typedef SessionFactory = GameSession Function();

/// The Tichu app: the home screen, and the match screen on top of it.
class TichuApp extends StatelessWidget {
  /// The app. A test passes its own [newSession] and a fixed [locale].
  const TichuApp({super.key, this.newSession = newSoloSession, this.locale});

  /// Called at each tap on "New match".
  final SessionFactory newSession;

  /// Null for the language of the phone.
  final Locale? locale;

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      debugShowCheckedModeBanner: false,
      onGenerateTitle: (context) => AppLocalizations.of(context).appTitle,
      locale: locale,
      // German for a phone set to German, English for every other phone
      // (E01-REQ-35). Only the first language of the phone counts: Flutter
      // itself would also take German from a later place in the list.
      localeListResolutionCallback: (locales, supported) =>
          locales != null &&
              locales.isNotEmpty &&
              locales.first.languageCode == 'de'
          ? const Locale('de')
          : const Locale('en'),
      localizationsDelegates: AppLocalizations.localizationsDelegates,
      supportedLocales: AppLocalizations.supportedLocales,
      theme: ThemeData(
        colorSchemeSeed: const Color(0xFF1B5E20),
        visualDensity: VisualDensity.compact,
      ),
      home: HomeScreen(newSession: newSession),
    );
  }
}

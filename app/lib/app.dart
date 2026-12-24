import 'package:material_ui/material_ui.dart';
import 'package:tichu_table/tichu_table.dart' show GameSession, TableSnapshot;

import 'app_log.dart';
import 'ble/bluetooth_parts.dart';
import 'bot_levels.dart';
import 'home_screen.dart';
import 'l10n/app_localizations.dart';
import 'link_test/link_test_screen.dart';
import 'look.dart';
import 'saved_match.dart';
import 'settings.dart';
import 'solo.dart';
import 'storage.dart';
import 'table/tables_screen.dart';

/// Gets each table snapshot of a solo match: the place where the app saves
/// the match.
typedef SnapshotSink = void Function(TableSnapshot snapshot);

/// Makes the game session of a new match. [match] holds what the player
/// chose on the level screen: the bot level of each bot seat and the
/// target points. The session passes each table snapshot to [onSnapshot].
typedef SessionFactory = GameSession Function(
  NewMatch match,
  SnapshotSink onSnapshot,
);

/// Makes the game session that goes on from [snapshot], the saved match.
/// The session passes each table snapshot to [onSnapshot].
typedef ResumeFactory = GameSession Function(
  TableSnapshot snapshot,
  SnapshotSink onSnapshot,
);

/// The Tichu app: the home screen, and on top of it the level screen of a
/// new match and the match screen.
///
/// The app owns the store of the saved match and the store of the settings.
/// It shows the language of the settings (E04-REQ-12).
/// It reads both at its start. The home screen offers "Continue" when the
/// saved match is read, and it opens no screen with settings before they are
/// read.
class TichuApp extends StatefulWidget {
  /// The app. A test passes its own [newSession] and [resumeSession], a
  /// [storage] in memory, a fixed [locale] and its own [botLevels].
  /// `main.dart` passes [bluetooth].
  const TichuApp({
    super.key,
    this.newSession = newSoloSession,
    this.resumeSession = resumeSoloSession,
    this.storage = const SharedPreferencesStorage(),
    this.locale,
    this.botLevels = appBotLevels,
    this.bluetooth,
  });

  /// The radio and the wake lock of the phone, for the Bluetooth table of
  /// the players and for the link test (E03-REQ-35). Null for an app with
  /// no Bluetooth: the home screen then has no entry for either.
  final BluetoothParts? bluetooth;

  /// Called at each start of a new match, with the bot levels that the
  /// player chose on the level screen.
  final SessionFactory newSession;

  /// The bot levels that the level screen offers.
  final List<BotLevel> botLevels;

  /// Called at each tap on "Continue".
  final ResumeFactory resumeSession;

  /// Where the app keeps the saved match, the settings, the player of this
  /// phone and the record for the rejoin offer.
  final AppStorage storage;

  /// Stands for the language of the phone. Null for the one that the phone
  /// names.
  final Locale? locale;

  @override
  State<TichuApp> createState() => _TichuAppState();
}

class _TichuAppState extends State<TichuApp> {
  late SavedMatchStore _savedMatch;
  late SettingsStore _settings;

  @override
  void initState() {
    super.initState();
    _openStores();
  }

  void _openStores() {
    _savedMatch = SavedMatchStore(widget.storage, log: appLog.add);
    _settings = SettingsStore(
      widget.storage,
      levels: widget.botLevels,
      log: appLog.add,
    );
  }

  @override
  void didUpdateWidget(TichuApp oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (!identical(widget.storage, oldWidget.storage)) {
      _savedMatch.dispose();
      _settings.dispose();
      _openStores();
    }
  }

  @override
  void dispose() {
    _savedMatch.dispose();
    _settings.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) =>
      ListenableBuilder(listenable: _settings, builder: (_, _) => _app());

  Widget _app() {
    return MaterialApp(
      debugShowCheckedModeBanner: false,
      onGenerateTitle: (context) => AppLocalizations.of(context).appTitle,
      // The language that the player chose, else that of the phone
      // (E04-REQ-12, E04-REQ-13). It is that of the phone until the settings
      // are read, too.
      locale: switch (_settings.settings.language) {
        null => widget.locale,
        final language => Locale(language),
      },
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
      theme: woodTheme,
      home: HomeScreen(
        newSession: widget.newSession,
        resumeSession: widget.resumeSession,
        savedMatch: _savedMatch,
        settings: _settings,
        storage: widget.storage,
        botLevels: widget.botLevels,
        tables: switch (widget.bluetooth) {
          null => null,
          final parts => (context, levels, rejoin) => TablesScreen(
            parts: parts,
            storage: widget.storage,
            levels: levels,
            rejoin: rejoin,
            memoryHelper: _settings.settings.memoryHelper,
          ),
        },
        linkTest: switch (widget.bluetooth) {
          null => null,
          final parts => (context) => LinkTestScreen(
            parts: parts,
            storage: widget.storage,
          ),
        },
      ),
    );
  }
}

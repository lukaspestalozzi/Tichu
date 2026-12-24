import 'dart:convert';

import 'package:flutter/widgets.dart' show ChangeNotifier, immutable;

import 'bot_levels.dart';
import 'l10n/app_localizations.dart';
import 'solo.dart';
import 'storage.dart';

/// The 2 limits of a search level: the most deals and the most time for one
/// move.
typedef SearchLimits = ({int deals, Duration budget});

/// The settings of the app: the match choices of the last "Start match" on
/// "Who sits where?" (E04-REQ-01), the language and the switch of the memory
/// helper. An immutable value.
///
/// A bot level is held by its level number: the settings do not know which
/// levels the app offers.
@immutable
final class Settings {
  const Settings._({
    required this.language,
    required this.memoryHelper,
    required this.seatLevels,
    required this.limits,
    required this.targetPoints,
  });

  /// The first-start values (E04-REQ-03): the phone language, the memory
  /// helper on, "Rules" at each bot seat, the preset limits of the search
  /// levels and 1,000 target points.
  static final Settings firstStart = Settings._(
    language: null,
    memoryHelper: true,
    seatLevels: List.unmodifiable([
      for (final _ in botSeatPlaces) defaultBotLevel.level,
    ]),
    limits: const {},
    targetPoints: soloTargetPoints,
  );

  /// The schema version of the stored form.
  static const int schema = 1;

  /// Reads the JSON form of the settings. [offered] are the bot levels that
  /// the app offers.
  ///
  /// Throws a [FormatException] for another schema version, a missing key,
  /// a wrong type and a value that the menus do not offer. A level number at
  /// a seat can be any whole number, see [seatsFrom], and limits of a level
  /// that is not in [offered] with limits are passed over.
  factory Settings.fromJson(Object? json, List<BotLevel> offered) {
    if (json is! Map<String, Object?>) {
      throw const FormatException('no JSON object');
    }
    if (json['schema'] != schema) {
      throw FormatException('schema version ${json['schema']}');
    }
    final language = json['language'];
    if (!json.containsKey('language') ||
        language is! String? ||
        language != null &&
            !AppLocalizations.supportedLocales.any(
              (locale) => locale.languageCode == language,
            )) {
      throw FormatException('language $language');
    }
    final memoryHelper = json['memoryHelper'];
    if (memoryHelper is! bool) {
      throw FormatException('memory helper $memoryHelper');
    }
    final seatLevels = json['seatLevels'];
    if (seatLevels is! List<Object?> ||
        seatLevels.length != botSeatPlaces.length ||
        !seatLevels.every((level) => level is int)) {
      throw FormatException('seat levels $seatLevels');
    }
    final targetPoints = json['targetPoints'];
    if (targetPoints is! int || !targetPointsChoices.contains(targetPoints)) {
      throw FormatException('target points $targetPoints');
    }
    return Settings._(
      language: language,
      memoryHelper: memoryHelper,
      seatLevels: List.unmodifiable(seatLevels.cast<int>()),
      limits: _limitsFrom(json['limits'], offered),
      targetPoints: targetPoints,
    );
  }

  static Map<int, SearchLimits> _limitsFrom(
    Object? json,
    List<BotLevel> offered,
  ) {
    if (json is! Map<String, Object?>) throw FormatException('limits $json');
    final limits = <int, SearchLimits>{};
    for (final MapEntry(key: number, value: stored) in json.entries) {
      final level = offered
          .where((level) => level.hasLimits && '${level.level}' == number)
          .firstOrNull;
      // A later build can offer fewer levels: see [seatsFrom].
      if (level == null) continue;
      final (deals, budget) = switch (stored) {
        {'deals': final int deals, 'budgetMs': final int budgetMs} => (
          deals,
          Duration(milliseconds: budgetMs),
        ),
        _ => throw FormatException('limits $stored'),
      };
      if (!searchDealsChoices.contains(deals) ||
          !searchBudgetChoices.contains(budget)) {
        throw FormatException('limits $stored');
      }
      limits[level.level] = (deals: deals, budget: budget);
    }
    return Map.unmodifiable(limits);
  }

  /// The JSON form of the settings.
  Map<String, Object?> toJson() => {
    'schema': schema,
    'language': language,
    'memoryHelper': memoryHelper,
    'seatLevels': seatLevels,
    'limits': {
      for (final MapEntry(key: level, value: limits) in limits.entries)
        '$level': {
          'deals': limits.deals,
          'budgetMs': limits.budget.inMilliseconds,
        },
    },
    'targetPoints': targetPoints,
  };

  /// The language code of the app, or null for the language of the phone.
  final String? language;

  /// True when the memory helper of the match screen is on.
  final bool memoryHelper;

  /// The level number of each bot seat, in the order of [botSeatPlaces].
  final List<int> seatLevels;

  /// The limits of the search levels by level number. A search level with
  /// no entry has its preset limits.
  final Map<int, SearchLimits> limits;

  /// The target points of a solo match.
  final int targetPoints;

  /// These settings with the match choices of "Who sits where?": the level
  /// of each bot seat in the order of [botSeatPlaces], the levels that the
  /// screen offered with their limits, and the target points.
  Settings withMatchChoices({
    required List<BotLevel> seats,
    required List<BotLevel> offered,
    required int targetPoints,
  }) => Settings._(
    language: language,
    memoryHelper: memoryHelper,
    seatLevels: List.unmodifiable([for (final level in seats) level.level]),
    limits: Map.unmodifiable({
      for (final level in offered)
        if (level.hasLimits)
          level.level: (deals: level.deals!, budget: level.budget!),
    }),
    targetPoints: targetPoints,
  );

  /// These settings with another language: a language code of the app, or
  /// null for the language of the phone (E04-REQ-11).
  Settings withLanguage(String? language) => Settings._(
    language: language,
    memoryHelper: memoryHelper,
    seatLevels: seatLevels,
    limits: limits,
    targetPoints: targetPoints,
  );

  /// These settings with the memory helper [on] or off (E04-REQ-14).
  Settings withMemoryHelper({required bool on}) => Settings._(
    language: language,
    memoryHelper: on,
    seatLevels: seatLevels,
    limits: limits,
    targetPoints: targetPoints,
  );

  /// The levels of [offered] with the limits of these settings. A level
  /// whose limits are not changed is the same object as in [offered].
  List<BotLevel> levelsFrom(List<BotLevel> offered) => [
    for (final level in offered)
      switch (limits[level.level]) {
        final stored?
            when level.hasLimits &&
                stored != (deals: level.deals, budget: level.budget) =>
          level.withLimits(deals: stored.deals, budget: stored.budget),
        _ => level,
      },
  ];

  /// The level of each bot seat in the order of [botSeatPlaces], as an
  /// object of [levels]. A level number that is not in [levels] is "Rules"
  /// (E04-REQ-07): a later build can offer fewer levels.
  List<BotLevel> seatsFrom(List<BotLevel> levels) => [
    for (final number in seatLevels)
      levels.firstWhere(
        (level) => level.level == number,
        orElse: () => defaultBotLevel,
      ),
  ];
}

/// The settings of the app and their place in the storage.
///
/// The store reads the stored settings one time at its start and then keeps
/// them in memory. It tells its listeners when that read is done and at each
/// [save].
class SettingsStore extends ChangeNotifier {
  /// A store on [storage]. The read starts at once. [levels] are the bot
  /// levels that the app offers. The store writes its log lines to [log].
  SettingsStore(this.storage, {required this.levels, this._log}) {
    ready = _load();
  }

  /// How long the store waits for the answer of the storage at its start. A
  /// storage with no answer counts as one that failed: no screen waits for
  /// it for ever.
  static const Duration readLimit = Duration(seconds: 5);

  final AppStorage storage;
  final List<BotLevel> levels;
  final void Function(String line)? _log;

  /// Completes when the read at the start is done: [loaded] is then true.
  /// Never completes with an error.
  late final Future<void> ready;

  /// True when the read at the start is done, also when it failed.
  bool get loaded => _loaded;
  bool _loaded = false;

  /// The settings of the app. The first-start values before the store is
  /// [loaded] and when the storage has none.
  Settings get settings => _settings;
  Settings _settings = Settings.firstStart;

  /// True after the first [save]: the read at the start then changes
  /// nothing.
  bool _saved = false;

  bool _disposed = false;

  @override
  void dispose() {
    _disposed = true;
    super.dispose();
  }

  /// The storage can answer when the store is gone.
  void _tell() {
    if (!_disposed) notifyListeners();
  }

  /// Completes when the storage has got every change so far. Never
  /// completes with an error.
  Future<void> get written => _queue;

  /// The writes and deletes, one after the other: older settings never
  /// replace newer ones in the storage.
  Future<void> _queue = Future.value();

  /// Takes [settings] in place of the settings before and stores them. No
  /// caller waits for the storage: a storage that fails costs only the
  /// memory of the choice.
  void save(Settings settings) {
    _saved = true;
    _settings = settings;
    final text = jsonEncode(settings.toJson());
    _enqueue(() => storage.write(settingsKey, text));
    _tell();
  }

  /// Does [job] after the jobs before it. A storage that fails is no bug of
  /// the app: a log line says it, and the app goes on.
  void _enqueue(Future<void> Function() job) {
    _queue = _queue.then((_) => job()).catchError(_failed);
  }

  void _failed(Object error) =>
      _log?.call('settings: the storage failed: $error');

  Future<void> _load() async {
    String? text;
    try {
      text = await storage.read(settingsKey).timeout(readLimit);
    } catch (error) {
      _failed(error);
    }
    if (text != null && !_saved) {
      try {
        _settings = Settings.fromJson(jsonDecode(text), levels);
      } on FormatException catch (error) {
        _log?.call('settings: not readable, deleted: ${error.message}');
        _enqueue(() => storage.delete(settingsKey));
      }
    }
    _loaded = true;
    _tell();
  }
}

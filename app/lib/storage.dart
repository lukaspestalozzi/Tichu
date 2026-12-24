import 'package:shared_preferences/shared_preferences.dart';

/// The key of the saved solo match in the storage. The value is the JSON
/// text of a table snapshot (AD-8).
const String savedSoloMatchKey = 'solo_match';

/// The key of the settings in the storage: the match choices of the last
/// "Start match", the language and the switch of the memory helper
/// (E04-REQ-01). The value is JSON with a schema version, see
/// `settings.dart`.
const String settingsKey = 'settings';

/// The key of the player record in the storage: the player id and the
/// player name of this phone (E04-REQ-05). The value is JSON with a schema
/// version, see `player.dart`.
const String playerRecordKey = 'player';

/// The key of the record for the rejoin offer in the storage: the table
/// whose running match this phone has joined (E03-REQ-51). The value is
/// JSON with a schema version, see `table/rejoin.dart`.
const String tableRejoinKey = 'table_rejoin';

/// The storage service of the app: text values under keys, kept on the
/// phone. The rest of the app reads and writes stored values only here.
///
/// A stored value is input from outside the program: the code that reads a
/// value checks it and drops a value that it cannot read.
abstract interface class AppStorage {
  /// The value of [key], or null when the storage has none.
  Future<String?> read(String key);

  /// Stores [value] under [key] in place of the value before it. The
  /// future completes when the value is on the phone.
  Future<void> write(String key, String value);

  /// Removes the value of [key]. Does nothing when the storage has none.
  Future<void> delete(String key);
}

/// The storage of the app on a phone, on top of `shared_preferences`.
final class SharedPreferencesStorage implements AppStorage {
  const SharedPreferencesStorage();

  @override
  Future<String?> read(String key) async {
    final preferences = await SharedPreferences.getInstance();
    // A value of another type is not a value of this app. Its text goes to
    // the reader, which drops what it cannot read.
    return preferences.get(key)?.toString();
  }

  @override
  Future<void> write(String key, String value) async {
    final preferences = await SharedPreferences.getInstance();
    if (!await preferences.setString(key, value)) {
      throw StateError('the phone did not store the value of "$key"');
    }
  }

  @override
  Future<void> delete(String key) async {
    final preferences = await SharedPreferences.getInstance();
    if (!await preferences.remove(key)) {
      throw StateError('the phone did not remove the value of "$key"');
    }
  }
}

/// A storage in memory, for tests: the fake of [AppStorage].
final class MemoryStorage implements AppStorage {
  /// A storage that holds [values] at its start.
  MemoryStorage([Map<String, String> values = const {}]) : values = {...values};

  /// What the storage holds now.
  final Map<String, String> values;

  @override
  Future<String?> read(String key) async => values[key];

  @override
  Future<void> write(String key, String value) async => values[key] = value;

  @override
  Future<void> delete(String key) async => values.remove(key);
}

import 'dart:convert';
import 'dart:math';

import 'package:flutter/widgets.dart' show StringCharacters;

import 'storage.dart';

/// The player of this phone at a Bluetooth table: the player id that the
/// app makes one time, and the name that the player chose (E03-REQ-39).
/// The link test and the table of the players know the same player.
///
/// The 2 are one stored value, the player record: JSON with a schema version
/// (E04-REQ-05). A stored value is input from outside the program: each
/// function here checks what it reads.

/// The most characters of a player name. A character is what a player
/// sees as one: a letter with its accent, or one emoji.
const int playerNameLength = 16;

/// The schema version of the stored player record.
const int _schema = 1;

/// The player record: the player id and the player name, or null for a
/// player that has given no name.
typedef _Player = ({String id, String? name});

final RegExp _playerId = RegExp(r'^[0-9a-f]{16}$');

/// The player id of this phone: the stored one, or a new random one that
/// the app stores. A table host knows a player that comes back by it
/// (E03-REQ-22). A stored record that is not readable is replaced
/// (E04-REQ-08), with a line for [log].
///
/// With a storage that fails the player has an id until the next call, and
/// [log] gets a line: the player still gets to a table.
Future<String> playerId(
  AppStorage storage, {
  void Function(String line)? log,
}) async {
  final _Player? player;
  try {
    player = await _read(storage, log);
  } catch (error) {
    // The storage can hold a record: nothing is written over it.
    log?.call('$_failed$error');
    return _newId();
  }
  if (player != null) return player.id;
  final id = _newId();
  try {
    await _write(storage, (id: id, name: null));
  } catch (error) {
    log?.call('$_failed$error');
  }
  return id;
}

/// [name] as the name of a player: with no space around it, and with 1 to
/// [playerNameLength] characters. Null for a text that is no name.
String? checkedPlayerName(String? name) {
  if (name == null) return null;
  final trimmed = name.trim();
  final length = trimmed.characters.length;
  return length >= 1 && length <= playerNameLength ? trimmed : null;
}

/// The stored name of the player, or null when the app has none. A stored
/// value that is no name counts as none: the app asks again. So does a
/// storage that fails, with a line for [log].
Future<String?> readPlayerName(
  AppStorage storage, {
  void Function(String line)? log,
}) async {
  try {
    return (await _read(storage, log))?.name;
  } catch (error) {
    log?.call('$_failed$error');
    return null;
  }
}

/// Stores [name] as the name of the player and returns the stored name:
/// [name] with no space around it. The player id stays. Throws an
/// [ArgumentError], and stores nothing, for a text that is no name, see
/// [checkedPlayerName]. Throws the error of a storage that fails.
Future<String> storePlayerName(
  AppStorage storage,
  String name, {
  void Function(String line)? log,
}) async {
  final checked = checkedPlayerName(name);
  if (checked == null) {
    throw ArgumentError.value(
      name,
      'name',
      'must have 1 to $playerNameLength characters',
    );
  }
  final id = (await _read(storage, log))?.id ?? _newId();
  await _write(storage, (id: id, name: checked));
  return checked;
}

const String _failed = 'the player record: the storage failed: ';

/// The stored record, or null when the storage has none. A record that is
/// not readable is deleted, with a line for [log].
Future<_Player?> _read(
  AppStorage storage,
  void Function(String line)? log,
) async {
  final text = await storage.read(playerRecordKey);
  if (text == null) return null;
  final player = _decode(text);
  if (player == null) {
    log?.call('the player record is not readable: deleted');
    try {
      await storage.delete(playerRecordKey);
    } catch (error) {
      log?.call('$_failed$error');
    }
  }
  return player;
}

/// The record of [text], or null for a text that is no record of this schema
/// version. A name that is no name does not make the record unreadable: the
/// player keeps the id.
_Player? _decode(String text) {
  final Object? json;
  try {
    json = jsonDecode(text);
  } on FormatException {
    return null;
  }
  if (json is! Map<String, Object?> || json['schema'] != _schema) return null;
  final id = json['id'];
  if (id is! String || !_playerId.hasMatch(id)) return null;
  final name = json['name'];
  return (id: id, name: name is String ? checkedPlayerName(name) : null);
}

Future<void> _write(AppStorage storage, _Player player) => storage.write(
  playerRecordKey,
  jsonEncode({'schema': _schema, 'id': player.id, 'name': player.name}),
);

String _newId() {
  final random = Random.secure();
  return [for (var i = 0; i < 16; i++) random.nextInt(16).toRadixString(16)]
      .join();
}

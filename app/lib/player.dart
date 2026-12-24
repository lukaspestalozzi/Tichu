import 'dart:math';

import 'package:flutter/widgets.dart' show StringCharacters;

import 'storage.dart';

/// The player of this phone at a Bluetooth table: the player id that the
/// app makes one time, and the name that the player chose (E03-REQ-39).
/// The link test and the table of the players know the same player.
///
/// A stored value is input from outside the program: each function here
/// checks what it reads.

/// The most characters of a player name. A character is what a player
/// sees as one: a letter with its accent, or one emoji.
const int playerNameLength = 16;

final RegExp _playerId = RegExp(r'^[0-9a-f]{16}$');

/// The player id of this phone: the stored one, or a new random one that
/// the app stores. A table host knows a player that comes back by it
/// (E03-REQ-22). A stored value that is no player id is replaced.
Future<String> playerId(AppStorage storage) async {
  var id = await storage.read(playerIdKey);
  if (id == null || !_playerId.hasMatch(id)) {
    final random = Random.secure();
    id = [for (var i = 0; i < 16; i++) random.nextInt(16).toRadixString(16)]
        .join();
    await storage.write(playerIdKey, id);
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
/// value that is no name counts as none: the app asks again.
Future<String?> readPlayerName(AppStorage storage) async =>
    checkedPlayerName(await storage.read(playerNameKey));

/// Stores [name] as the name of the player and returns the stored name:
/// [name] with no space around it. Throws an [ArgumentError], and stores
/// nothing, for a text that is no name, see [checkedPlayerName].
Future<String> storePlayerName(AppStorage storage, String name) async {
  final checked = checkedPlayerName(name);
  if (checked == null) {
    throw ArgumentError.value(
      name,
      'name',
      'must have 1 to $playerNameLength characters',
    );
  }
  await storage.write(playerNameKey, checked);
  return checked;
}

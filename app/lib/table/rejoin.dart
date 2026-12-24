import 'dart:convert';

import '../ble/ble_ports.dart' show FoundTable;
import '../storage.dart';

/// The record for the rejoin offer (E03-REQ-51): the table whose running
/// match this phone has joined. A joiner stores it when it gets its game
/// session and deletes it when the match is over for the phone: at the
/// match result and at a table that is closed or lost. A record that is
/// still there at the next start of the app means that the phone left a
/// running match, and the home screen offers the way back.
///
/// The record holds no game state: a Bluetooth match is not saved.
final class RejoinRecord {
  const RejoinRecord({required this.deviceId, required this.name});

  /// The schema version of the stored form.
  static const int schema = 1;

  /// The Bluetooth id of the host phone, as the list of tables had it. The
  /// address of a phone can change.
  final String deviceId;

  /// The name of the table as the list had it: the first bytes of the name
  /// of its host player. Empty for a table with no name.
  final String name;

  /// True when [table], a table of the list, is the table of this record:
  /// it has the same Bluetooth id, or the same name when the name is not
  /// empty. 2 hosts nearby with the same name can lead to the wrong table;
  /// its host then seats the player as a new one or refuses.
  bool isTable(FoundTable table) =>
      table.deviceId == deviceId || (name.isNotEmpty && table.name == name);

  @override
  bool operator ==(Object other) =>
      other is RejoinRecord && other.deviceId == deviceId && other.name == name;

  @override
  int get hashCode => Object.hash(deviceId, name);

  @override
  String toString() => 'RejoinRecord($deviceId, "$name")';
}

/// The stored record, or null when the storage has none. A stored value is
/// input from outside the program: a value that is no record of this
/// schema version is deleted, with a line for [log] (AD-8).
Future<RejoinRecord?> readRejoin(
  AppStorage storage, {
  void Function(String line)? log,
}) async {
  final text = await storage.read(tableRejoinKey);
  if (text == null) return null;
  final record = _decode(text);
  if (record == null) {
    log?.call('the record for the rejoin offer is not readable: deleted');
    await storage.delete(tableRejoinKey);
  }
  return record;
}

/// Stores [record] in place of the record before it.
Future<void> storeRejoin(AppStorage storage, RejoinRecord record) =>
    storage.write(
      tableRejoinKey,
      jsonEncode({
        'schema': RejoinRecord.schema,
        'deviceId': record.deviceId,
        'name': record.name,
      }),
    );

/// Deletes the stored record. Does nothing when the storage has none.
Future<void> deleteRejoin(AppStorage storage) => storage.delete(tableRejoinKey);

RejoinRecord? _decode(String text) {
  final Object? json;
  try {
    json = jsonDecode(text);
  } on FormatException {
    return null;
  }
  if (json is! Map<String, Object?>) return null;
  final deviceId = json['deviceId'];
  final name = json['name'];
  if (json['schema'] != RejoinRecord.schema ||
      deviceId is! String ||
      deviceId.isEmpty ||
      name is! String) {
    return null;
  }
  return RejoinRecord(deviceId: deviceId, name: name);
}

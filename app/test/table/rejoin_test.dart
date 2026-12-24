import 'dart:convert';

import 'package:flutter_test/flutter_test.dart';
import 'package:tichu_app/storage.dart';
import 'package:tichu_app/table/rejoin.dart';

import '../support.dart' show playerText;

void main() {
  const record = RejoinRecord(deviceId: 'host-1', name: 'Berta');

  group('E03-REQ-51 the record for the rejoin offer', () {
    test('the stored value is JSON with a schema version, the Bluetooth id '
        'and the name of the table, and no game state', () async {
      final storage = MemoryStorage();

      await storeRejoin(storage, record);

      expect(storage.values.keys, [tableRejoinKey]);
      expect(tableRejoinKey, 'table_rejoin');
      expect(jsonDecode(storage.values[tableRejoinKey]!), {
        'schema': 1,
        'deviceId': 'host-1',
        'name': 'Berta',
      });
    });

    test('the app reads the stored record at its next start', () async {
      final storage = MemoryStorage();
      await storeRejoin(storage, record);
      final log = <String>[];

      final read = await readRejoin(storage, log: log.add);

      expect(read, record);
      expect(read!.deviceId, 'host-1');
      expect(read.name, 'Berta');
      expect(log, isEmpty);
      // Reading changes nothing.
      expect(storage.values, hasLength(1));
    });

    test('no stored record: none, and no log line', () async {
      final log = <String>[];
      expect(await readRejoin(MemoryStorage(), log: log.add), isNull);
      expect(log, isEmpty);
    });

    test('a table with no name in its advertisement has a record with an '
        'empty name', () async {
      final storage = MemoryStorage();
      await storeRejoin(
        storage,
        const RejoinRecord(deviceId: 'host-1', name: ''),
      );
      expect(
        await readRejoin(storage),
        const RejoinRecord(deviceId: 'host-1', name: ''),
      );
    });

    test('a new record takes the place of the old one', () async {
      final storage = MemoryStorage();
      await storeRejoin(storage, record);
      const other = RejoinRecord(deviceId: 'host-2', name: 'Carl');
      await storeRejoin(storage, other);
      expect(await readRejoin(storage), other);
    });

    test(
      'delete removes the record, and a second delete does nothing',
      () async {
        final storage = MemoryStorage();
        await storeRejoin(storage, record);

        await deleteRejoin(storage);
        await deleteRejoin(storage);

        expect(storage.values, isEmpty);
        expect(await readRejoin(storage), isNull);
      },
    );

    final unreadable = <String, String>{
      'no JSON': 'host-1, Berta',
      'an empty text': '',
      'JSON that is no object': '["host-1", "Berta"]',
      'another schema version': jsonEncode({
        'schema': 2,
        'deviceId': 'host-1',
        'name': 'Berta',
      }),
      'no schema version': jsonEncode({'deviceId': 'host-1', 'name': 'Berta'}),
      'a schema version that is a text': jsonEncode({
        'schema': '1',
        'deviceId': 'host-1',
        'name': 'Berta',
      }),
      'no Bluetooth id': jsonEncode({'schema': 1, 'name': 'Berta'}),
      'an empty Bluetooth id': jsonEncode({
        'schema': 1,
        'deviceId': '',
        'name': 'Berta',
      }),
      'a Bluetooth id that is a number': jsonEncode({
        'schema': 1,
        'deviceId': 7,
        'name': 'Berta',
      }),
      'no name': jsonEncode({'schema': 1, 'deviceId': 'host-1'}),
      'a name that is no text': jsonEncode({
        'schema': 1,
        'deviceId': 'host-1',
        'name': null,
      }),
    };
    unreadable.forEach((what, stored) {
      test('AD-8: a stored value with $what is no record: it is deleted, '
          'with a log line', () async {
        final player = playerText('aaaa000000000000', 'Anna');
        final storage = MemoryStorage({
          tableRejoinKey: stored,
          playerRecordKey: player,
        });
        final log = <String>[];

        expect(await readRejoin(storage, log: log.add), isNull);

        expect(storage.values, {playerRecordKey: player});
        expect(log, hasLength(1));
        expect(log.single, contains('rejoin'));
        // The next start has nothing to read and nothing to say.
        expect(await readRejoin(storage, log: log.add), isNull);
        expect(log, hasLength(1));
      });
    });

    test('the record knows its table in a list: by the Bluetooth id, or by '
        'the name when the name is not empty', () {
      expect(record.isTable((deviceId: 'host-1', name: 'Berta')), isTrue);
      // The address of a phone can change.
      expect(record.isTable((deviceId: 'host-9', name: 'Berta')), isTrue);
      // The name in the advertisement can be missing.
      expect(record.isTable((deviceId: 'host-1', name: '')), isTrue);
      expect(record.isTable((deviceId: 'host-9', name: 'Carl')), isFalse);
      expect(record.isTable((deviceId: 'host-9', name: '')), isFalse);
      const noName = RejoinRecord(deviceId: 'host-1', name: '');
      expect(noName.isTable((deviceId: 'host-1', name: 'Berta')), isTrue);
      expect(noName.isTable((deviceId: 'host-9', name: '')), isFalse);
    });
  });
}

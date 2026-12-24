import 'dart:convert';

import 'package:flutter_test/flutter_test.dart';
import 'package:tichu_app/player.dart';
import 'package:tichu_app/storage.dart';

import 'support.dart';

void main() {
  group('the player id', () {
    test('the app makes the player id one time and stores it', () async {
      final storage = MemoryStorage();
      final id = await playerId(storage);
      expect(id, matches(RegExp(r'^[0-9a-f]{16}$')));
      expect(storedPlayer(storage)?.id, id);
      // The next start of the app has the same player.
      expect(await playerId(storage), id);
      // Another phone has another one.
      expect(await playerId(MemoryStorage()), isNot(id));
    });

    test('a stored value that is no player id is replaced', () async {
      for (final stored in ['ab', '', 'ABCDEF0123456789', 'aaaa00000000000g']) {
        final storage = MemoryStorage({playerRecordKey: playerText(stored)});
        final id = await playerId(storage);
        expect(id, matches(RegExp(r'^[0-9a-f]{16}$')), reason: stored);
        expect(storedPlayer(storage)?.id, id);
      }
    });

    test('a stored player id stays', () async {
      final storage = MemoryStorage({
        playerRecordKey: playerText('aaaa000000000000'),
      });
      expect(await playerId(storage), 'aaaa000000000000');
    });
  });

  group('E03-REQ-39 the player name', () {
    test('a name has 1 to 16 characters after trimming', () {
      expect(checkedPlayerName('Anna'), 'Anna');
      expect(checkedPlayerName('  Anna \n'), 'Anna');
      expect(checkedPlayerName('A'), 'A');
      expect(checkedPlayerName('abcdefghijklmnop'), 'abcdefghijklmnop');
      expect(checkedPlayerName('  abcdefghijklmnop  '), 'abcdefghijklmnop');
      expect(checkedPlayerName('Anna Maria'), 'Anna Maria');
      expect(checkedPlayerName('abcdefghijklmnopq'), isNull);
      expect(checkedPlayerName(''), isNull);
      expect(checkedPlayerName('   '), isNull);
      expect(checkedPlayerName(null), isNull);
    });

    test('a character is what a player sees as one: 16 letters with '
        'accents and 16 emoji are names', () {
      final accents = 'é' * 16;
      expect(checkedPlayerName(accents), accents);
      final family = '👨‍👩‍👧' * 16;
      expect(checkedPlayerName(family), family);
      expect(checkedPlayerName('${family}a'), isNull);
    });

    test('no stored name: the app has none', () async {
      expect(await readPlayerName(MemoryStorage()), isNull);
    });

    test('the app stores the checked name and reads it at the next '
        'start', () async {
      final storage = MemoryStorage();
      expect(await storePlayerName(storage, '  Anna '), 'Anna');
      expect(storedPlayer(storage)?.name, 'Anna');
      expect(await readPlayerName(storage), 'Anna');
    });

    test('a name that is empty or too long is not stored', () async {
      final storage = MemoryStorage({
        playerRecordKey: playerText('aaaa000000000000', 'Anna'),
      });
      await expectLater(storePlayerName(storage, '   '), throwsArgumentError);
      await expectLater(
        storePlayerName(storage, 'abcdefghijklmnopq'),
        throwsArgumentError,
      );
      expect(storedPlayer(storage)?.name, 'Anna');
    });

    test('a stored name that is empty or too long counts as none', () async {
      for (final stored in ['', '   ', 'abcdefghijklmnopq']) {
        expect(
          await readPlayerName(
            MemoryStorage({
              playerRecordKey: playerText('aaaa000000000000', stored),
            }),
          ),
          isNull,
          reason: '"$stored"',
        );
      }
      // A stored name with spaces around it is read as its name.
      expect(
        await readPlayerName(
          MemoryStorage({
            playerRecordKey: playerText('aaaa000000000000', ' Ben '),
          }),
        ),
        'Ben',
      );
    });
  });

  group('E04-REQ-05, E04-REQ-08 the player record', () {
    test('the id and the name are one JSON value with a schema version, and '
        'a new name keeps the id', () async {
      final storage = MemoryStorage();
      final id = await playerId(storage);
      expect(jsonDecode(storage.values[playerRecordKey]!), {
        'schema': 1,
        'id': id,
        'name': null,
      });
      for (final name in ['Anna', 'Berta']) {
        await storePlayerName(storage, name);
        expect(jsonDecode(storage.values[playerRecordKey]!), {
          'schema': 1,
          'id': id,
          'name': name,
        });
      }
      expect(await playerId(storage), id);
      // No bare value of the builds before.
      expect(storage.values.keys, [playerRecordKey]);
    });

    test('a name with no record before it gets a new player id', () async {
      final storage = MemoryStorage();
      await storePlayerName(storage, 'Anna');
      final id = storedPlayer(storage)!.id;
      expect(id, matches(RegExp(r'^[0-9a-f]{16}$')));
      expect(await playerId(storage), id);
    });

    const id = 'aaaa000000000000';
    final unreadable = <String, String>{
      'no JSON': id,
      'JSON that is no object': '["$id", "Anna"]',
      'schema version 2': jsonEncode({'schema': 2, 'id': id, 'name': 'Anna'}),
      'no schema version': jsonEncode({'id': id, 'name': 'Anna'}),
      'an id that is no player id': playerText('ab', 'Anna'),
      'an id that is a number': jsonEncode({
        'schema': 1,
        'id': 7,
        'name': 'Anna',
      }),
      'no id': jsonEncode({'schema': 1, 'name': 'Anna'}),
    };
    unreadable.forEach((what, stored) {
      test('$what: the record is deleted with one log line, and the player '
          'has a new id and no name', () async {
        final storage = MemoryStorage({playerRecordKey: stored});
        final log = <String>[];
        expect(await readPlayerName(storage, log: log.add), isNull);
        expect(storage.values, isEmpty);
        expect(log, ['the player record is not readable: deleted']);

        storage.values[playerRecordKey] = stored;
        final fresh = await playerId(storage, log: log.add);
        expect(fresh, matches(RegExp(r'^[0-9a-f]{16}$')));
        expect(fresh, isNot(id));
        expect(storedPlayer(storage), (id: fresh, name: null));
        expect(log, hasLength(2));

        storage.values[playerRecordKey] = stored;
        await storePlayerName(storage, 'Berta', log: log.add);
        expect(storedPlayer(storage)!.name, 'Berta');
        expect(storedPlayer(storage)!.id, isNot(id));
        expect(log, hasLength(3));
      });
    });

    test('a name that is no name counts as none, and the id stays', () async {
      for (final name in ['', 'abcdefghijklmnopq', 7, null]) {
        final text = jsonEncode({'schema': 1, 'id': id, 'name': name});
        final storage = MemoryStorage({playerRecordKey: text});
        final log = <String>[];
        expect(await readPlayerName(storage, log: log.add), isNull);
        expect(await playerId(storage, log: log.add), id);
        expect(storage.values, {playerRecordKey: text});
        expect(log, isEmpty);
      }
    });
  });

  group('a storage that fails', () {
    test('a read that throws: a player id for now and no name, one log line '
        'each, and the stored record stays', () async {
      final storage = TestStorage({
        playerRecordKey: playerText('aaaa000000000000', 'Anna'),
      })..failing.add('read');
      final log = <String>[];
      expect(
        await playerId(storage, log: log.add),
        matches(RegExp(r'^[0-9a-f]{16}$')),
      );
      expect(log, hasLength(1));
      expect(log.single, startsWith('the player record: the storage failed: '));
      expect(await readPlayerName(storage, log: log.add), isNull);
      expect(log, hasLength(2));
      // A name does not replace a record that the app has not read.
      await expectLater(storePlayerName(storage, 'Berta'), throwsStateError);
      expect(storedPlayer(storage.inner), (
        id: 'aaaa000000000000',
        name: 'Anna',
      ));
    });

    test('a write that throws: a player id for now, one log line', () async {
      final storage = TestStorage()..failing.add('write');
      final log = <String>[];
      expect(
        await playerId(storage, log: log.add),
        matches(RegExp(r'^[0-9a-f]{16}$')),
      );
      expect(log, hasLength(1));
      expect(log.single, startsWith('the player record: the storage failed: '));
    });

    test('a delete that throws: one more log line, and a new record takes '
        'the place of the unreadable one', () async {
      final storage = TestStorage({playerRecordKey: 'garbage'})
        ..failing.add('delete');
      final log = <String>[];
      final id = await playerId(storage, log: log.add);
      expect(log, hasLength(2));
      expect(storedPlayer(storage.inner), (id: id, name: null));
    });
  });
}

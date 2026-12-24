import 'package:flutter_test/flutter_test.dart';
import 'package:tichu_app/player.dart';
import 'package:tichu_app/storage.dart';

void main() {
  group('the player id', () {
    test('the app makes the player id one time and stores it', () async {
      final storage = MemoryStorage();
      final id = await playerId(storage);
      expect(id, matches(RegExp(r'^[0-9a-f]{16}$')));
      expect(storage.values[playerIdKey], id);
      // The next start of the app has the same player.
      expect(await playerId(storage), id);
      // Another phone has another one.
      expect(await playerId(MemoryStorage()), isNot(id));
    });

    test('a stored value that is no player id is replaced', () async {
      for (final stored in ['ab', '', 'ABCDEF0123456789', 'aaaa00000000000g']) {
        final storage = MemoryStorage({playerIdKey: stored});
        final id = await playerId(storage);
        expect(id, matches(RegExp(r'^[0-9a-f]{16}$')), reason: stored);
        expect(storage.values[playerIdKey], id);
      }
    });

    test('a stored player id stays', () async {
      final storage = MemoryStorage({playerIdKey: 'aaaa000000000000'});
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
      expect(storage.values[playerNameKey], 'Anna');
      expect(await readPlayerName(storage), 'Anna');
      // The player id is another value.
      expect(storage.values.containsKey(playerIdKey), isFalse);
    });

    test('a name that is empty or too long is not stored', () async {
      final storage = MemoryStorage({playerNameKey: 'Anna'});
      await expectLater(storePlayerName(storage, '   '), throwsArgumentError);
      await expectLater(
        storePlayerName(storage, 'abcdefghijklmnopq'),
        throwsArgumentError,
      );
      expect(storage.values[playerNameKey], 'Anna');
    });

    test('a stored name that is empty or too long counts as none', () async {
      for (final stored in ['', '   ', 'abcdefghijklmnopq']) {
        expect(
          await readPlayerName(MemoryStorage({playerNameKey: stored})),
          isNull,
          reason: '"$stored"',
        );
      }
      // A stored name with spaces around it is read as its name.
      expect(
        await readPlayerName(MemoryStorage({playerNameKey: ' Ben '})),
        'Ben',
      );
    });
  });
}

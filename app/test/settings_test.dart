import 'dart:async';
import 'dart:convert';

import 'package:flutter_test/flutter_test.dart';
import 'package:tichu_app/bot_levels.dart';
import 'package:tichu_app/settings.dart';
import 'package:tichu_app/storage.dart';

import 'support.dart';

/// The levels of the app with 80 deals and 2 s for "Search".
final List<BotLevel> changedLevels = [
  randomBotLevel,
  rulesBotLevel,
  searchBotLevel.withLimits(deals: 80, budget: const Duration(seconds: 2)),
  searchStrongBotLevel,
  expertBotLevel,
];

/// The match choices of the story: "Search" with 80 deals and 2 s at the
/// left seat, "Random" at the partner, "Rules" at the right seat, and 500
/// target points.
Settings chosenIn(Settings settings) => settings.withMatchChoices(
  seats: [changedLevels[2], randomBotLevel, rulesBotLevel],
  offered: changedLevels,
  targetPoints: 500,
);

/// The stored form of [chosenIn] with the entries of [change] in place of
/// its own.
Map<String, Object?> storedForm([Map<String, Object?> change = const {}]) => {
  'schema': 1,
  'language': null,
  'memoryHelper': true,
  'seatLevels': [2, 0, 1],
  'limits': {
    '2': {'deals': 80, 'budgetMs': 2000},
    '3': {'deals': 200, 'budgetMs': 4000},
    '4': {'deals': 200, 'budgetMs': 2000},
  },
  'targetPoints': 500,
  ...change,
};

void main() {
  /// A store on [storage] that has read it, with its log lines in [log].
  Future<SettingsStore> storeOn(AppStorage storage, [List<String>? log]) async {
    final store = SettingsStore(
      storage,
      levels: appBotLevels,
      log: log?.add ?? (line) => fail('a log line: $line'),
    );
    await store.ready;
    return store;
  }

  test('E04-REQ-03: with an empty storage the settings are the first-start '
      'values, and nothing is stored', () async {
    final storage = MemoryStorage();
    final store = await storeOn(storage);
    expect(store.loaded, isTrue);
    final settings = store.settings;
    expect(settings.language, isNull);
    expect(settings.memoryHelper, isTrue);
    expect(settings.targetPoints, 1000);
    final levels = settings.levelsFrom(appBotLevels);
    expect(levels, appBotLevels);
    expect(settings.seatsFrom(levels), List.filled(3, rulesBotLevel));
    await store.written;
    expect(storage.values, isEmpty);
  });

  test('E04-REQ-01, E04-REQ-05: the store writes the settings as JSON with '
      'a schema version', () async {
    final storage = MemoryStorage();
    final store = await storeOn(storage);
    store.save(chosenIn(store.settings));
    await store.written;
    expect(storage.values.keys, [settingsKey]);
    expect(jsonDecode(storage.values[settingsKey]!), storedForm());
  });

  test('E04-REQ-09: other values for the language and for the switch keep '
      'every other setting, and a new store has them', () async {
    final storage = MemoryStorage();
    final store = await storeOn(storage);
    store.save(chosenIn(store.settings));
    store.save(store.settings.withLanguage('de'));
    store.save(store.settings.withMemoryHelper(on: false));
    await store.written;
    final changed = storedForm({'language': 'de', 'memoryHelper': false});
    expect(jsonDecode(storage.values[settingsKey]!), changed);
    final next = await storeOn(storage);
    expect(next.settings.toJson(), changed);
    // Back to the language of the phone, and on again.
    next.save(next.settings.withLanguage(null));
    next.save(next.settings.withMemoryHelper(on: true));
    await next.written;
    expect(jsonDecode(storage.values[settingsKey]!), storedForm());
  });

  test('E04-REQ-12: the store tells its listeners after the read at the '
      'start, also when it failed, and at each save before the storage '
      'answers', () async {
    for (final failing in [false, true]) {
      final storage = TestStorage({
        settingsKey: jsonEncode(storedForm({'language': 'de'})),
      });
      if (failing) storage.failing.add('read');
      final store = SettingsStore(storage, levels: appBotLevels);
      final heard = <(bool, String?)>[];
      store.addListener(
        () => heard.add((store.loaded, store.settings.language)),
      );
      await store.ready;
      expect(heard, [(true, failing ? null : 'de')]);
      storage.gates['write'] = Completer<void>();
      store.save(store.settings.withLanguage('en'));
      expect(heard.last, (true, 'en'));
      expect(heard, hasLength(2));
    }
  });

  test('a store that is disposed before the storage answers tells nobody, '
      'and nothing throws', () async {
    final storage = TestStorage();
    final gate = storage.gates['read'] = Completer<void>();
    final store = SettingsStore(storage, levels: appBotLevels)
      ..addListener(() => fail('a listener was called'));
    store.dispose();
    gate.complete();
    await store.ready;
    expect(store.loaded, isTrue);
  });

  test('E04-REQ-02: a new store on the same storage has the stored match '
      'choices', () async {
    final storage = MemoryStorage();
    final first = await storeOn(storage);
    first.save(chosenIn(first.settings));
    await first.written;

    final settings = (await storeOn(storage)).settings;
    expect(settings.toJson(), storedForm());
    final levels = settings.levelsFrom(appBotLevels);
    expect(
      [for (final level in levels) (level.level, level.deals, level.budget)],
      [
        (0, null, null),
        (1, null, null),
        (2, 80, const Duration(seconds: 2)),
        (3, 200, const Duration(seconds: 4)),
        (4, 200, const Duration(seconds: 2)),
      ],
    );
    // A level with its preset limits is the level of the app.
    expect(levels[3], searchStrongBotLevel);
    expect(levels[4], expertBotLevel);
    expect(settings.seatsFrom(levels), [levels[2], levels[0], levels[1]]);
    expect(settings.targetPoints, 500);
  });

  test('E04-REQ-07: a level number that the app does not offer is "Rules" '
      'at its seat, every other value stays, and nothing is deleted', () async {
    for (final unknown in [5, 99, -1]) {
      final text = jsonEncode(
        storedForm({
          'seatLevels': [2, unknown, 0],
        }),
      );
      final storage = MemoryStorage({settingsKey: text});
      final settings = (await storeOn(storage)).settings;
      final levels = settings.levelsFrom(appBotLevels);
      expect(settings.seatsFrom(levels), [
        levels[2],
        rulesBotLevel,
        randomBotLevel,
      ]);
      expect((levels[2].deals, settings.targetPoints), (80, 500));
      expect(storage.values, {settingsKey: text});
    }
  });

  test('E04-REQ-07: limits of a level that the app does not offer, or that '
      'has no limits, are passed over: every other value stays, and nothing '
      'is deleted', () async {
    final passedOver = <String, Object?>{
      '5': {'deals': 80, 'budgetMs': 2000},
      '1': {'deals': 80, 'budgetMs': 2000},
      'search': 80,
    };
    for (final MapEntry(key: number, value: limits) in passedOver.entries) {
      final text = jsonEncode(
        storedForm({
          'seatLevels': [2, 5, 0],
          'limits': {
            '2': {'deals': 80, 'budgetMs': 2000},
            number: limits,
          },
        }),
      );
      final storage = MemoryStorage({settingsKey: text});
      final settings = (await storeOn(storage)).settings;
      final levels = settings.levelsFrom(appBotLevels);
      expect(
        (levels[2].deals, levels[2].budget),
        (80, const Duration(seconds: 2)),
        reason: number,
      );
      expect(levels[3], searchStrongBotLevel, reason: number);
      expect(settings.seatsFrom(levels), [
        levels[2],
        rulesBotLevel,
        randomBotLevel,
      ], reason: number);
      expect(settings.targetPoints, 500, reason: number);
      expect(storage.values, {settingsKey: text}, reason: number);
    }
  });

  group('E04-REQ-06: unreadable settings', () {
    Map<String, Object?> without(String key) => storedForm()..remove(key);
    Map<String, Object?> withLimits(Object? limits) =>
        storedForm({'limits': limits});

    final unreadable = <String, String>{
      'no JSON': 'garbage',
      'an empty text': '',
      'JSON that is no object': '[1]',
      'JSON null': 'null',
      'schema version 2': jsonEncode(storedForm({'schema': 2})),
      'a schema version that is a text': jsonEncode(
        storedForm({'schema': '1'}),
      ),
      for (final key in storedForm().keys)
        'no key $key': jsonEncode(without(key)),
      'a language that is a number': jsonEncode(storedForm({'language': 1})),
      'a language that the app does not have': jsonEncode(
        storedForm({'language': 'fr'}),
      ),
      'a language that is an empty text': jsonEncode(
        storedForm({'language': ''}),
      ),
      'a switch that is a text': jsonEncode(
        storedForm({'memoryHelper': 'true'}),
      ),
      'a switch that is null': jsonEncode(storedForm({'memoryHelper': null})),
      'seat levels that are no list': jsonEncode(storedForm({'seatLevels': 1})),
      'the levels of 2 seats': jsonEncode(
        storedForm({
          'seatLevels': [1, 1],
        }),
      ),
      'the levels of 4 seats': jsonEncode(
        storedForm({
          'seatLevels': [1, 1, 1, 1],
        }),
      ),
      'a seat level that is a text': jsonEncode(
        storedForm({
          'seatLevels': [1, '1', 1],
        }),
      ),
      'target points that the menu does not offer': jsonEncode(
        storedForm({'targetPoints': 750}),
      ),
      'target points that are no whole number': jsonEncode(
        storedForm({'targetPoints': 500.0}),
      ),
      'limits that are no object': jsonEncode(withLimits([80, 2000])),
      'limits of a level that are no object': jsonEncode(withLimits({'2': 80})),
      'a deal limit that the menu does not offer': jsonEncode(
        withLimits({
          '2': {'deals': 81, 'budgetMs': 2000},
        }),
      ),
      'no deal limit': jsonEncode(
        withLimits({
          '2': {'budgetMs': 2000},
        }),
      ),
      'a time limit that the menu does not offer': jsonEncode(
        withLimits({
          '2': {'deals': 80, 'budgetMs': 3000},
        }),
      ),
      'no time limit': jsonEncode(
        withLimits({
          '2': {'deals': 80},
        }),
      ),
    };
    unreadable.forEach((what, stored) {
      test('$what: deleted with one log line, the first-start values, and '
          'the next save stores settings again', () async {
        final storage = MemoryStorage({settingsKey: stored});
        final log = <String>[];
        final store = await storeOn(storage, log);
        await store.written;
        expect(store.loaded, isTrue);
        expect(store.settings, same(Settings.firstStart));
        expect(storage.values, isEmpty);
        expect(log, hasLength(1));
        expect(log.single, startsWith('settings: not readable, deleted: '));

        store.save(chosenIn(store.settings));
        await store.written;
        expect(jsonDecode(storage.values[settingsKey]!), storedForm());
        expect(log, hasLength(1));
      });
    });
  });

  group('a storage that fails or is slow', () {
    test('a delete that throws: one more log line', () async {
      final storage = TestStorage({settingsKey: 'garbage'})
        ..failing.add('delete');
      final log = <String>[];
      final store = await storeOn(storage, log);
      await store.written;
      expect(store.settings, same(Settings.firstStart));
      expect(log, hasLength(2));
      expect(log.last, startsWith('settings: the storage failed: '));
    });

    test('a read that throws: the first-start values, one log line, and '
        'nothing is deleted', () async {
      final storage = TestStorage({settingsKey: jsonEncode(storedForm())})
        ..failing.add('read');
      final log = <String>[];
      final store = await storeOn(storage, log);
      expect(store.loaded, isTrue);
      expect(store.settings, same(Settings.firstStart));
      expect(log, hasLength(1));
      expect(log.single, startsWith('settings: the storage failed: '));
      expect(storage.calls, ['read']);
    });

    testWidgets('a storage that does not answer the read: after 5 s the store '
        'goes on with the first-start values and one log line, and a late '
        'answer changes nothing', (tester) async {
      final gate = Completer<void>();
      final storage = TestStorage({settingsKey: jsonEncode(storedForm())})
        ..gates['read'] = gate;
      final log = <String>[];
      final store = SettingsStore(storage, levels: appBotLevels, log: log.add);
      await tester.pump(const Duration(milliseconds: 4900));
      expect(store.loaded, isFalse);
      expect(log, isEmpty);
      await tester.pump(const Duration(milliseconds: 100));
      expect(store.loaded, isTrue);
      expect(log, hasLength(1));
      gate.complete();
      await tester.pump();
      expect(store.settings, same(Settings.firstStart));
      expect(log, hasLength(1));
    });

    test('a write that throws: one log line, the settings stay for this run '
        'of the app, and the next save reaches the storage', () async {
      final storage = TestStorage()..failing.add('write');
      final log = <String>[];
      final store = await storeOn(storage, log);
      store.save(chosenIn(store.settings));
      await store.written;
      expect(store.settings.toJson(), storedForm());
      expect(log, hasLength(1));
      expect(log.single, startsWith('settings: the storage failed: '));

      storage.failing.clear();
      store.save(store.settings);
      await store.written;
      expect(storage.inner.values.keys, [settingsKey]);
      expect(log, hasLength(1));
    });

    test('the writes go to the storage one after the other', () async {
      final gate = Completer<void>();
      final storage = TestStorage();
      final store = await storeOn(storage);
      storage.gates['write'] = gate;
      store
        ..save(chosenIn(store.settings))
        ..save(
          store.settings.withMatchChoices(
            seats: List.filled(3, randomBotLevel),
            offered: appBotLevels,
            targetPoints: 250,
          ),
        );
      await pumpEventQueue();
      expect(storage.calls, ['read', 'write']);
      gate.complete();
      await store.written;
      expect(storage.calls, ['read', 'write', 'write']);
      final stored = jsonDecode(storage.inner.values[settingsKey]!) as Map;
      expect(stored['targetPoints'], 250);
    });

    for (final stored in [jsonEncode(storedForm()), 'garbage']) {
      test('a save before the end of the read at the start wins over the '
          'stored value "$stored"', () async {
        final gate = Completer<void>();
        final storage = TestStorage({settingsKey: stored})
          ..gates['read'] = gate;
        final log = <String>[];
        final store = SettingsStore(
          storage,
          levels: appBotLevels,
          log: log.add,
        );
        store.save(
          store.settings.withMatchChoices(
            seats: List.filled(3, randomBotLevel),
            offered: appBotLevels,
            targetPoints: 250,
          ),
        );
        gate.complete();
        await store.ready;
        await store.written;
        expect(store.settings.targetPoints, 250);
        final now = jsonDecode(storage.inner.values[settingsKey]!) as Map;
        expect(now['targetPoints'], 250);
        expect(log, isEmpty);
      });
    }
  });
}

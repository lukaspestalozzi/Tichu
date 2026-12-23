import 'dart:convert';

import 'package:test/test.dart';
import 'package:tichu_bots/tichu_bots.dart';
import 'package:tichu_engine/tichu_engine.dart';
import 'package:tichu_table/tichu_table.dart';

import 'helpers.dart';

Matcher get throwsFormat => throwsA(isA<FormatException>());

/// Every snapshot of a short match of 4 random bots.
Future<List<TableSnapshot>> botMatch(int seed) async {
  final snapshots = <TableSnapshot>[];
  final report = await runMatch(
    setup: shortMatch(seed),
    drivers: randomDrivers(seed),
    onSnapshot: snapshots.add,
  );
  expect(report.finished, isTrue, reason: 'seed $seed');
  return snapshots;
}

/// Every snapshot of a short match of a human with a name and 3 random
/// bots.
Future<List<TableSnapshot>> humanMatch(int seed) async {
  final snapshots = <TableSnapshot>[];
  final report = await runMatch(
    setup: shortMatch(seed),
    drivers: [
      ScriptedHuman('Q "the" Tester ♠'),
      for (var seat = 1; seat < seatCount; seat++)
        BotDriver.fromSpec(randomSpec(seed, seat)),
    ],
    onSnapshot: snapshots.add,
  );
  expect(report.finished, isTrue, reason: 'seed $seed');
  return snapshots;
}

void main() {
  group('AD-8 JSON form of a table snapshot', () {
    test('the snapshots of random matches come back equal from their JSON '
        'text, in every phase', () async {
      final phases = <Phase, int>{};
      var withTricks = 0;
      var dragonTricksGiven = 0;
      var count = 0;
      var longest = 0;
      for (var seed = 0; seed < 8; seed++) {
        final snapshots = [
          ...await botMatch(seed),
          if (seed < 3) ...await humanMatch(100 + seed),
        ];
        for (final snapshot in snapshots) {
          final text = jsonEncode(snapshot.toJson());
          final decoded = TableSnapshot.fromJson(jsonDecode(text));
          expect(decoded, snapshot, reason: 'seed $seed: $snapshot');
          expect(decoded.hashCode, snapshot.hashCode);
          expect(decoded.stateVersion, snapshot.stateVersion);
          expect(decoded.state.toString(), snapshot.state.toString());
          expect(decoded.holders, snapshot.holders);
          expect(decoded.state.tricks, snapshot.state.tricks);
          expect(jsonEncode(decoded.toJson()), text);
          count++;
          if (text.length > longest) longest = text.length;
          phases[snapshot.state.phase] =
              (phases[snapshot.state.phase] ?? 0) + 1;
          if (snapshot.state.tricks.isNotEmpty) withTricks++;
          for (final trick in snapshot.state.tricks) {
            if (trick.takenBy != trick.wonBy) dragonTricksGiven++;
          }
        }
      }
      // The ticket asks for 100 random game states.
      expect(count, greaterThan(1000));
      for (final phase in Phase.values) {
        expect(phases[phase] ?? 0, greaterThan(0), reason: phase.name);
      }
      // E01-REQ-41: the finished tricks of the round travel in the game
      // state of the snapshot.
      expect(withTricks, greaterThan(500));
      expect(dragonTricksGiven, greaterThan(0));
      // The size of the longest snapshot, for E03 (spine: Assumptions).
      printOnFailure('longest snapshot: $longest characters');
      expect(longest, lessThan(5120));
    });

    test('a snapshot after a change of a seat holder comes back '
        'equal', () async {
      final snapshots = <TableSnapshot>[];
      final human = WaitingHuman();
      final table = Table(
        setup: shortMatch(4),
        drivers: [
          human,
          for (var seat = 1; seat < seatCount; seat++)
            BotDriver.fromSpec(randomSpec(4, seat)),
        ],
        onSnapshot: snapshots.add,
      );
      final done = table.run();
      await Future<void>.delayed(Duration.zero);
      // A bot takes the seat of the human.
      table.replaceDriver(0, BotDriver.fromSpec(randomSpec(4, 0)));
      await done;
      final changed = snapshots.firstWhere(
        (snapshot) => snapshot.holders[0] is BotHolder,
      );
      expect(changed.stateVersion, greaterThan(0));
      expect(TableSnapshot.fromJson(throughText(changed.toJson())), changed);
    });

    test('the form carries the schema version of the table and, in the game '
        'state, the schema version of the engine', () async {
      final snapshot = (await humanMatch(100))[30];
      final json = snapshot.toJson();
      expect(json.keys, ['schemaVersion', 'stateVersion', 'state', 'holders']);
      expect(json['schemaVersion'], tableSchemaVersion);
      expect(tableSchemaVersion, 2);
      expect(json['stateVersion'], 30);
      expect(json['state'], snapshot.state.toJson());
      expect((json['state']! as Map)['schemaVersion'], engineSchemaVersion);
      expect(json['holders'], [
        {'type': 'human', 'name': 'Q "the" Tester ♠'},
        for (var seat = 1; seat < seatCount; seat++)
          {
            'type': 'bot',
            'spec': {
              'botId': 'random',
              'level': 0,
              'seed': 400 + seat,
              'information': 'seatView',
            },
          },
      ]);
      // AD-5: the game state in the snapshot keeps the finished tricks of
      // the round.
      expect((json['state']! as Map).keys, contains('tricks'));
      // The map of `toJson` is itself a valid input of the decoder.
      expect(TableSnapshot.fromJson(json), snapshot);
    });

    test('an unknown schema version is a FormatException: of the table '
        'form and of the game state', () async {
      final json = (await botMatch(1))[40].toJson();
      expect(TableSnapshot.fromJson(throughText(json)), isA<TableSnapshot>());
      // No decoder reads the schema version before.
      for (final version in [0, 1, 3, 99, '2', null, 2.5, 2.0]) {
        expect(
          () => TableSnapshot.fromJson(
            throughText({...json, 'schemaVersion': version}),
          ),
          throwsFormat,
          reason: 'table form: $version',
        );
      }
      for (final version in [0, 1, 2, 4, 99, '3', null, 3.5, 3.0]) {
        expect(
          () => TableSnapshot.fromJson(
            throughText(replaced(json, ['state', 'schemaVersion'], version)),
          ),
          throwsFormat,
          reason: 'game state: $version',
        );
      }
      expect(
        () => TableSnapshot.fromJson(
          throughText({...json}..remove('schemaVersion')),
        ),
        throwsFormat,
      );
    });

    test('a saved match of the schema version before is unreadable: a '
        'FormatException, and no migration', () async {
      final snapshot = (await botMatch(1)).firstWhere(
        (snapshot) =>
            snapshot.state.tricks.length > 1 && snapshot.state.trick.isNotEmpty,
      );
      final json = snapshot.toJson();
      expect(TableSnapshot.fromJson(throughText(json)), snapshot);
      // The form that the table wrote before: version 1 of both forms, a
      // last move, and a game state with no finished tricks.
      final stateBefore = {
        ...json['state']! as Map<String, Object?>,
        'schemaVersion': 1,
      }..remove('tricks');
      final before = {
        'schemaVersion': 1,
        'stateVersion': json['stateVersion'],
        'state': stateBefore,
        'holders': json['holders'],
        'lastMove': {
          'seat': 2,
          'move': {'schemaVersion': 1, 'type': 'pass'},
        },
      };
      expect(() => TableSnapshot.fromJson(throughText(before)), throwsFormat);
      // Each of the 2 old versions alone is unreadable too.
      expect(
        () => TableSnapshot.fromJson(
          throughText({...before, 'schemaVersion': 2}),
        ),
        throwsFormat,
      );
      expect(
        () => TableSnapshot.fromJson(
          throughText({...before, 'state': json['state']}),
        ),
        throwsFormat,
      );
      // A field that the form no longer has does not make a snapshot of the
      // new version unreadable, and it does not come back.
      final extra = TableSnapshot.fromJson(
        throughText({...json, 'lastMove': null}),
      );
      expect(extra, snapshot);
      expect(extra.toJson().keys, isNot(contains('lastMove')));
    });

    test('malformed input is a FormatException', () async {
      final json = (await humanMatch(101))
          .firstWhere((snapshot) => snapshot.state.tricks.isNotEmpty)
          .toJson();
      final holders = json['holders']! as List<Object?>;
      final bad = <Object?>[
        null,
        'x',
        7,
        <Object?>[],
        <String, Object?>{},
        '{"schemaVersion":2}',
        for (final key in json.keys) {...json}..remove(key),
        for (final key in json.keys) {...json, key: 'x'},
        for (final key in json.keys) {...json, key: 1.5},
        {...json, 'stateVersion': -1},
        {...json, 'stateVersion': '3'},
        {...json, 'state': null},
        {...json, 'holders': holders.sublist(0, 3)},
        {
          ...json,
          'holders': [...holders, holders.last],
        },
        replaced(json, ['holders', 0, 'type'], 'ghost'),
        replaced(json, ['holders', 0, 'name'], 7),
        replaced(json, ['holders', 0, 'name'], null, remove: true),
        replaced(json, ['holders', 1, 'spec'], null),
        replaced(json, ['holders', 1, 'spec', 'seed'], 'x'),
        replaced(json, ['holders', 1, 'spec', 'information'], 'all'),
        replaced(json, ['holders', 1, 'spec', 'level'], -1),
        replaced(json, ['state', 'tricks', 0, 'takenBy'], 4),
        replaced(json, ['state', 'tricks', 0, 'plays'], <Object?>[]),
        replaced(json, ['state', 'tricks'], null, remove: true),
        replaced(json, ['state', 'hands', 0, 0], 56),
        replaced(json, ['state', 'turn'], 4),
      ];
      for (final value in bad) {
        expect(
          () => TableSnapshot.fromJson(throughText(value)),
          throwsFormat,
          reason: '$value',
        );
      }
    });

    test('a decoder throws nothing but a FormatException', () async {
      final snapshots = await humanMatch(102);
      final picked = <Phase, TableSnapshot>{};
      for (final snapshot in snapshots) {
        picked.putIfAbsent(snapshot.state.phase, () => snapshot);
        // In the phase `playing`: a snapshot with an open trick.
        if (snapshot.state.phase == Phase.playing &&
            snapshot.state.trick.length >
                picked[Phase.playing]!.state.trick.length) {
          picked[Phase.playing] = snapshot;
        }
      }
      var rejected = 0;
      for (final snapshot in picked.values) {
        rejected += sweep(snapshot.toJson(), TableSnapshot.fromJson);
      }
      expect(rejected, greaterThan(1000));
    });
  });

  group('AD-8 JSON form of a seat holder', () {
    test('a holder comes back equal from its JSON text', () {
      for (final holder in const <SeatHolder>[
        HumanHolder(''),
        HumanHolder('Q'),
        BotHolder(BotSpec(botId: 'random', seed: 5)),
        BotHolder(BotSpec(botId: 'genius', seed: 9, level: 4)),
      ]) {
        final decoded = SeatHolder.fromJson(throughText(holder.toJson()));
        expect(decoded, holder);
        expect(decoded.runtimeType, holder.runtimeType);
      }
    });

    test('a waiting human and a stand-in bot: the form has the new field '
        'only when it is set, and the schema version stays 2', () {
      const spec = BotSpec(botId: 'random', seed: 5);
      const present = HumanHolder('Anna');
      const waiting = HumanHolder('Anna', waiting: true);
      const bot = BotHolder(spec);
      const standIn = BotHolder(spec, standInFor: 'Anna');
      expect(tableSchemaVersion, 2);
      expect(present.waiting, isFalse);
      expect(bot.standInFor, isNull);

      // A holder without the new field has the form of today.
      expect(present.toJson(), {'type': 'human', 'name': 'Anna'});
      expect(bot.toJson(), {'type': 'bot', 'spec': spec.toJson()});
      expect(waiting.toJson(), {
        'type': 'human',
        'name': 'Anna',
        'waiting': true,
      });
      expect(standIn.toJson(), {
        'type': 'bot',
        'spec': spec.toJson(),
        'standInFor': 'Anna',
      });
      for (final holder in const <SeatHolder>[
        waiting,
        standIn,
        BotHolder(spec, standInFor: ''),
      ]) {
        expect(SeatHolder.fromJson(throughText(holder.toJson())), holder);
      }
      expect(
        SeatHolder.fromJson({
          'type': 'human',
          'name': 'Anna',
          'waiting': false,
        }),
        present,
      );

      // Equality, hash and text tell the holders apart.
      expect(waiting, isNot(present));
      expect(waiting, const HumanHolder('Anna', waiting: true));
      expect(
        waiting.hashCode,
        const HumanHolder('Anna', waiting: true).hashCode,
      );
      expect(waiting.hashCode, isNot(present.hashCode));
      expect('$waiting', isNot('$present'));
      expect('$waiting', contains('waiting'));
      expect(standIn, isNot(bot));
      expect(standIn, isNot(const BotHolder(spec, standInFor: 'Ben')));
      expect(standIn, const BotHolder(spec, standInFor: 'Anna'));
      expect(
        standIn.hashCode,
        const BotHolder(spec, standInFor: 'Anna').hashCode,
      );
      expect(standIn.hashCode, isNot(bot.hashCode));
      expect('$standIn', isNot('$bot'));
      expect('$standIn', contains('Anna'));
      expect('$present', 'HumanHolder(Anna)');
      expect('$bot', 'BotHolder($spec)');
    });

    test('a waiting that is no boolean or a standInFor that is no text is '
        'a FormatException', () {
      const spec = BotSpec(botId: 'random', seed: 5);
      for (final value in <Object?>[null, 'true', 1, <Object?>[]]) {
        expect(
          () => SeatHolder.fromJson({
            'type': 'human',
            'name': 'Anna',
            'waiting': value,
          }),
          throwsFormat,
          reason: 'waiting: $value',
        );
      }
      for (final value in <Object?>[null, true, 7, <String, Object?>{}]) {
        expect(
          () => SeatHolder.fromJson({
            'type': 'bot',
            'spec': spec.toJson(),
            'standInFor': value,
          }),
          throwsFormat,
          reason: 'standInFor: $value',
        );
      }
    });

    test('the driver of a stand-in bot names the player in its holder', () {
      final spec = randomSpec(1, 2);
      expect(BotDriver(RandomBot(spec)).holder, BotHolder(spec));
      expect(
        BotDriver(RandomBot(spec), standInFor: 'Anna').holder,
        BotHolder(spec, standInFor: 'Anna'),
      );
    });
  });
}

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
      final lastMoves = <Type>{};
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
          expect(decoded.lastMove, snapshot.lastMove);
          expect(jsonEncode(decoded.toJson()), text);
          count++;
          if (text.length > longest) longest = text.length;
          phases[snapshot.state.phase] =
              (phases[snapshot.state.phase] ?? 0) + 1;
          final move = snapshot.lastMove?.move;
          if (move != null) lastMoves.add(move.runtimeType);
        }
      }
      // The ticket asks for 100 random game states.
      expect(count, greaterThan(1000));
      for (final phase in Phase.values) {
        expect(phases[phase] ?? 0, greaterThan(0), reason: phase.name);
      }
      expect(
        lastMoves,
        containsAll([
          GrandTichuDecision,
          ExchangeCards,
          PlayCards,
          Pass,
          StartNextRound,
        ]),
      );
      // The size of the longest snapshot, for E03 (spine: Assumptions).
      printOnFailure('longest snapshot: $longest characters');
      expect(longest, lessThan(4096));
    });

    test('a snapshot after a change of a seat holder, and a last move with '
        'hidden cards, come back equal', () async {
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
      // A bot takes the seat of the human: no last move in that snapshot.
      table.replaceDriver(0, BotDriver.fromSpec(randomSpec(4, 0)));
      await done;
      final changed = snapshots.firstWhere(
        (snapshot) => snapshot.holders[0] is BotHolder,
      );
      expect(changed.lastMove, isNull);
      expect(changed.stateVersion, greaterThan(0));
      expect(TableSnapshot.fromJson(throughText(changed.toJson())), changed);

      // The form that a joiner gets: the exchange cards of another seat
      // are not in it.
      final hidden = TableSnapshot(
        stateVersion: 12,
        state: snapshots[12].state,
        holders: snapshots[12].holders,
        lastMove: const SeatMove(2, null),
      );
      final decoded = TableSnapshot.fromJson(throughText(hidden.toJson()));
      expect(decoded, hidden);
      expect(decoded.lastMove, const SeatMove(2, null));
    });

    test('the form carries the schema version of the table and, in the game '
        'state, the schema version of the engine', () async {
      final snapshot = (await humanMatch(100))[30];
      final json = snapshot.toJson();
      expect(json.keys, [
        'schemaVersion',
        'stateVersion',
        'state',
        'holders',
        'lastMove',
      ]);
      expect(json['schemaVersion'], tableSchemaVersion);
      expect(tableSchemaVersion, 1);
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
      final last = snapshot.lastMove!;
      expect(json['lastMove'], {
        'seat': last.seat,
        'move': last.move!.toJson(),
      });
      // The map of `toJson` is itself a valid input of the decoder.
      expect(TableSnapshot.fromJson(json), snapshot);
    });

    test('an unknown schema version is a FormatException: of the table '
        'form, of the game state and of the last move', () async {
      final json = (await botMatch(1))[40].toJson();
      expect(TableSnapshot.fromJson(throughText(json)), isA<TableSnapshot>());
      for (final version in [0, 2, 99, '1', null, 1.5, 1.0]) {
        expect(
          () => TableSnapshot.fromJson(
            throughText({...json, 'schemaVersion': version}),
          ),
          throwsFormat,
          reason: 'table form: $version',
        );
        expect(
          () => TableSnapshot.fromJson(
            throughText(replaced(json, ['state', 'schemaVersion'], version)),
          ),
          throwsFormat,
          reason: 'game state: $version',
        );
        expect(
          () => TableSnapshot.fromJson(
            throughText(
              replaced(json, ['lastMove', 'move', 'schemaVersion'], version),
            ),
          ),
          throwsFormat,
          reason: 'last move: $version',
        );
      }
      expect(
        () => TableSnapshot.fromJson(
          throughText({...json}..remove('schemaVersion')),
        ),
        throwsFormat,
      );
    });

    test('malformed input is a FormatException', () async {
      final json = (await humanMatch(101))[40].toJson();
      final holders = json['holders']! as List<Object?>;
      final bad = <Object?>[
        null,
        'x',
        7,
        <Object?>[],
        <String, Object?>{},
        '{"schemaVersion":1}',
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
        replaced(json, ['lastMove', 'seat'], 4),
        replaced(json, ['lastMove', 'seat'], null, remove: true),
        replaced(json, ['lastMove', 'move'], null, remove: true),
        replaced(json, ['lastMove', 'move', 'type'], 'fold'),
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
  });
}

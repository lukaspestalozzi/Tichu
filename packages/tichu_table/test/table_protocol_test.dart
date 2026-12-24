import 'dart:convert';
import 'dart:typed_data';

import 'package:test/test.dart';
import 'package:tichu_bots/tichu_bots.dart';
import 'package:tichu_engine/tichu_engine.dart';
import 'package:tichu_table/tichu_table.dart';

import 'helpers.dart';

const anna = TablePlayer(id: 'p-anna', name: 'Anna');
const ben = TablePlayer(id: 'p-ben', name: 'Ben');

/// The bot of a seat that the host player chose: one with no limits and a
/// search bot with its 2 limits.
const rules = BotSpec(
  botId: HeuristicBot.id,
  level: HeuristicBot.level,
  seed: 5,
);
const search = BotSpec(
  botId: SearchBot.id,
  level: SearchBot.level,
  seed: 7,
  playouts: 40,
  budget: Duration(seconds: 1),
);

/// A snapshot from the middle of a simulated match: a game state with
/// tricks, calls and hands.
Future<TableSnapshot> someSnapshot() async {
  final snapshots = <TableSnapshot>[];
  await runMatch(
    setup: shortMatch(4),
    drivers: randomDrivers(4),
    maxRounds: 1,
    onSnapshot: snapshots.add,
  );
  return snapshots[snapshots.length ~/ 2];
}

/// The bytes of [json] as a message on the link.
Uint8List wire(Object? json) => utf8.encode(jsonEncode(json));

/// What a message says, as plain data.
Object? content(TableMessage message) => message.toJson();

void main() {
  late final TableSnapshot snapshot;
  late final List<TableMessage> messages;

  setUpAll(() async {
    snapshot = await someSnapshot();
    messages = [
      const Hello(playerId: 'p-anna', playerName: 'Anna'),
      const Hello(
        protocolVersion: 7,
        engineSchema: 8,
        tableSchema: 9,
        playerId: '',
        playerName: 'Zoë 🂡',
      ),
      for (final reason in RefuseReason.values) Refused(reason),
      SeatingMessage(Seating([anna, null, ben, null]), yourSeat: 2),
      SeatingMessage(Seating([anna, null, ben, null]), yourSeat: null),
      SeatingMessage(
        Seating([anna, null, ben, null]),
        yourSeat: 0,
        bots: const {1: rules, 3: search},
        targetPoints: 500,
      ),
      const TableEnded(),
      SnapshotMessage(snapshot),
      const Proposal(id: 0, stateVersion: 0, move: Pass()),
      Proposal(
        id: 12,
        stateVersion: 345,
        move: PlayCards([Card.mahJong], wish: 9),
      ),
      const Answer.accepted(3),
      const Answer.stale(4),
      for (final reason in RejectReason.values) Answer.rejected(5, reason),
    ];
  });

  group('table protocol', () {
    test('the protocol version is 1', () {
      expect(tableProtocolVersion, 1);
    });

    test('every message comes back from its bytes', () {
      for (final message in messages) {
        final back = TableMessage.fromBytes(message.toBytes());
        expect(back, message, reason: '$message');
        expect(back.runtimeType, message.runtimeType);
        expect(back.toBytes(), message.toBytes());
      }
    });

    test('the byte form is UTF-8 JSON with the protocol version and a '
        'type', () {
      for (final message in messages) {
        final json = jsonDecode(utf8.decode(message.toBytes()));
        expect(json, isA<Map<String, Object?>>(), reason: '$message');
        final map = json as Map<String, Object?>;
        expect(
          map['protocolVersion'],
          message is Hello ? message.protocolVersion : tableProtocolVersion,
        );
        expect(map['type'], isA<String>());
        expect(json, throughText(message.toJson()));
      }
    });

    test('a hello names the versions of this build when the caller gives '
        'none', () {
      const hello = Hello(playerId: 'p', playerName: 'n');
      expect(hello.protocolVersion, tableProtocolVersion);
      expect(hello.engineSchema, engineSchemaVersion);
      expect(hello.tableSchema, tableSchemaVersion);
      expect(hello.versionsMatch, isTrue);
      expect(hello.toJson(), {
        'protocolVersion': 1,
        'type': 'hello',
        'engineSchemaVersion': engineSchemaVersion,
        'tableSchemaVersion': tableSchemaVersion,
        'playerId': 'p',
        'playerName': 'n',
      });
      for (final other in const [
        Hello(
          protocolVersion: tableProtocolVersion + 1,
          playerId: 'p',
          playerName: 'n',
        ),
        Hello(
          engineSchema: engineSchemaVersion + 1,
          playerId: 'p',
          playerName: 'n',
        ),
        Hello(
          tableSchema: tableSchemaVersion - 1,
          playerId: 'p',
          playerName: 'n',
        ),
      ]) {
        expect(other.versionsMatch, isFalse, reason: '$other');
      }
    });

    test('AD-8: the snapshot in a message is the JSON form of the table '
        'snapshot, unchanged', () {
      final json = SnapshotMessage(snapshot).toJson();
      expect(json['snapshot'], snapshot.toJson());
      expect(snapshot.toJson()[schemaVersionKey], 2);
      final back = TableMessage.fromBytes(
        SnapshotMessage(snapshot).toBytes(),
      ) as SnapshotMessage;
      expect(back.snapshot, snapshot);
      expect(jsonEncode(back.snapshot.toJson()), jsonEncode(snapshot.toJson()));
    });

    test('the move in a proposal is the JSON form of the engine', () {
      final move = PlayCards([Card.mahJong], wish: 9);
      final json = Proposal(id: 1, stateVersion: 2, move: move).toJson();
      expect(json, {
        'protocolVersion': 1,
        'type': 'proposal',
        'id': 1,
        'stateVersion': 2,
        'move': move.toJson(),
      });
    });

    test('an answer is accepted, rejected with the reason of the engine, '
        'or stale', () {
      expect(const Answer.accepted(1).result, ProposalResult.accepted);
      expect(const Answer.accepted(1).reason, isNull);
      expect(const Answer.stale(1).result, ProposalResult.stale);
      expect(const Answer.stale(1).reason, isNull);
      const rejected = Answer.rejected(1, RejectReason.tooLow);
      expect(rejected.result, ProposalResult.rejected);
      expect(rejected.reason, RejectReason.tooLow);
      expect(rejected.toJson(), {
        'protocolVersion': 1,
        'type': 'answer',
        'proposalId': 1,
        'result': 'rejected',
        'reason': 'tooLow',
      });
    });
  });

  group('seating', () {
    test('a seating has 4 seats, each empty or a player', () {
      final seating = Seating([anna, null, ben, null]);
      expect(seating.seats, [anna, null, ben, null]);
      expect(seating[0], anna);
      expect(seating[1], isNull);
      expect(seating.emptySeats, [1, 3]);
      expect(Seating.empty.seats, [null, null, null, null]);
      expect(() => Seating([anna, null, ben]), throwsArgumentError);
      expect(() => seating.seats[0] = ben, throwsUnsupportedError);
    });

    test('withSeat and swapped give a new seating', () {
      final seating = Seating([anna, null, ben, null]);
      expect(seating.withSeat(1, ben).seats, [anna, ben, ben, null]);
      expect(seating.withSeat(0, null).seats, [null, null, ben, null]);
      expect(seating.swapped(0, 2).seats, [ben, null, anna, null]);
      expect(seating.swapped(0, 3).seats, [null, null, ben, anna]);
      expect(seating.swapped(1, 1), seating);
      expect(seating.seats, [anna, null, ben, null]);
      expect(() => seating.swapped(0, 4), throwsRangeError);
      expect(() => seating.withSeat(-1, null), throwsRangeError);
    });

    test('seatings with the same players in the same seats are equal', () {
      expect(
        Seating([anna, null, ben, null]),
        Seating([anna, null, ben, null]),
      );
      expect(
        Seating([anna, null, ben, null]).hashCode,
        Seating([anna, null, ben, null]).hashCode,
      );
      expect(
        Seating([anna, null, ben, null]),
        isNot(Seating([ben, null, anna, null])),
      );
      expect(anna, const TablePlayer(id: 'p-anna', name: 'Anna'));
      expect(anna, isNot(const TablePlayer(id: 'p-anna', name: 'Ben')));
    });

    test('a seating message tells the receiver its own seat, and that seat '
        'holds a player', () {
      final message = SeatingMessage(
        Seating([anna, null, ben, null]),
        yourSeat: 2,
      );
      expect(message.toJson(), {
        'protocolVersion': 1,
        'type': 'seating',
        'seats': [
          {'id': 'p-anna', 'name': 'Anna'},
          null,
          {'id': 'p-ben', 'name': 'Ben'},
          null,
        ],
        'yourSeat': 2,
      });
      expect(
        () =>
            TableMessage.fromBytes(wire({...message.toJson(), 'yourSeat': 1})),
        throwsFormatException,
      );
    });
  });

  group('story 2: a waiting player and the end of the table', () {
    test('E03-REQ-25: a seating message for a waiting player has no seat '
        'for the receiver', () {
      final seating = Seating([anna, null, ben, null]);
      final message = SeatingMessage(seating, yourSeat: null);
      expect(message.yourSeat, isNull);
      expect(message.toJson(), {
        'protocolVersion': 1,
        'type': 'seating',
        'seats': [
          {'id': 'p-anna', 'name': 'Anna'},
          null,
          {'id': 'p-ben', 'name': 'Ben'},
          null,
        ],
        'yourSeat': null,
      });
      final back = TableMessage.fromBytes(message.toBytes()) as SeatingMessage;
      expect(back, message);
      expect(back.yourSeat, isNull);
      expect(back, isNot(SeatingMessage(seating, yourSeat: 0)));
      expect(back.hashCode, message.hashCode);
      expect('$message', isNot('${SeatingMessage(seating, yourSeat: 0)}'));
    });

    test('a seating message with another type of yourSeat, or with none, '
        'is a FormatException', () {
      final json = SeatingMessage(
        Seating([anna, null, ben, null]),
        yourSeat: null,
      ).toJson();
      for (final value in <Object?>['2', 2.5, true, -1, 4, <Object?>[]]) {
        expect(
          () => TableMessage.fromBytes(wire({...json, 'yourSeat': value})),
          throwsFormatException,
          reason: '$value',
        );
      }
      expect(
        () => TableMessage.fromBytes(wire({...json}..remove('yourSeat'))),
        throwsFormatException,
      );
    });

    test('E03-REQ-26: the message "table ended" comes back from its '
        'bytes', () {
      const message = TableEnded();
      expect(message.toJson(), {'protocolVersion': 1, 'type': 'tableEnded'});
      final back = TableMessage.fromBytes(message.toBytes());
      expect(back, isA<TableEnded>());
      expect(back, message);
      expect(back.hashCode, message.hashCode);
      expect('$message', 'TableEnded()');
    });

    test('a refusal has no reason "matchRunning": a hello during a match '
        'is a rejoin, a waiting player or a full table', () {
      expect(
        [for (final reason in RefuseReason.values) reason.name],
        ['versionMismatch', 'tableFull'],
      );
      expect(
        () => TableMessage.fromBytes(
          wire({
            'protocolVersion': 1,
            'type': 'refused',
            'reason': 'matchRunning',
          }),
        ),
        throwsFormatException,
      );
    });
  });

  group('story 4: the bots and the target points of the open table', () {
    final seating = Seating([anna, null, ben, null]);

    test('a seating message with bots and target points has both in its '
        'JSON form and comes back equal', () {
      final message = SeatingMessage(
        seating,
        yourSeat: 2,
        bots: const {1: rules, 3: search},
        targetPoints: 500,
      );
      expect(message.bots, const {1: rules, 3: search});
      expect(message.targetPoints, 500);
      expect(message.toJson(), {
        'protocolVersion': 1,
        'type': 'seating',
        'seats': [
          {'id': 'p-anna', 'name': 'Anna'},
          null,
          {'id': 'p-ben', 'name': 'Ben'},
          null,
        ],
        'yourSeat': 2,
        'bots': [null, rules.toJson(), null, search.toJson()],
        'targetPoints': 500,
      });
      final back = TableMessage.fromBytes(message.toBytes()) as SeatingMessage;
      expect(back, message);
      expect(back.hashCode, message.hashCode);
      expect(back.bots, const {1: rules, 3: search});
      expect(back.bots[3]!.budget, const Duration(seconds: 1));
      expect(back.targetPoints, 500);
      expect(() => back.bots[1] = search, throwsUnsupportedError);
    });

    test('a seating message with neither has the bytes of before this '
        'story, and comes back with no bot and no target points', () {
      final message = SeatingMessage(seating, yourSeat: 2);
      expect(message.bots, isEmpty);
      expect(message.targetPoints, isNull);
      expect(
        utf8.decode(message.toBytes()),
        '{"protocolVersion":1,"type":"seating","seats":[{"id":"p-anna",'
        '"name":"Anna"},null,{"id":"p-ben","name":"Ben"},null],'
        '"yourSeat":2}',
      );
      final back = TableMessage.fromBytes(message.toBytes()) as SeatingMessage;
      expect(back, message);
      expect(back.bots, isEmpty);
      expect(back.targetPoints, isNull);
    });

    test('each of the 2 fields can come alone', () {
      final bots = SeatingMessage(seating, yourSeat: 0, bots: const {1: rules});
      expect(bots.toJson().containsKey('targetPoints'), isFalse);
      expect(TableMessage.fromBytes(bots.toBytes()), bots);
      final target = SeatingMessage(seating, yourSeat: 0, targetPoints: 250);
      expect(target.toJson().containsKey('bots'), isFalse);
      expect(TableMessage.fromBytes(target.toBytes()), target);
    });

    test('messages with other bots or other target points are not equal', () {
      final message = SeatingMessage(
        seating,
        yourSeat: 0,
        bots: const {1: rules},
        targetPoints: 500,
      );
      for (final other in [
        SeatingMessage(seating, yourSeat: 0, targetPoints: 500),
        SeatingMessage(
          seating,
          yourSeat: 0,
          bots: const {3: rules},
          targetPoints: 500,
        ),
        SeatingMessage(
          seating,
          yourSeat: 0,
          bots: const {1: search},
          targetPoints: 500,
        ),
        SeatingMessage(
          seating,
          yourSeat: 0,
          bots: const {1: rules},
          targetPoints: 1000,
        ),
        SeatingMessage(seating, yourSeat: 0, bots: const {1: rules}),
      ]) {
        expect(other, isNot(message));
        expect('$other', isNot('$message'));
      }
    });

    test('the parser refuses a bot at a held seat', () {
      final json = SeatingMessage(seating, yourSeat: 0).toJson();
      expect(
        () => TableMessage.fromBytes(
          wire({
            ...json,
            'bots': [rules.toJson(), null, null, null],
          }),
        ),
        throwsFormatException,
      );
      expect(
        () => TableMessage.fromBytes(
          wire({
            ...json,
            'bots': [null, rules.toJson(), search.toJson(), null],
          }),
        ),
        throwsFormatException,
      );
    });

    test('the parser refuses target points below 1 and of another type', () {
      final json = SeatingMessage(seating, yourSeat: 0).toJson();
      for (final value in <Object?>[0, -250, '500', 2.5, true, null]) {
        expect(
          () => TableMessage.fromBytes(wire({...json, 'targetPoints': value})),
          throwsFormatException,
          reason: '$value',
        );
      }
      final one = TableMessage.fromBytes(
        wire({...json, 'targetPoints': 1}),
      ) as SeatingMessage;
      expect(one.targetPoints, 1);
    });

    test('the parser refuses bots that are no list of 4 entries, each a bot '
        'specification or null', () {
      final json = SeatingMessage(seating, yourSeat: 0).toJson();
      for (final value in <Object?>[
        null,
        'none',
        <Object?>[],
        [null, rules.toJson(), null],
        [null, rules.toJson(), null, null, null],
        [null, 'rules', null, null],
        [
          null,
          {'botId': 'heuristic'},
          null,
          null,
        ],
        [
          null,
          {...rules.toJson(), 'level': -1},
          null,
          null,
        ],
      ]) {
        expect(
          () => TableMessage.fromBytes(wire({...json, 'bots': value})),
          throwsFormatException,
          reason: '$value',
        );
      }
      // 4 empty entries: no bot.
      final none = TableMessage.fromBytes(
        wire({
          ...json,
          'bots': [null, null, null, null],
        }),
      ) as SeatingMessage;
      expect(none.bots, isEmpty);
      expect(none, SeatingMessage(seating, yourSeat: 0));
    });
  });

  group('E03-REQ-16 the decoder throws a FormatException and nothing '
      'else', () {
    test('bytes that are no UTF-8 text or no JSON', () {
      for (final bytes in [
        <int>[],
        [0xff, 0xfe, 0x00],
        [0xc3, 0x28],
        utf8.encode('hello'),
        utf8.encode('{"protocolVersion":1,"type":"hello"'),
        utf8.encode(
          '{"protocolVersion":1,"type":"refused","reason":"tableFull"}x',
        ),
      ]) {
        expect(
          () => TableMessage.fromBytes(Uint8List.fromList(bytes)),
          throwsFormatException,
          reason: '$bytes',
        );
      }
    });

    test('random bytes', () {
      final rng = Rng(16);
      for (var i = 0; i < 2000; i++) {
        final bytes = Uint8List.fromList([
          for (var n = rng.nextInt(40); n > 0; n--) rng.nextInt(256),
        ]);
        expect(
          () => TableMessage.fromBytes(bytes),
          throwsFormatException,
          reason: '$bytes',
        );
      }
    });

    test('JSON that is no message', () {
      for (final json in <Object?>[
        null,
        true,
        7,
        'hello',
        <Object?>[],
        <String, Object?>{},
        {'type': 'hello'},
        {'protocolVersion': 1},
        {'protocolVersion': 1, 'type': 'greeting'},
        {'protocolVersion': 1, 'type': 7},
        {'protocolVersion': '1', 'type': 'refused', 'reason': 'tableFull'},
        {'protocolVersion': 1.0, 'type': 'refused', 'reason': 'tableFull'},
        {'protocolVersion': 1, 'type': 'refused', 'reason': 'noChairs'},
        {
          'protocolVersion': 1,
          'type': 'answer',
          'proposalId': 1,
          'result': 'accepted',
          'reason': 'tooLow',
        },
        {
          'protocolVersion': 1,
          'type': 'answer',
          'proposalId': 1,
          'result': 'rejected',
        },
        {
          'protocolVersion': 1,
          'type': 'answer',
          'proposalId': 1,
          'result': 'rejected',
          'reason': 'stale',
        },
        {
          'protocolVersion': 1,
          'type': 'answer',
          'proposalId': -1,
          'result': 'stale',
        },
      ]) {
        expect(
          () => TableMessage.fromBytes(wire(json)),
          throwsFormatException,
          reason: '$json',
        );
      }
    });

    test('a message of another protocol version, except a hello and a '
        'refusal: they are how 2 versions talk', () {
      for (final message in messages) {
        final json = {...message.toJson(), 'protocolVersion': 2};
        if (message is Hello) {
          final back = TableMessage.fromBytes(wire(json)) as Hello;
          expect(back.protocolVersion, 2);
          expect(back.versionsMatch, isFalse);
        } else if (message is Refused) {
          expect(TableMessage.fromBytes(wire(json)), message);
        } else {
          expect(
            () => TableMessage.fromBytes(wire(json)),
            throwsFormatException,
            reason: '$message',
          );
        }
      }
    });

    test('every single change of every message', () {
      var rejected = 0;
      var count = 0;
      for (final message in messages) {
        // The snapshot has its own sweep in the snapshot test; here its
        // inside is one value.
        final json = message is SnapshotMessage
            ? {...message.toJson(), 'snapshot': 0}
            : message.toJson();
        if (message is SnapshotMessage) {
          expect(
            () => TableMessage.fromBytes(wire(json)),
            throwsFormatException,
          );
        }
        count += pathsOf(json).length;
        rejected += sweep(
          json,
          (changed) => TableMessage.fromBytes(wire(changed)),
        );
      }
      // Most changes are no message.
      expect(rejected, greaterThan(count * 5));
    });

    test('a changed snapshot or move inside a message', () {
      final message = SnapshotMessage(snapshot).toJson();
      final inner = message['snapshot']! as Map<String, Object?>;
      for (final entry in <String, Object?>{
        schemaVersionKey: 3,
        'stateVersion': -1,
        'holders': <Object?>[],
        'state': {'phase': 'lunch'},
      }.entries) {
        expect(
          () => TableMessage.fromBytes(
            wire({
              ...message,
              'snapshot': {...inner, entry.key: entry.value},
            }),
          ),
          throwsFormatException,
          reason: entry.key,
        );
      }
      expect(
        () => TableMessage.fromBytes(
          wire({
            ...const Proposal(id: 1, stateVersion: 1, move: Pass()).toJson(),
            'move': {schemaVersionKey: 2, 'type': 'cheat'},
          }),
        ),
        throwsFormatException,
      );
    });
  });
}

import 'dart:async';
import 'dart:convert';
import 'dart:typed_data';

import 'package:test/test.dart';
import 'package:tichu_bots/tichu_bots.dart';
import 'package:tichu_engine/tichu_engine.dart';
import 'package:tichu_table/tichu_table.dart';

import 'helpers.dart';

/// Lets every microtask run.
Future<void> settle() => Future<void>.delayed(Duration.zero);

/// The phone of a joiner as the host sees it: one end of the link, with no
/// table joiner behind it. A test says what the phone sends.
class Peer {
  Peer(MemoryLink host, this.id) : link = host.join(id) {
    link.events.listen((event) {
      switch (event) {
        case PeerConnected():
          connected = true;
        case PeerDisconnected():
          connected = false;
        case MessageReceived(:final message):
          messages.add(TableMessage.fromBytes(message));
      }
    });
  }

  final String id;
  final Link link;
  bool connected = false;

  /// Every message of the host, oldest first.
  final messages = <TableMessage>[];

  void say(TableMessage message) => raw(message.toBytes());

  void raw(Uint8List bytes) => unawaited(link.send('host', bytes));

  void hello([String? name]) =>
      say(Hello(playerId: 'p-$id', playerName: name ?? id.toUpperCase()));

  /// The newest seating that the host sent.
  SeatingMessage get seating => messages.whereType<SeatingMessage>().last;

  List<TableSnapshot> get snapshots => [
    for (final message in messages.whereType<SnapshotMessage>())
      message.snapshot,
  ];

  List<Answer> get answers => [...messages.whereType<Answer>()];
}

const hostPlayer = TablePlayer(id: 'p-host', name: 'Q');

TablePlayer playerOf(String id) =>
    TablePlayer(id: 'p-$id', name: id.toUpperCase());

/// An open table and its log.
class OpenTable {
  OpenTable({DateTime Function()? clock}) {
    host = TableHost(
      link: link,
      playerId: hostPlayer.id,
      playerName: hostPlayer.name,
      clock: clock ?? DateTime.now,
      log: log.add,
    );
  }

  final link = MemoryLink();
  final log = <String>[];
  late final TableHost host;

  /// Connects a phone and lets it say hello.
  Future<Peer> join(String id) async {
    final peer = Peer(link, id);
    await settle();
    peer.hello();
    await settle();
    return peer;
  }

  /// Starts a match with a random bot in each empty seat and no bot pace.
  LocalGameSession start({
    int seed = 3,
    void Function(TableSnapshot snapshot)? onSnapshot,
  }) => host.start(
    setup: MatchSetup(seed: seed),
    bots: {
      for (final seat in host.seating.emptySeats) seat: randomSpec(seed, seat),
    },
    botPace: Duration.zero,
    onSnapshot: onSnapshot,
  );
}

void main() {
  late OpenTable table;

  setUp(() {
    table = OpenTable();
    addTearDown(() => table.host.close());
  });

  group('E03-REQ-02, E03-REQ-05 join', () {
    test('an open table seats the host player at seat 0', () {
      expect(table.host.seating, Seating([hostPlayer, null, null, null]));
      expect(table.host.seat, 0);
      expect(table.host.started, isFalse);
      expect(table.host.session, isNull);
      expect(table.host.snapshot, isNull);
    });

    test('3 joiners say hello, one after the other: seats 1, 2 and 3 in '
        'that order, and each joiner gets the seating with its own '
        'seat', () async {
      var changes = 0;
      table.host.addListener(() => changes++);
      final a = await table.join('a');
      expect(
        table.host.seating,
        Seating([hostPlayer, playerOf('a'), null, null]),
      );
      expect(a.messages, [SeatingMessage(table.host.seating, yourSeat: 1)]);

      final b = await table.join('b');
      final c = await table.join('c');

      final full = Seating([
        hostPlayer,
        playerOf('a'),
        playerOf('b'),
        playerOf('c'),
      ]);
      expect(table.host.seating, full);
      expect(table.host.seat, 0);
      expect(changes, 3);
      // E03-REQ-07: every joiner gets every new seating.
      expect(a.messages, hasLength(3));
      expect(b.messages, hasLength(2));
      expect(c.messages, hasLength(1));
      expect(a.seating, SeatingMessage(full, yourSeat: 1));
      expect(b.seating, SeatingMessage(full, yourSeat: 2));
      expect(c.seating, SeatingMessage(full, yourSeat: 3));
    });

    test('a removed listener is not called', () async {
      var changes = 0;
      void listener() => changes++;
      table.host
        ..addListener(listener)
        ..removeListener(listener);
      await table.join('a');
      expect(changes, 0);
    });
  });

  group('E03-REQ-03 version check', () {
    for (final (what, hello) in const [
      (
        'another protocol version',
        Hello(
          protocolVersion: tableProtocolVersion + 1,
          playerId: 'p-x',
          playerName: 'X',
        ),
      ),
      (
        'another engine schema version',
        Hello(
          engineSchema: engineSchemaVersion + 1,
          playerId: 'p-x',
          playerName: 'X',
        ),
      ),
      (
        'another table schema version',
        Hello(
          tableSchema: tableSchemaVersion - 1,
          playerId: 'p-x',
          playerName: 'X',
        ),
      ),
    ]) {
      test('a hello with $what: refused, nobody is seated, the link is '
          'closed', () async {
        final a = await table.join('a');
        final seating = table.host.seating;
        final x = Peer(table.link, 'x');
        await settle();
        expect(x.connected, isTrue);

        x.say(hello);
        await settle();

        expect(x.messages, [const Refused(RefuseReason.versionMismatch)]);
        expect(x.connected, isFalse);
        expect(table.link.peers, {'a'});
        expect(table.host.seating, seating);
        // The seating did not change: no message for the others.
        expect(a.messages, hasLength(1));
        expect(
          table.log.where((line) => line.contains('versionMismatch')),
          hasLength(1),
        );
      });
    }
  });

  group('E03-REQ-04 full table', () {
    test('a fourth joiner is refused, the seating stays, the link is '
        'closed', () async {
      final peers = [
        for (final id in ['a', 'b', 'c']) await table.join(id),
      ];
      final seating = table.host.seating;
      final counts = [for (final peer in peers) peer.messages.length];

      final d = await table.join('d');

      expect(d.messages, [const Refused(RefuseReason.tableFull)]);
      expect(d.connected, isFalse);
      expect(table.host.seating, seating);
      expect([for (final peer in peers) peer.messages.length], counts);
      expect(table.link.peers, {'a', 'b', 'c'});
    });
  });

  group('E03-REQ-02 after the start', () {
    test('a hello after the match started is refused, and the link is '
        'closed', () async {
      await table.join('a');
      table.start();
      final late = await table.join('late');

      expect(late.messages, [const Refused(RefuseReason.matchRunning)]);
      expect(late.connected, isFalse);
      expect(table.link.peers, {'a'});
    });
  });

  group('E03-REQ-06, E03-REQ-07 seat change', () {
    test('the host player moves a player: the holders of the 2 seats are '
        'swapped, and every joiner gets the new seating and its own '
        'seat', () async {
      final a = await table.join('a');
      final b = await table.join('b');
      var changes = 0;
      table.host.addListener(() => changes++);

      // Seat 1 to seat 2: both are held.
      table.host.movePlayer(1, 2);
      await settle();
      var seating = Seating([hostPlayer, playerOf('b'), playerOf('a'), null]);
      expect(table.host.seating, seating);
      expect(a.seating, SeatingMessage(seating, yourSeat: 2));
      expect(b.seating, SeatingMessage(seating, yourSeat: 1));

      // To an empty seat.
      table.host.movePlayer(2, 3);
      await settle();
      seating = Seating([hostPlayer, playerOf('b'), null, playerOf('a')]);
      expect(table.host.seating, seating);
      expect(a.seating, SeatingMessage(seating, yourSeat: 3));
      expect(b.seating, SeatingMessage(seating, yourSeat: 1));

      // The host player moves like every player.
      table.host.movePlayer(0, 3);
      await settle();
      seating = Seating([playerOf('a'), playerOf('b'), null, hostPlayer]);
      expect(table.host.seating, seating);
      expect(table.host.seat, 3);
      expect(a.seating, SeatingMessage(seating, yourSeat: 0));
      expect(b.seating, SeatingMessage(seating, yourSeat: 1));

      // An empty seat to a held seat is the same move.
      table.host.movePlayer(2, 3);
      await settle();
      seating = Seating([playerOf('a'), playerOf('b'), hostPlayer, null]);
      expect(table.host.seating, seating);
      expect(table.host.seat, 2);
      expect(changes, 4);

      // Nothing to move: no message.
      final count = a.messages.length;
      table.host.movePlayer(1, 1);
      table.host.movePlayer(3, 3);
      await settle();
      expect(a.messages, hasLength(count));
      expect(changes, 4);

      // The next joiner gets the free seat with the lowest number.
      final c = await table.join('c');
      expect(c.seating.yourSeat, 3);
      expect(table.host.seating[3], playerOf('c'));
    });

    test('the match starts with the players in their new seats', () async {
      final a = await table.join('a');
      table.host.movePlayer(0, 2);
      table.host.movePlayer(1, 3);
      final session = table.start();
      await settle();

      expect(session.seat, 2);
      expect(session.view.holders, [
        BotHolder(randomSpec(3, 0)),
        BotHolder(randomSpec(3, 1)),
        const HumanHolder('Q'),
        const HumanHolder('A'),
      ]);
      expect(a.snapshots.first.holders, session.view.holders);
    });

    test('a seat out of range throws', () {
      expect(() => table.host.movePlayer(0, 4), throwsRangeError);
      expect(() => table.host.movePlayer(-1, 0), throwsRangeError);
      expect(table.host.seating, Seating([hostPlayer, null, null, null]));
    });

    test('a seat change after the start throws', () async {
      await table.join('a');
      table.start();
      expect(() => table.host.movePlayer(0, 1), throwsStateError);
      expect(table.host.seat, 0);
    });
  });

  group('E03-REQ-08 joiner gone before the start', () {
    test('the link of a seated joiner breaks: the seat is free for the '
        'host and the other joiners, and the next joiner gets the free '
        'seat with the lowest number', () async {
      final a = await table.join('a');
      final b = await table.join('b');
      final c = await table.join('c');
      var changes = 0;
      table.host.addListener(() => changes++);

      await a.link.close();
      await settle();

      final seating = Seating([hostPlayer, null, playerOf('b'), playerOf('c')]);
      expect(table.host.seating, seating);
      expect(changes, 1);
      expect(b.seating, SeatingMessage(seating, yourSeat: 2));
      expect(c.seating, SeatingMessage(seating, yourSeat: 3));

      await b.link.disconnect('host');
      await settle();
      expect(
        table.host.seating,
        Seating([hostPlayer, null, null, playerOf('c')]),
      );

      final d = await table.join('d');
      expect(d.seating.yourSeat, 1);
      final e = await table.join('e');
      expect(e.seating.yourSeat, 2);
      expect(
        table.host.seating,
        Seating([hostPlayer, playerOf('d'), playerOf('e'), playerOf('c')]),
      );
    });

    test('a phone that leaves before its hello changes nothing', () async {
      final a = await table.join('a');
      final x = Peer(table.link, 'x');
      await settle();
      await x.link.close();
      await settle();
      expect(
        table.host.seating,
        Seating([hostPlayer, playerOf('a'), null, null]),
      );
      expect(a.messages, hasLength(1));
    });
  });

  group('E03-REQ-09 start', () {
    test('1 joiner and bot specifications for the 2 empty seats: the first '
        'snapshot holds 2 human holders with their names and 2 bot '
        'holders with those specifications, and every joiner gets '
        'it', () async {
      final a = await table.join('a');
      final snapshots = <TableSnapshot>[];
      const bots = {
        2: BotSpec(botId: HeuristicBot.id, level: HeuristicBot.level, seed: 9),
        3: BotSpec(botId: RandomBot.id, seed: 10),
      };

      final session = table.host.start(
        setup: const MatchSetup(seed: 7, targetPoints: 500),
        bots: bots,
        botPace: Duration.zero,
        onSnapshot: snapshots.add,
      );

      expect(table.host.started, isTrue);
      expect(table.host.session, same(session));
      expect(session.seat, 0);
      final first = snapshots.single;
      expect(first.stateVersion, 0);
      expect(
        first.state,
        newGame(const MatchSetup(seed: 7, targetPoints: 500)),
      );
      expect(first.holders, [
        const HumanHolder('Q'),
        const HumanHolder('A'),
        BotHolder(bots[2]!),
        BotHolder(bots[3]!),
      ]);
      expect(table.host.snapshot, first);
      await settle();
      expect(a.snapshots.first, first);
      expect(session.botReport.seats.keys, [2, 3]);
    });

    test('bots that do not name exactly the empty seats throw an '
        'ArgumentError', () async {
      await table.join('a');
      const setup = MatchSetup(seed: 7);
      for (final seats in [
        <int>[],
        [2],
        [3],
        [1, 2, 3],
        [0, 2, 3],
        [2, 3, 4],
        [1, 2],
      ]) {
        expect(
          () => table.host.start(
            setup: setup,
            bots: {for (final seat in seats) seat: randomSpec(7, seat)},
          ),
          throwsArgumentError,
          reason: '$seats',
        );
        expect(table.host.started, isFalse);
      }
      // The table is still open.
      final b = await table.join('b');
      expect(b.seating.yourSeat, 2);
    });

    test('a full table starts with no bot, and start works one time', () async {
      for (final id in ['a', 'b', 'c']) {
        await table.join(id);
      }
      final session = table.host.start(setup: const MatchSetup(seed: 7));
      expect(session.view.holders, [
        const HumanHolder('Q'),
        const HumanHolder('A'),
        const HumanHolder('B'),
        const HumanHolder('C'),
      ]);
      expect(session.botReport.seats, isEmpty);
      expect(
        () => table.host.start(setup: const MatchSetup(seed: 7)),
        throwsStateError,
      );
    });
  });

  group('E03-REQ-10 snapshot to every joiner', () {
    test('every joiner gets the snapshot of each state version, in '
        'order', () async {
      final a = await table.join('a');
      final b = await table.join('b');
      final snapshots = <TableSnapshot>[];
      final session = table.start(onSnapshot: snapshots.add);
      await settle();
      // The bot of seat 3 has answered "Grand Tichu?".
      expect(session.view.stateVersion, 1);

      expect(await session.send(const GrandTichuDecision(false)), isNull);
      await settle();

      expect(snapshots, hasLength(3));
      for (var i = 0; i < snapshots.length; i++) {
        expect(snapshots[i].stateVersion, i);
      }
      expect(a.snapshots, snapshots);
      expect(b.snapshots, snapshots);
      expect(table.host.snapshot, snapshots.last);
      // AD-8: the bytes hold the JSON form of the snapshot, unchanged.
      expect(
        jsonEncode(a.snapshots.last.toJson()),
        jsonEncode(snapshots.last.toJson()),
      );
    });
  });

  group('proposals', () {
    late Peer a;
    late Peer b;
    late LocalGameSession session;
    final snapshots = <TableSnapshot>[];

    /// A table with the joiners a (seat 1) and b (seat 2) and a bot, in the
    /// phase `grandTichu`: the bot has answered, and the 3 humans have not.
    setUp(() async {
      snapshots.clear();
      a = await table.join('a');
      b = await table.join('b');
      session = table.start(onSnapshot: snapshots.add);
      await settle();
      expect(session.view.stateVersion, 1);
      expect(session.view.view.seatsToAct, [0, 1, 2]);
    });

    test('E03-REQ-13: a legal move of a joiner: the joiner gets the new '
        'snapshot and then the answer', () async {
      a.messages.clear();
      b.messages.clear();

      a.say(
        const Proposal(id: 40, stateVersion: 1, move: GrandTichuDecision(true)),
      );
      await settle();

      expect(session.view.stateVersion, 2);
      expect(session.view.view.calls[1], TichuCall.grandTichu);
      expect(a.messages, [
        SnapshotMessage(snapshots.last),
        const Answer.accepted(40),
      ]);
      expect(snapshots.last.stateVersion, 2);
      // The other joiner gets the snapshot and no answer.
      expect(b.messages, [SnapshotMessage(snapshots.last)]);
    });

    test('E03-REQ-14, INV-1: a move that the rules reject: the answer '
        'holds the reason of the engine, the state version stays, and no '
        'other joiner gets a message', () async {
      a.messages.clear();
      b.messages.clear();
      final before = session.view;

      a.say(const Proposal(id: 5, stateVersion: 1, move: Pass()));
      await settle();

      expect(a.messages, [const Answer.rejected(5, RejectReason.wrongPhase)]);
      expect(b.messages, isEmpty);
      expect(session.view, same(before));
      expect(snapshots.last.stateVersion, 1);

      // The engine of the host decides, also for a card that the seat does
      // not hold.
      final foreign = snapshots.last.state.hands[0].first;
      a.say(Proposal(id: 6, stateVersion: 1, move: PlayCards([foreign])));
      await settle();
      expect(
        a.messages.last,
        const Answer.rejected(6, RejectReason.wrongPhase),
      );
      expect(session.view.stateVersion, 1);
    });

    test('E03-REQ-15: a proposal that names an older state version: the '
        'answer is "stale", and nothing reaches the table', () async {
      // The move is legal: only the state version is old.
      a.say(
        const Proposal(id: 1, stateVersion: 0, move: GrandTichuDecision(false)),
      );
      await settle();

      expect(a.answers, [const Answer.stale(1)]);
      expect(session.view.stateVersion, 1);
      expect(snapshots.last.state.grandTichuDecided[1], isFalse);

      // A version that the table has not reached is not the current one.
      a.say(
        const Proposal(id: 2, stateVersion: 2, move: GrandTichuDecision(false)),
      );
      await settle();
      expect(a.answers.last, const Answer.stale(2));
      expect(session.view.stateVersion, 1);
      expect(b.answers, isEmpty);

      // With the current version the table takes it.
      a.say(
        const Proposal(id: 3, stateVersion: 1, move: GrandTichuDecision(false)),
      );
      await settle();
      expect(a.answers.last, const Answer.accepted(3));
      expect(session.view.stateVersion, 2);
    });

    test('the proposals of 2 joiners in the same moment: both get their '
        'answer, and each move went through the table', () async {
      a.say(
        const Proposal(id: 1, stateVersion: 1, move: GrandTichuDecision(false)),
      );
      b.say(
        const Proposal(id: 1, stateVersion: 1, move: GrandTichuDecision(true)),
      );
      await settle();

      // Both name the current state version. The table takes one answer
      // and drops the other; the host hands the dropped move in again.
      expect(a.answers, [const Answer.accepted(1)]);
      expect(b.answers, [const Answer.accepted(1)]);
      expect(session.view.stateVersion, 3);
      expect(session.view.view.calls[1], TichuCall.none);
      expect(session.view.view.grandTichuDecided, [false, true, true, true]);
      // Each joiner got its snapshot before its answer.
      for (final peer in [a, b]) {
        final answer = peer.messages.indexWhere((message) => message is Answer);
        expect(
          peer.messages.sublist(answer + 1),
          everyElement(isA<SnapshotMessage>()),
        );
      }
      expect(a.snapshots.last.stateVersion, 3);
      expect(session.view.view.calls[2], TichuCall.grandTichu);
    });

    test('a move of the host player and a proposal in the same moment: no '
        'move is lost', () async {
      final own = session.send(const GrandTichuDecision(false));
      a.say(
        const Proposal(id: 1, stateVersion: 1, move: GrandTichuDecision(false)),
      );
      expect(await own, isNull);
      await settle();
      expect(a.answers, [const Answer.accepted(1)]);
      expect(session.view.stateVersion, 3);
      expect(session.view.view.grandTichuDecided, [true, true, false, true]);
    });

    test('a joiner whose link broke gets no answer, and the table waits '
        'for its seat', () async {
      a.say(
        const Proposal(id: 1, stateVersion: 1, move: GrandTichuDecision(false)),
      );
      await a.link.close();
      await settle();

      expect(session.view.stateVersion, 2);
      expect(table.link.peers, {'b'});
      // The seat keeps its holder: a drop during a match is story 2.
      expect(session.view.holders[1], const HumanHolder('A'));
      expect(table.host.seating[1], playerOf('a'));
      // The others go on.
      b.say(
        const Proposal(id: 1, stateVersion: 2, move: GrandTichuDecision(false)),
      );
      await settle();
      expect(b.answers, [const Answer.accepted(1)]);
    });

    test('a proposal after the session was disposed: no exception leaves '
        'the host', () async {
      session.dispose();
      a.say(
        const Proposal(id: 1, stateVersion: 1, move: GrandTichuDecision(false)),
      );
      await settle();
      expect(a.answers, isEmpty);
      expect(table.log.last, contains('seat 1'));
    });
  });

  group('E03-REQ-16 unreadable message', () {
    final unreadable = <String, Uint8List Function()>{
      'random bytes': () => Uint8List.fromList([0, 159, 146, 150, 255, 7]),
      'no JSON': () => utf8.encode('hello'),
      'valid JSON of an unknown type': () =>
          utf8.encode('{"protocolVersion":1,"type":"dance"}'),
      'a proposal before a hello': () =>
          const Proposal(id: 1, stateVersion: 0, move: Pass()).toBytes(),
      'a message that only a host sends': () =>
          const Answer.accepted(1).toBytes(),
      'a refusal': () => const Refused(RefuseReason.tableFull).toBytes(),
    };

    for (final MapEntry(key: what, value: bytes) in unreadable.entries) {
      test('$what from a phone with no seat: the host closes the link, '
          'writes a log line and serves the others', () async {
        final a = await table.join('a');
        final x = Peer(table.link, 'x');
        await settle();
        final lines = table.log.length;

        x.raw(bytes());
        await settle();

        expect(x.connected, isFalse);
        expect(x.messages, isEmpty);
        expect(table.link.peers, {'a'});
        expect(table.log, hasLength(lines + 1));
        expect(table.log.last, contains('x'));
        expect(
          table.host.seating,
          Seating([hostPlayer, playerOf('a'), null, null]),
        );
        // The others are served.
        final b = await table.join('b');
        expect(b.seating.yourSeat, 2);
        expect(a.seating.seating, table.host.seating);
      });
    }

    test('an unreadable message from a seated joiner at the open table: '
        'the link is closed and the seat is free', () async {
      final a = await table.join('a');
      final b = await table.join('b');

      a.raw(Uint8List.fromList([1, 2, 3]));
      await settle();

      expect(a.connected, isFalse);
      final seating = Seating([hostPlayer, null, playerOf('b'), null]);
      expect(table.host.seating, seating);
      expect(b.seating, SeatingMessage(seating, yourSeat: 2));
      expect(
        table.log.where((line) => line.contains('unreadable')),
        hasLength(1),
      );
    });

    test('a second hello and a proposal before the start are no messages '
        'for an open table', () async {
      final a = await table.join('a');
      final b = await table.join('b');

      a.hello('Again');
      b.say(const Proposal(id: 1, stateVersion: 0, move: Pass()));
      await settle();

      expect(a.connected, isFalse);
      expect(b.connected, isFalse);
      expect(table.host.seating, Seating([hostPlayer, null, null, null]));
    });

    test('an unreadable message from a seated joiner during the match: the '
        'link is closed, and the others get their snapshots and '
        'answers', () async {
      final a = await table.join('a');
      final b = await table.join('b');
      final session = table.start();
      await settle();

      a.raw(utf8.encode('{"protocolVersion":1,"type":"proposal","id":"x"}'));
      await settle();

      expect(a.connected, isFalse);
      expect(table.link.peers, {'b'});
      final count = a.messages.length;
      b.say(
        const Proposal(id: 1, stateVersion: 1, move: GrandTichuDecision(false)),
      );
      await settle();
      expect(b.answers, [const Answer.accepted(1)]);
      expect(b.snapshots.last.stateVersion, 2);
      expect(session.view.stateVersion, 2);
      expect(a.messages, hasLength(count));
    });

    test('a flood of unreadable messages in one moment closes one link '
        'one time', () async {
      await table.join('a');
      final x = Peer(table.link, 'x');
      await settle();
      final lines = table.log.length;
      for (var i = 0; i < 20; i++) {
        x.raw(Uint8List.fromList([i]));
      }
      await settle();
      expect(table.log, hasLength(lines + 1));
      expect(table.link.peers, {'a'});
    });
  });

  group('E03-REQ-17, OKR-6 log', () {
    test('the table opens and the match starts: one log line each, with '
        'the time in ISO 8601 UTC from the clock of the caller', () async {
      var now = DateTime.utc(2026, 12, 23, 10, 0, 0);
      final timed = OpenTable(clock: () => now);
      addTearDown(() => timed.host.close());
      expect(timed.log, ['table opened at 2026-12-23T10:00:00.000Z']);

      // A clock with local time: the line is in UTC.
      now = DateTime.fromMillisecondsSinceEpoch(
        DateTime.utc(2026, 12, 23, 10, 0, 42, 500).millisecondsSinceEpoch,
      );
      timed.start();

      expect(timed.log, [
        'table opened at 2026-12-23T10:00:00.000Z',
        'match started at 2026-12-23T10:00:42.500Z: 1 of 4 seats held',
      ]);
    });

    test('each seat that a joiner takes or leaves is a line with the '
        'time and the number of held seats', () async {
      final now = DateTime.utc(2026, 12, 23, 10, 0, 7);
      final timed = OpenTable(clock: () => now);
      addTearDown(() => timed.host.close());
      final a = await timed.join('a');
      await timed.join('b');
      await timed.join('c');
      await a.link.close();
      await settle();

      expect(timed.log.sublist(1), [
        'seat 1 held at 2026-12-23T10:00:07.000Z: 2 of 4 seats held',
        'seat 2 held at 2026-12-23T10:00:07.000Z: 3 of 4 seats held',
        'seat 3 held at 2026-12-23T10:00:07.000Z: 4 of 4 seats held',
        'seat 1 free at 2026-12-23T10:00:07.000Z: 3 of 4 seats held',
      ]);
    });
  });

  group('close', () {
    test('close ends the session and the link of every joiner', () async {
      final a = await table.join('a');
      final session = table.start();
      await settle();

      await table.host.close();
      await settle();

      expect(a.connected, isFalse);
      expect(
        () => session.send(const GrandTichuDecision(false)),
        throwsStateError,
      );
      expect(() => table.host.movePlayer(0, 1), throwsStateError);
      // A second call does nothing.
      await table.host.close();
    });

    test('a closed table that was not started starts no match', () async {
      await table.host.close();
      expect(() => table.start(), throwsStateError);
    });
  });
}

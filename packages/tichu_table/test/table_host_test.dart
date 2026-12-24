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
    int targetPoints = 1000,
    Duration botTimeLimit = Table.defaultBotTimeLimit,
    BotFactory botFactory = createBot,
    void Function(TableSnapshot snapshot)? onSnapshot,
  }) => host.start(
    setup: MatchSetup(seed: seed, targetPoints: targetPoints),
    bots: {
      for (final seat in host.seating.emptySeats) seat: randomSpec(seed, seat),
    },
    botPace: Duration.zero,
    botTimeLimit: botTimeLimit,
    botFactory: botFactory,
    onSnapshot: onSnapshot,
  );

  /// Plays the human seats [seats] with the fallback move of the engine,
  /// past the link, until [until] holds for the game state or the match
  /// ends.
  Future<void> playUntil(
    List<int> seats,
    bool Function(GameState state) until,
  ) async {
    final session = host.session!;
    while (true) {
      final snapshot = host.snapshot!;
      final state = snapshot.state;
      if (state.phase == Phase.matchEnd || until(state)) return;
      final actors = seatsToAct(state);
      for (final seat in seats) {
        if (!actors.contains(seat)) continue;
        expect(await session.sendFor(seat, fallbackMove(state, seat)), isNull);
        break;
      }
      await settle();
      if (identical(host.snapshot, snapshot)) {
        fail('the table waits for the seats $actors in ${state.phase.name}');
      }
    }
  }

  /// The log lines that hold [text].
  List<String> lines(String text) => [
    for (final line in log)
      if (line.contains(text)) line,
  ];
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
    test('a hello of a new player after the match started, at a table with '
        'a bot seat: the player waits for a seat, and the link '
        'stays', () async {
      await table.join('a');
      table.start();
      final late = await table.join('late');

      expect(late.messages, [
        SeatingMessage(table.host.seating, yourSeat: null),
      ]);
      expect(late.connected, isTrue);
      expect(table.link.peers, {'a', 'late'});
      expect(table.host.waitingPlayers, [playerOf('late')]);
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

      // The seat waits for its player (E03-REQ-19). The table had not
      // taken the move when the link broke: the move is dropped
      // (E03-REQ-23).
      expect(session.view.stateVersion, 2);
      expect(table.link.peers, {'b'});
      expect(session.view.view.grandTichuDecided[1], isFalse);
      expect(session.view.holders[1], const HumanHolder('A', waiting: true));
      expect(table.host.seating[1], playerOf('a'));
      expect(a.answers, isEmpty);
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

  group('E03-REQ-19, E03-REQ-29 a dropped player', () {
    final now = DateTime.utc(2026, 12, 23, 10, 0, 7);
    const at = '2026-12-23T10:00:07.000Z';
    late OpenTable timed;

    setUp(() {
      timed = OpenTable(clock: () => now);
      addTearDown(() => timed.host.close());
    });

    test('the link to the joiner of seat 2 breaks during the match: the '
        'next snapshot names seat 2 as a human seat that waits for its '
        'player, the host session and the other joiners get it, and the '
        'log has one line with the seat and the time', () async {
      final a = await timed.join('a');
      final b = await timed.join('b');
      final c = await timed.join('c');
      final session = timed.start();
      await settle();
      expect(session.view.stateVersion, 0);
      var views = 0;
      session.addListener(() => views++);

      timed.link.drop('b');
      await settle();

      final snapshot = timed.host.snapshot!;
      expect(snapshot.stateVersion, 1);
      expect(snapshot.holders, const [
        HumanHolder('Q'),
        HumanHolder('A'),
        HumanHolder('B', waiting: true),
        HumanHolder('C'),
      ]);
      expect(session.view.stateVersion, 1);
      expect(session.view.holders, snapshot.holders);
      expect(views, 1);
      expect(a.snapshots.last, snapshot);
      expect(c.snapshots.last, snapshot);
      expect(b.snapshots.last.stateVersion, 0);
      // The player keeps the seat.
      expect(timed.host.seating[2], playerOf('b'));
      expect(timed.log.last, 'seat 2: the link to its player ended at $at');
      expect(timed.lines('seat 2'), hasLength(2));
    });

    test('after the end of the match: only the log line', () async {
      await timed.join('a');
      timed.start(targetPoints: 50);
      await timed.playUntil([0, 1], (_) => false);
      final last = timed.host.snapshot!;
      expect(last.state.phase, Phase.matchEnd);

      timed.link.drop('a');
      await settle();

      expect(timed.host.snapshot, same(last));
      expect(last.holders[1], const HumanHolder('A'));
      expect(timed.log.last, 'seat 1: the link to its player ended at $at');
    });

    test('a link that breaks in the moment in which the session of the '
        'host player is disposed: no exception leaves the host', () async {
      await timed.join('a');
      final session = timed.start();
      await settle();
      final version = session.view.stateVersion;

      timed.link.drop('a');
      session.dispose();
      await settle();

      expect(timed.host.snapshot!.stateVersion, version);
      expect(timed.lines('seat 1: the link to its player ended'), hasLength(1));
    });

    test('the waiting seat must act: no move for the seat, no bot is asked '
        'for it, and an optional move of another seat still goes '
        'through', () async {
      await timed.join('a');
      await timed.join('b');
      final asked = <int>{};
      final session = timed.start(
        seed: 4,
        botFactory: (spec) => RecordingBot(
          spec,
          onRequest: (request) => asked.add(request.view.seat),
        ),
      );
      // To a trick in which the match waits for seat 2 and the host player
      // can still call Tichu.
      bool waitsForSeat2(GameState state) =>
          state.phase == Phase.playing &&
          state.turn == 2 &&
          legalMoves(state, 0).contains(const CallTichu());
      await timed.playUntil([0, 1, 2], waitsForSeat2);
      expect(timed.host.snapshot!.state.phase, Phase.playing);
      expect(session.view.legalMoves, contains(const CallTichu()));

      timed.link.drop('b');
      await settle();
      final version = session.view.stateVersion;
      expect(session.view.holders[2], const HumanHolder('B', waiting: true));
      expect(session.view.view.seatsToAct, [2]);

      // The table waits: no move, no fallback move, no bot for the seat.
      await Future<void>.delayed(const Duration(milliseconds: 50));
      expect(session.view.stateVersion, version);
      expect(asked, {3});
      expect(session.botReport.seats.keys, [3]);

      expect(await session.send(const CallTichu()), isNull);
      await settle();
      expect(session.view.stateVersion, version + 1);
      expect(session.view.view.calls[0], TichuCall.tichu);
      expect(session.view.view.seatsToAct, [2]);
    });
  });

  group('E03-REQ-20, E03-REQ-21, E03-REQ-29 stand-in bot', () {
    final now = DateTime.utc(2026, 12, 23, 10, 0, 7);
    const at = '2026-12-23T10:00:07.000Z';
    const spec = BotSpec(
      botId: HeuristicBot.id,
      level: HeuristicBot.level,
      seed: 99,
    );
    late OpenTable timed;
    late Peer a;
    late Peer b;

    /// An open table with the joiners a (seat 1) and b (seat 2). After the
    /// start a bot holds seat 3.
    setUp(() async {
      timed = OpenTable(clock: () => now);
      addTearDown(() => timed.host.close());
      a = await timed.join('a');
      b = await timed.join('b');
    });

    test('the host player asks for a stand-in at the waiting seat 2: the '
        'next snapshot names a bot with that specification and the name '
        'of the player, the bot plays the seat, and the log has one line '
        'with the seat, the bot and the time', () async {
      final session = timed.start();
      await settle();
      timed.link.drop('b');
      await settle();
      expect(session.view.stateVersion, 2);
      expect(session.view.view.seatsToAct, [0, 1, 2]);
      final lines = timed.log.length;

      timed.host.seatStandIn(2, spec);

      final snapshot = timed.host.snapshot!;
      expect(snapshot.stateVersion, 3);
      expect(snapshot.holders[2], const BotHolder(spec, standInFor: 'B'));
      expect(timed.log, hasLength(lines + 1));
      expect(timed.log.last, allOf(startsWith('seat 2: '), endsWith(at)));
      expect(timed.log.last, contains('$spec'));
      expect(timed.log.last, contains('heuristic, level 1'));
      // The player keeps the seat in the seating.
      expect(timed.host.seating[2], playerOf('b'));

      await settle();
      // The bot has answered "Grand Tichu?" for the seat.
      expect(session.view.stateVersion, 4);
      expect(session.view.view.grandTichuDecided[2], isTrue);
      expect(session.botReport.seats.keys, [2, 3]);
      expect(session.botReport.seats[2]!.faults, 0);
      expect(a.snapshots.last, timed.host.snapshot);
      expect(a.snapshots.last.holders[2], snapshot.holders[2]);
      expect(b.snapshots.last.stateVersion, 1);
    });

    test('a stand-in at a seat that does not wait: a seat with its player, '
        'a bot seat, a stand-in, the seat of the host player: StateError, '
        'and nothing changes', () async {
      // Before the start no seat waits.
      expect(() => timed.host.seatStandIn(2, spec), throwsStateError);
      expect(timed.host.started, isFalse);

      final session = timed.start();
      await settle();
      timed.link.drop('b');
      await settle();
      timed.host.seatStandIn(2, spec);
      await settle();
      final snapshot = timed.host.snapshot!;
      final lines = timed.log.length;

      for (final seat in [0, 1, 2, 3]) {
        expect(
          () => timed.host.seatStandIn(seat, spec),
          throwsStateError,
          reason: 'seat $seat',
        );
      }
      expect(() => timed.host.seatStandIn(4, spec), throwsRangeError);
      await settle();
      expect(timed.host.snapshot, same(snapshot));
      expect(session.view.stateVersion, snapshot.stateVersion);
      expect(timed.log, hasLength(lines));
    });

    test('a stand-in with a bot specification that names no bot: '
        'ArgumentError, the seat still waits, and a stand-in with a bot '
        'that exists plays it', () async {
      final session = timed.start();
      await settle();
      timed.link.drop('b');
      await settle();
      final snapshot = timed.host.snapshot!;

      expect(
        () => timed.host.seatStandIn(
          2,
          const BotSpec(botId: 'no such bot', seed: 1),
        ),
        throwsArgumentError,
      );

      expect(timed.host.snapshot, same(snapshot));
      // The session still has the waiting seat as a human seat.
      expect(await session.sendFor(2, const GrandTichuDecision(false)), isNull);
      timed.host.seatStandIn(2, spec);
      await settle();
      expect(session.view.holders[2], const BotHolder(spec, standInFor: 'B'));
      expect(session.botReport.seats.keys, [2, 3]);
    });

    test('a stand-in when the match is over, and at a closed table: '
        'StateError', () async {
      // The bot of seat 3 throws when the test says so.
      final boom = Completer<Move?>();
      final session = timed.start(
        botFactory: (spec) => ScriptBot(spec, (_) => boom.future),
      );
      await settle();
      timed.link.drop('b');
      await settle();
      expect(session.view.holders[2], const HumanHolder('B', waiting: true));
      boom.completeError(StateError('boom'));
      await settle();
      expect(session.failure, isStateError);
      final snapshot = timed.host.snapshot!;

      expect(() => timed.host.seatStandIn(2, spec), throwsStateError);
      expect(timed.host.snapshot, same(snapshot));

      final other = OpenTable();
      await other.join('a');
      other.start();
      await settle();
      other.link.drop('a');
      await settle();
      await other.host.close();
      expect(() => other.host.seatStandIn(1, spec), throwsStateError);
    });

    test('INV-6: a stand-in bot that never answers: the table plays the '
        'fallback move after the time limit and counts one bot '
        'fault', () async {
      final session = timed.start(
        botTimeLimit: const Duration(milliseconds: 40),
        botFactory: (bot) => bot == spec ? SilentBot(bot) : createBot(bot),
      );
      await settle();
      timed.link.drop('b');
      await settle();
      timed.host.seatStandIn(2, spec);
      final version = session.view.stateVersion;
      final before = timed.host.snapshot!.state;

      await Future<void>.delayed(const Duration(milliseconds: 20));
      expect(session.view.stateVersion, version);
      while (session.view.stateVersion == version) {
        await Future<void>.delayed(const Duration(milliseconds: 10));
      }

      expect(session.view.stateVersion, version + 1);
      final result = apply(before, 2, fallbackMove(before, 2));
      expect(timed.host.snapshot!.state, (result as Accepted).state);
      expect(session.botReport.seats[2]!.faults, 1);
      expect(
        session.botReport.seats[2]!.longestThinkingTime,
        const Duration(milliseconds: 40),
      );
      expect(timed.lines('bot fault: timeout, seat 2'), hasLength(1));
    }, timeout: const Timeout(Duration(seconds: 5)));
  });

  group('E03-REQ-22, E03-REQ-23, E03-REQ-29 rejoin', () {
    final now = DateTime.utc(2026, 12, 23, 10, 0, 7);
    const at = '2026-12-23T10:00:07.000Z';
    const spec = BotSpec(botId: RandomBot.id, seed: 99);
    late OpenTable timed;
    late Peer a;
    late Peer b;

    /// An open table with the joiners a (seat 1) and b (seat 2). After the
    /// start a bot holds seat 3.
    setUp(() async {
      timed = OpenTable(clock: () => now);
      addTearDown(() => timed.host.close());
      a = await timed.join('a');
      b = await timed.join('b');
    });

    /// A new phone of the player of [id] that says hello.
    Future<Peer> phoneOf(String id) async {
      final peer = Peer(timed.link, 'new phone of $id');
      await settle();
      peer.say(Hello(playerId: 'p-$id', playerName: id.toUpperCase()));
      await settle();
      return peer;
    }

    test('a hello with the player id of seat 2 on a new connection while '
        'seat 2 waits: the link holds the seat, the next snapshot names '
        'the player, the phone gets the seating with its seat and then '
        'the snapshot, and the log has one line with the seat and the '
        'time', () async {
      final session = timed.start();
      await settle();
      await b.link.close();
      await settle();
      expect(session.view.holders[2], const HumanHolder('B', waiting: true));
      final version = session.view.stateVersion;
      final lines = timed.log.length;

      final b2 = await phoneOf('b');

      final snapshot = timed.host.snapshot!;
      expect(snapshot.stateVersion, version + 1);
      expect(snapshot.holders[2], const HumanHolder('B'));
      expect(b2.messages, [
        SeatingMessage(timed.host.seating, yourSeat: 2),
        SnapshotMessage(snapshot),
      ]);
      expect(b2.connected, isTrue);
      expect(a.snapshots.last, snapshot);
      expect(session.view.stateVersion, version + 1);
      expect(timed.log.sublist(lines), ['seat 2: its player is back at $at']);

      // The link holds the seat: the host takes its proposals and sends it
      // the snapshots.
      b2.say(
        Proposal(
          id: 1,
          stateVersion: version + 1,
          move: const GrandTichuDecision(false),
        ),
      );
      await settle();
      expect(b2.answers, [const Answer.accepted(1)]);
      expect(b2.snapshots.last, timed.host.snapshot);
      expect(timed.host.snapshot!.state.grandTichuDecided[2], isTrue);
    });

    test('the same on the connection of the same phone, after the link '
        'came back', () async {
      final session = timed.start();
      await settle();
      timed.link.drop('b');
      await settle();
      final version = session.view.stateVersion;
      b.messages.clear();

      timed.link.reconnect('b');
      await settle();
      // The phone has a seat when its hello is here.
      expect(session.view.stateVersion, version);
      b.hello();
      await settle();

      expect(session.view.holders[2], const HumanHolder('B'));
      expect(b.messages, [
        SeatingMessage(timed.host.seating, yourSeat: 2),
        SnapshotMessage(timed.host.snapshot!),
      ]);
      expect(timed.lines('seat 2: its player is back at $at'), hasLength(1));
    });

    test('a hello with the player id of seat 2 while a stand-in bot holds '
        'the seat: the player has the seat back, and the bot plays no '
        'more', () async {
      final answer = Completer<Move?>();
      late final ScriptBot standIn;
      final session = timed.start(
        botFactory: (bot) => bot == spec
            ? standIn = ScriptBot(bot, (_) => answer.future)
            : createBot(bot),
      );
      await settle();
      await b.link.close();
      await settle();
      timed.host.seatStandIn(2, spec);
      await settle();
      expect(standIn.requests, hasLength(1));
      final version = session.view.stateVersion;

      final b2 = await phoneOf('b');

      final snapshot = timed.host.snapshot!;
      expect(snapshot.stateVersion, version + 1);
      expect(snapshot.holders[2], const HumanHolder('B'));
      expect(b2.messages, [
        SeatingMessage(timed.host.seating, yourSeat: 2),
        SnapshotMessage(snapshot),
      ]);
      expect(session.botReport.seats.keys, [3]);
      expect(timed.log.last, 'seat 2: its player is back at $at');

      // E03-REQ-28: the stand-in bot answers when the player has the seat.
      answer.complete(const GrandTichuDecision(true));
      await settle();
      expect(timed.host.snapshot, same(snapshot));
      expect(snapshot.state.grandTichuDecided[2], isFalse);
      expect(standIn.requests, hasLength(1));
    });

    test('after the end of the match: the phone gets the seating and the '
        'last snapshot, and no holder changes', () async {
      timed.start(targetPoints: 50);
      await settle();
      await timed.playUntil([0, 1, 2], (_) => false);
      final last = timed.host.snapshot!;
      expect(last.state.phase, Phase.matchEnd);
      await b.link.close();
      await settle();
      final lines = timed.log.length;

      final b2 = await phoneOf('b');

      expect(b2.messages, [
        SeatingMessage(timed.host.seating, yourSeat: 2),
        SnapshotMessage(last),
      ]);
      expect(timed.host.snapshot, same(last));
      expect(timed.log, hasLength(lines));
    });

    test('after the end of the match, at a seat that a stand-in bot holds: '
        'the phone gets the last snapshot, and a proposal for the seat '
        'closes its link with a log line', () async {
      timed.start(targetPoints: 50);
      await settle();
      await b.link.close();
      await settle();
      timed.host.seatStandIn(2, spec);
      await settle();
      await timed.playUntil([0, 1], (_) => false);
      final last = timed.host.snapshot!;
      expect(last.state.phase, Phase.matchEnd);
      expect(last.holders[2], const BotHolder(spec, standInFor: 'B'));

      final b2 = await phoneOf('b');

      expect(b2.messages, [
        SeatingMessage(timed.host.seating, yourSeat: 2),
        SnapshotMessage(last),
      ]);

      // The session of the host has no human seat 2: no exception leaves
      // the host.
      b2.say(
        Proposal(id: 0, stateVersion: last.stateVersion, move: const Pass()),
      );
      await settle();

      expect(b2.connected, isFalse);
      expect(b2.answers, isEmpty);
      expect(
        timed.lines('a proposal for a seat that a bot holds'),
        hasLength(1),
      );
      expect(timed.host.snapshot, same(last));
    });

    test('E03-REQ-22 takeover: a hello with the player id of seat 2 while '
        'the host still holds a link for seat 2: the new link holds the '
        'seat, the host disconnects the old link, and the moves of the '
        'old link that wait are dropped', () async {
      // The bot of seat 3 declines Grand Tichu and holds its answer to the
      // call request of the exchange back: the table asks no human
      // meanwhile, so a move of a human waits.
      final call = Completer<Move?>();
      final session = timed.start(
        botFactory: (bot) => ScriptBot(bot, (request) {
          if (request.view.phase == Phase.grandTichu) {
            return Future.value(const GrandTichuDecision(false));
          }
          return isCallRequest(request) ? call.future : null;
        }),
      );
      await settle();
      expect(await session.send(const GrandTichuDecision(false)), isNull);
      for (final peer in [a, b]) {
        peer.say(
          Proposal(
            id: 0,
            stateVersion: session.view.stateVersion,
            move: const GrandTichuDecision(false),
          ),
        );
        await settle();
      }
      final version = session.view.stateVersion;
      final state = timed.host.snapshot!.state;
      expect(state.phase, Phase.exchange);
      b.say(
        Proposal(id: 1, stateVersion: version, move: fallbackMove(state, 2)),
      );
      await settle();
      expect(b.answers, [const Answer.accepted(0)]);
      expect(b.connected, isTrue);

      final b2 = await phoneOf('b');

      expect(b.connected, isFalse);
      expect(timed.link.peers, {'a', 'new phone of b'});
      // The holder is replaced as at a rejoin.
      final snapshot = timed.host.snapshot!;
      expect(snapshot.stateVersion, version + 1);
      expect(snapshot.holders[2], const HumanHolder('B'));
      expect(b2.messages, [
        SeatingMessage(timed.host.seating, yourSeat: 2),
        SnapshotMessage(snapshot),
      ]);
      expect(timed.log.last, 'seat 2: its player is back at $at');

      // The table asks the humans now: the move of the old link is gone.
      call.complete(null);
      await settle();
      expect(timed.host.snapshot!.state.exchanges[2], isNull);
      expect(b.answers, [const Answer.accepted(0)]);
      expect(b2.answers, isEmpty);
      // The new link plays the seat.
      b2.say(
        Proposal(
          id: 0,
          stateVersion: session.view.stateVersion,
          move: fallbackMove(state, 2),
        ),
      );
      await settle();
      expect(b2.answers, [const Answer.accepted(0)]);
      expect(timed.host.snapshot!.state.exchanges[2], isNotNull);
      // The old link is gone for the host: its end changes nothing.
      await b.link.close();
      await settle();
      expect(session.view.holders[2], const HumanHolder('B'));
    });

    test('E03-REQ-22 takeover at the open table before the start: the new '
        'link holds the seat, and the host disconnects the old '
        'link', () async {
      final seating = timed.host.seating;
      final count = a.messages.length;

      final b2 = await phoneOf('b');

      expect(b.connected, isFalse);
      expect(timed.link.peers, {'a', 'new phone of b'});
      expect(timed.host.seating, seating);
      expect(b2.messages, [SeatingMessage(seating, yourSeat: 2)]);
      expect(a.messages, hasLength(count));

      // The new link has the seat: it gets the seatings and the match.
      timed.host.movePlayer(2, 3);
      await settle();
      expect(b2.seating.yourSeat, 3);
      timed.start();
      await settle();
      expect(b2.snapshots.last, timed.host.snapshot);
      expect(b2.snapshots.first.holders[3], const HumanHolder('B'));
      expect(b.snapshots, isEmpty);
    });
  });

  group('E03-REQ-25 a new player during the match', () {
    const standIn = BotSpec(botId: RandomBot.id, seed: 99);

    test('a hello with an unknown player id during a match with a bot '
        'seat: the host keeps the link, lists the player as waiting, '
        'sends the seating with no seat for the phone and tells its '
        'listeners; no snapshot goes to that phone, and the match goes '
        'on', () async {
      final a = await table.join('a');
      final session = table.start();
      await settle();
      var changes = 0;
      table.host.addListener(() => changes++);
      final seating = table.host.seating;
      expect(table.host.waitingPlayers, isEmpty);

      final x = await table.join('x');
      final y = await table.join('y');

      expect(table.host.waitingPlayers, [playerOf('x'), playerOf('y')]);
      expect(changes, 2);
      expect(table.host.seating, seating);
      expect(x.messages, [SeatingMessage(seating, yourSeat: null)]);
      expect(x.connected, isTrue);
      expect(table.link.peers, {'a', 'x', 'y'});
      // The seated joiner hears nothing of it.
      expect(a.messages.whereType<SeatingMessage>(), hasLength(1));

      final version = session.view.stateVersion;
      expect(await session.send(const GrandTichuDecision(false)), isNull);
      await settle();
      expect(a.snapshots.last.stateVersion, version + 1);
      expect(x.messages, hasLength(1));
      expect(y.messages, hasLength(1));
      expect(table.lines('waits for a seat'), hasLength(2));
    });

    test('a hello with the player id of the host player during the match: '
        'the player waits like every unknown player, and the seat of the '
        'host player stays', () async {
      await table.join('a');
      final session = table.start();
      await settle();

      final twin = Peer(table.link, 'twin');
      await settle();
      twin.say(Hello(playerId: hostPlayer.id, playerName: 'Twin'));
      await settle();

      expect(twin.messages, [
        SeatingMessage(table.host.seating, yourSeat: null),
      ]);
      expect(table.host.seat, 0);
      expect(table.host.seating[0], hostPlayer);
      expect(await session.send(const GrandTichuDecision(false)), isNull);
    });

    test('a second hello of a seated joiner during the match: the host '
        'closes the link, and the seat waits for its player', () async {
      final a = await table.join('a');
      final session = table.start();
      await settle();

      a.hello();
      await settle();

      expect(a.connected, isFalse);
      expect(session.view.holders[1], const HumanHolder('A', waiting: true));
      expect(table.lines('a second hello'), hasLength(1));
    });

    test('the same at a table with no bot seat: refused with the reason '
        'for a full table, and the link is closed', () async {
      final peers = [
        for (final id in ['a', 'b', 'c']) await table.join(id),
      ];
      table.start();
      await settle();
      var changes = 0;
      table.host.addListener(() => changes++);

      final x = await table.join('x');

      expect(x.messages, [const Refused(RefuseReason.tableFull)]);
      expect(x.connected, isFalse);
      expect(table.host.waitingPlayers, isEmpty);
      expect(changes, 0);
      expect(table.link.peers, {'a', 'b', 'c'});

      // The seat of a stand-in bot stays with its player: it is no seat
      // for a new player.
      await peers[2].link.close();
      await settle();
      table.host.seatStandIn(3, standIn);
      await settle();
      final y = await table.join('y');
      expect(y.messages, [const Refused(RefuseReason.tableFull)]);
      expect(y.connected, isFalse);
      expect(table.host.waitingPlayers, isEmpty);
    });

    test('the same when the match is over: refused with the reason for a '
        'full table', () async {
      await table.join('a');
      table.start(targetPoints: 50);
      await table.playUntil([0, 1], (_) => false);
      expect(table.host.snapshot!.state.phase, Phase.matchEnd);

      final x = await table.join('x');

      expect(x.messages, [const Refused(RefuseReason.tableFull)]);
      expect(x.connected, isFalse);
      expect(table.host.waitingPlayers, isEmpty);
    });

    test('the link of a waiting player breaks: the player waits no '
        'more', () async {
      await table.join('a');
      table.start();
      await settle();
      final x = await table.join('x');
      final y = await table.join('y');
      var changes = 0;
      table.host.addListener(() => changes++);

      await x.link.close();
      await settle();

      expect(table.host.waitingPlayers, [playerOf('y')]);
      expect(changes, 1);
      // A waiting player that sends what the host cannot use.
      y.raw(Uint8List.fromList([1, 2, 3]));
      await settle();
      expect(y.connected, isFalse);
      expect(table.host.waitingPlayers, isEmpty);
      expect(changes, 2);
    });

    test('a hello with the player id of a waiting player on a new link: '
        'the new link is the link of that player, and a second hello on '
        'one link closes it', () async {
      await table.join('a');
      table.start();
      await settle();
      final x = await table.join('x');
      await table.join('y');

      final x2 = Peer(table.link, 'new phone of x');
      await settle();
      x2.say(const Hello(playerId: 'p-x', playerName: 'X'));
      await settle();

      expect(x.connected, isFalse);
      expect(x2.messages, [SeatingMessage(table.host.seating, yourSeat: null)]);
      expect(table.host.waitingPlayers, [playerOf('x'), playerOf('y')]);
      expect(table.link.peers, {'a', 'y', 'new phone of x'});

      x2.say(const Hello(playerId: 'p-x', playerName: 'X'));
      await settle();
      expect(x2.connected, isFalse);
      expect(table.host.waitingPlayers, [playerOf('y')]);
    });
  });

  group('E03-REQ-55 a seat for a waiting player', () {
    late Peer a;
    late Peer x;
    late Peer y;
    late LocalGameSession session;

    /// A table with the joiner a (seat 1) and a bot in each empty seat, and
    /// the waiting players x and y. The humans in [seats] have played to
    /// the round result.
    Future<void> toRoundEnd([List<int> seats = const [0, 1]]) async {
      a = await table.join('a');
      session = table.start();
      await settle();
      x = await table.join('x');
      y = await table.join('y');
      await table.playUntil(seats, (state) => state.phase == Phase.roundEnd);
      expect(table.host.snapshot!.state.phase, Phase.roundEnd);
    }

    test('the host player gives a bot seat to a waiting player while the '
        'round result shows: the seating has the player at the seat, '
        'every seated and waiting phone gets the seating, and the next '
        'snapshot names the player at the seat', () async {
      await toRoundEnd();
      var changes = 0;
      table.host.addListener(() => changes++);
      final version = session.view.stateVersion;
      for (final peer in [a, x, y]) {
        peer.messages.clear();
      }

      table.host.seatWaitingPlayer('p-x', 3);
      await settle();

      final seating = Seating([hostPlayer, playerOf('a'), null, playerOf('x')]);
      expect(table.host.seating, seating);
      expect(table.host.waitingPlayers, [playerOf('y')]);
      expect(changes, 1);
      final snapshot = table.host.snapshot!;
      expect(snapshot.stateVersion, version + 1);
      expect(snapshot.holders[3], const HumanHolder('X'));
      expect(session.view.holders[3], const HumanHolder('X'));
      expect(session.botReport.seats.keys, [2]);
      // The phone of the player: its seat and then the snapshot.
      expect(x.messages, [
        SeatingMessage(seating, yourSeat: 3),
        SnapshotMessage(snapshot),
      ]);
      expect(a.messages, [
        SeatingMessage(seating, yourSeat: 1),
        SnapshotMessage(snapshot),
      ]);
      expect(y.messages, [SeatingMessage(seating, yourSeat: null)]);
      expect(table.log.last, contains('seat 3 held at'));

      // The link of the player holds the seat: the next round starts with
      // its move.
      await table.playUntil([0, 1], (state) => state.phase == Phase.grandTichu);
      await settle();
      final state = table.host.snapshot!.state;
      expect(state.grandTichuDecided[3], isFalse);
      x.say(
        Proposal(
          id: 0,
          stateVersion: table.host.snapshot!.stateVersion,
          move: const GrandTichuDecision(true),
        ),
      );
      await settle();
      expect(x.answers, [const Answer.accepted(0)]);
      expect(table.host.snapshot!.state.calls[3], TichuCall.grandTichu);
      // A drop of the new player is a drop of a player.
      await x.link.close();
      await settle();
      expect(session.view.holders[3], const HumanHolder('X', waiting: true));
    });

    test('the same for a seat with a human or a stand-in bot, for a player '
        'who does not wait, and for a seat out of range: an error, and '
        'nothing changes', () async {
      // The joiner b has seat 1 here, and the joiner a seat 2.
      final b = await table.join('b');
      await toRoundEnd([0, 1, 2]);
      await b.link.close();
      await settle();
      table.host.seatStandIn(1, const BotSpec(botId: RandomBot.id, seed: 99));
      await settle();
      expect(table.host.snapshot!.state.phase, Phase.roundEnd);
      final snapshot = table.host.snapshot!;
      final seating = table.host.seating;
      final count = x.messages.length;

      // The seats of the host player, of a stand-in bot and of a joiner.
      for (final seat in [0, 1, 2]) {
        expect(
          () => table.host.seatWaitingPlayer('p-x', seat),
          throwsStateError,
          reason: 'seat $seat',
        );
      }
      // A seated player, the host player and a stranger do not wait.
      for (final id in ['p-a', 'p-host', 'p-nobody']) {
        expect(
          () => table.host.seatWaitingPlayer(id, 3),
          throwsStateError,
          reason: id,
        );
      }
      expect(() => table.host.seatWaitingPlayer('p-x', 4), throwsRangeError);
      await settle();

      expect(table.host.snapshot, same(snapshot));
      expect(table.host.seating, seating);
      expect(table.host.waitingPlayers, [playerOf('x'), playerOf('y')]);
      expect(x.messages, hasLength(count));
    });

    test('the same during a round, before the start and at a closed '
        'table: StateError, and nothing changes', () async {
      expect(() => table.host.seatWaitingPlayer('p-x', 3), throwsStateError);
      a = await table.join('a');
      session = table.start();
      await settle();
      x = await table.join('x');
      await table.playUntil([0, 1], (state) => state.phase == Phase.playing);
      final snapshot = table.host.snapshot!;
      expect(snapshot.state.phase, Phase.playing);

      expect(() => table.host.seatWaitingPlayer('p-x', 3), throwsStateError);

      expect(table.host.snapshot, same(snapshot));
      expect(table.host.waitingPlayers, [playerOf('x')]);
      expect(table.host.seating[3], isNull);
      expect(x.messages, hasLength(1));

      await table.playUntil([0, 1], (state) => state.phase == Phase.roundEnd);
      await table.host.close();
      expect(() => table.host.seatWaitingPlayer('p-x', 3), throwsStateError);
    });

    test('the same in the moment in which the session of the host player '
        'was disposed: StateError, and nothing changes', () async {
      await toRoundEnd();
      final seating = table.host.seating;
      final messages = x.messages.length;
      session.dispose();

      expect(() => table.host.seatWaitingPlayer('p-x', 3), throwsStateError);

      expect(table.host.waitingPlayers, [playerOf('x'), playerOf('y')]);
      expect(table.host.seating, seating);
      await settle();
      expect(x.messages, hasLength(messages));
    });
  });

  group('E03-REQ-26 the end of the table', () {
    test('the host player closes the table during a match: every joiner '
        'and every waiting player gets the message that the table has '
        'ended, and then the link closes', () async {
      final a = await table.join('a');
      final b = await table.join('b');
      table.start();
      await settle();
      final x = await table.join('x');
      expect(table.host.waitingPlayers, [playerOf('x')]);

      await table.host.close();
      await settle();

      for (final peer in [a, b, x]) {
        expect(peer.messages.last, const TableEnded(), reason: peer.id);
        expect(
          peer.messages.whereType<TableEnded>(),
          hasLength(1),
          reason: peer.id,
        );
        expect(peer.connected, isFalse, reason: peer.id);
      }
      expect(table.host.waitingPlayers, isEmpty);
    });

    test('the host player closes the open table: every joiner gets the '
        'message', () async {
      final a = await table.join('a');
      await table.host.close();
      await settle();
      expect(a.messages.last, const TableEnded());
      expect(a.connected, isFalse);
    });

    test('the match of the host stops on an error: every joiner and every '
        'waiting player gets the message, and the log has a line', () async {
      final now = DateTime.utc(2026, 12, 23, 10, 0, 7);
      final timed = OpenTable(clock: () => now);
      addTearDown(() => timed.host.close());
      final a = await timed.join('a');
      // The bot of seat 3 throws when the test says so.
      final boom = Completer<Move?>();
      final session = timed.start(
        botFactory: (spec) => spec.seed == randomSpec(3, 3).seed
            ? ScriptBot(spec, (_) => boom.future)
            : createBot(spec),
      );
      await settle();
      final x = await timed.join('x');
      expect(timed.host.waitingPlayers, [playerOf('x')]);
      var changes = 0;
      timed.host.addListener(() => changes++);

      boom.completeError(StateError('boom'));
      await settle();

      expect(session.failure, isStateError);
      // The player x waits no more.
      expect(changes, 1);
      for (final peer in [a, x]) {
        expect(peer.messages.last, const TableEnded(), reason: peer.id);
        expect(peer.connected, isFalse, reason: peer.id);
      }
      expect(
        timed.log.last,
        'table ended at 2026-12-23T10:00:07.000Z: the match stopped on an '
        'error',
      );
      expect(timed.host.waitingPlayers, isEmpty);
      // The match is over: no seat for a new player.
      final z = await timed.join('z');
      expect(z.messages, [const Refused(RefuseReason.tableFull)]);
      expect(timed.host.waitingPlayers, isEmpty);
      // The table is closed one time: no second message.
      await timed.host.close();
      await settle();
      expect(a.messages.whereType<TableEnded>(), hasLength(1));
    });

    test('a player whose link was gone when the match stopped on an error '
        'says hello: the phone gets the message that the table has ended, '
        'and no seat', () async {
      final a = await table.join('a');
      final boom = Completer<Move?>();
      final session = table.start(
        botFactory: (spec) => spec.seed == randomSpec(3, 3).seed
            ? ScriptBot(spec, (_) => boom.future)
            : createBot(spec),
      );
      await settle();
      await a.link.close();
      await settle();
      boom.completeError(StateError('boom'));
      await settle();
      expect(session.failure, isStateError);

      final a2 = Peer(table.link, 'new phone of a');
      await settle();
      a2.say(const Hello(playerId: 'p-a', playerName: 'A'));
      await settle();

      expect(a2.messages, [const TableEnded()]);
      expect(a2.connected, isFalse);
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
      // The seat has no link any more: it waits for its player
      // (E03-REQ-19).
      expect(session.view.stateVersion, 2);
      expect(session.view.holders[1], const HumanHolder('A', waiting: true));
      final count = a.messages.length;
      b.say(
        const Proposal(id: 1, stateVersion: 2, move: GrandTichuDecision(false)),
      );
      await settle();
      expect(b.answers, [const Answer.accepted(1)]);
      expect(b.snapshots.last.stateVersion, 3);
      expect(session.view.stateVersion, 3);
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

  group('story 4: the bots and the target points of the open table', () {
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
    const random = BotSpec(botId: RandomBot.id, seed: 9);

    test('E03-REQ-41, E03-REQ-40: a new table names no bot and no target '
        'points, and its seating message has neither', () async {
      expect(table.host.bots, isEmpty);
      expect(table.host.targetPoints, isNull);
      final a = await table.join('a');
      expect(a.seating.bots, isEmpty);
      expect(a.seating.targetPoints, isNull);
      expect(a.seating.toJson().containsKey('bots'), isFalse);
      expect(a.seating.toJson().containsKey('targetPoints'), isFalse);
    });

    test('E03-REQ-41: the host player chooses the bot of an empty seat: '
        'every joiner gets the seating with it, and the listeners are '
        'called', () async {
      final a = await table.join('a');
      final b = await table.join('b');
      var changes = 0;
      table.host.addListener(() => changes++);

      table.host.setBot(3, search);
      await settle();
      expect(table.host.bots, const {3: search});
      expect(changes, 1);
      final seating = table.host.seating;
      expect(
        a.seating,
        SeatingMessage(seating, yourSeat: 1, bots: const {3: search}),
      );
      expect(
        b.seating,
        SeatingMessage(seating, yourSeat: 2, bots: const {3: search}),
      );

      // Another bot takes its place.
      table.host.setBot(3, rules);
      await settle();
      expect(table.host.bots, const {3: rules});
      expect(a.seating.bots, const {3: rules});
      expect(changes, 2);

      // The same bot again: no message.
      final count = a.messages.length;
      table.host.setBot(3, rules);
      await settle();
      expect(a.messages, hasLength(count));
      expect(changes, 2);
      expect(() => table.host.bots[0] = rules, throwsUnsupportedError);
    });

    test('E03-REQ-40: the host player chooses the target points: every '
        'joiner gets the seating with them, and the listeners are '
        'called', () async {
      final a = await table.join('a');
      var changes = 0;
      table.host.addListener(() => changes++);

      table.host.setTargetPoints(500);
      await settle();
      expect(table.host.targetPoints, 500);
      expect(changes, 1);
      expect(
        a.seating,
        SeatingMessage(table.host.seating, yourSeat: 1, targetPoints: 500),
      );

      final count = a.messages.length;
      table.host.setTargetPoints(500);
      await settle();
      expect(a.messages, hasLength(count));
      expect(changes, 1);

      expect(() => table.host.setTargetPoints(0), throwsRangeError);
      expect(() => table.host.setTargetPoints(-250), throwsRangeError);
      expect(table.host.targetPoints, 500);
    });

    test('E03-REQ-41: a chosen bot stays with its seat number through '
        'joins, leaves and swaps', () async {
      for (final (seat, spec) in [rules, search, random, rules].indexed) {
        table.host.setBot(seat, spec);
      }
      table.host.setTargetPoints(250);
      // The seat of the host player has no bot now.
      expect(table.host.bots, const {1: search, 2: random, 3: rules});

      // A joiner takes seat 1: the bot of the seat is not in the message.
      final a = await table.join('a');
      expect(table.host.bots, const {2: random, 3: rules});
      expect(
        a.seating,
        SeatingMessage(
          table.host.seating,
          yourSeat: 1,
          bots: const {2: random, 3: rules},
          targetPoints: 250,
        ),
      );

      // A swap with an empty seat: seat 1 is empty and has its bot again,
      // seat 3 has the player.
      table.host.movePlayer(1, 3);
      await settle();
      expect(table.host.bots, const {1: search, 2: random});
      expect(a.seating.yourSeat, 3);
      expect(a.seating.bots, const {1: search, 2: random});
      expect(a.seating.targetPoints, 250);

      // The host player moves to seat 2: seat 0 shows its bot.
      table.host.movePlayer(0, 2);
      await settle();
      expect(table.host.bots, const {0: rules, 1: search});
      expect(a.seating.bots, const {0: rules, 1: search});

      // The joiner leaves: seat 3 has its bot of before.
      final b = await table.join('b');
      expect(b.seating.yourSeat, 0);
      expect(b.seating.bots, const {1: search});
      await a.link.close();
      await settle();
      expect(table.host.bots, const {1: search, 3: rules});
      expect(b.seating.bots, const {1: search, 3: rules});
      expect(b.seating.targetPoints, 250);
    });

    test('a bot for a held seat is kept for the time when the seat is '
        'empty, and no joiner hears of it before', () async {
      final a = await table.join('a');
      final count = a.messages.length;
      table.host.setBot(1, search);
      await settle();
      expect(table.host.bots, isEmpty);
      expect(a.messages, hasLength(count));
      await a.link.close();
      await settle();
      expect(table.host.bots, const {1: search});
    });

    test('E03-REQ-09: the match starts with the chosen bots and the chosen '
        'target points', () async {
      for (var seat = 0; seat < seatCount; seat++) {
        table.host.setBot(seat, seat == 2 ? random : rules);
      }
      table.host.setTargetPoints(250);
      final a = await table.join('a');
      final session = table.host.start(
        setup: MatchSetup(seed: 3, targetPoints: table.host.targetPoints!),
        bots: table.host.bots,
        botPace: Duration.zero,
      );
      await settle();
      expect(session.view.holders, const [
        HumanHolder('Q'),
        HumanHolder('A'),
        BotHolder(random),
        BotHolder(rules),
      ]);
      expect(session.view.view.targetPoints, 250);
      expect(a.snapshots.first.holders, session.view.holders);
    });

    test('a hello after the start gets the seating with the bots and the '
        'target points: a player that is back, and a player that '
        'waits', () async {
      table.host.setBot(2, random);
      table.host.setBot(3, rules);
      table.host.setTargetPoints(250);
      final a = await table.join('a');
      table.host.start(
        setup: const MatchSetup(seed: 3, targetPoints: 250),
        bots: table.host.bots,
        botPace: Duration.zero,
      );
      await settle();
      final expected = SeatingMessage(
        table.host.seating,
        yourSeat: 1,
        bots: const {2: random, 3: rules},
        targetPoints: 250,
      );

      await a.link.close();
      await settle();
      final back = Peer(table.link, 'a again');
      await settle();
      back.say(const Hello(playerId: 'p-a', playerName: 'A'));
      await settle();
      expect(back.seating, expected);

      final x = await table.join('x');
      expect(
        x.seating,
        SeatingMessage(
          table.host.seating,
          yourSeat: null,
          bots: const {2: random, 3: rules},
          targetPoints: 250,
        ),
      );
    });

    test('a hello with the player id of a seat at the open table gets the '
        'seating with the bots and the target points', () async {
      table.host.setBot(3, rules);
      table.host.setTargetPoints(500);
      await table.join('a');
      final again = Peer(table.link, 'a again');
      await settle();
      again.say(const Hello(playerId: 'p-a', playerName: 'A'));
      await settle();
      expect(again.messages, [
        SeatingMessage(
          table.host.seating,
          yourSeat: 1,
          bots: const {3: rules},
          targetPoints: 500,
        ),
      ]);
    });

    test('after the start and after the close the 2 choices throw a '
        'StateError; a seat out of range throws a RangeError', () async {
      expect(() => table.host.setBot(4, rules), throwsRangeError);
      expect(() => table.host.setBot(-1, rules), throwsRangeError);
      table.host.setBot(3, rules);
      table.host.setTargetPoints(500);
      await table.join('a');
      table.start();
      expect(() => table.host.setBot(3, random), throwsStateError);
      expect(() => table.host.setTargetPoints(250), throwsStateError);
      expect(table.host.bots[3], rules);
      expect(table.host.targetPoints, 500);

      final closed = OpenTable();
      await closed.host.close();
      expect(() => closed.host.setBot(3, random), throwsStateError);
      expect(() => closed.host.setTargetPoints(250), throwsStateError);
    });
  });

  group('story 5: the counts of the host', () {
    test('E03-REQ-54: a new table has no drop and no rejoin, and a joiner '
        'that leaves the open table is no drop', () async {
      expect((table.host.drops, table.host.rejoins), (0, 0));
      final a = await table.join('a');
      await a.link.close();
      await settle();
      await table.join('b');
      table.start();
      await settle();

      expect((table.host.drops, table.host.rejoins), (0, 0));
      expect(table.lines('the link to its player ended'), isEmpty);
    });

    test('E03-REQ-54: each drop and each rejoin of a running match counts '
        'one time: 2 drops and 1 rejoin', () async {
      final a = await table.join('a');
      final b = await table.join('b');
      table.start();
      await settle();

      await a.link.close();
      await settle();
      expect((table.host.drops, table.host.rejoins), (1, 0));

      final a2 = Peer(table.link, 'new phone of a');
      await settle();
      a2.say(const Hello(playerId: 'p-a', playerName: 'A'));
      await settle();
      expect((table.host.drops, table.host.rejoins), (1, 1));

      await b.link.close();
      await settle();
      expect((table.host.drops, table.host.rejoins), (2, 1));
      // The numbers are those of the log lines of E03-REQ-29.
      expect(table.lines('the link to its player ended'), hasLength(2));
      expect(table.lines('its player is back'), hasLength(1));
    });

    test('E03-REQ-54: a player that comes on a new link while the host '
        'still holds the old one counts as a drop and a rejoin: drops less '
        'rejoins is the number of seats with no link', () async {
      await table.join('a');
      table.start();
      await settle();

      final a2 = Peer(table.link, 'new phone of a');
      await settle();
      a2.say(const Hello(playerId: 'p-a', playerName: 'A'));
      await settle();

      expect((table.host.drops, table.host.rejoins), (1, 1));
      // The end of the old link changes no count.
      expect(table.lines('the link to its player ended'), isEmpty);
    });

    test('E03-REQ-54: a link that ends after the end of the match is no '
        'drop, and a hello after it is no rejoin', () async {
      final a = await table.join('a');
      table.start(targetPoints: 50);
      await table.playUntil([0, 1], (_) => false);
      expect(table.host.snapshot!.state.phase, Phase.matchEnd);

      await a.link.close();
      await settle();
      final a2 = Peer(table.link, 'new phone of a');
      await settle();
      a2.say(const Hello(playerId: 'p-a', playerName: 'A'));
      await settle();

      expect((table.host.drops, table.host.rejoins), (0, 0));
      expect(a2.messages.last, isA<SnapshotMessage>());
    });

    test('E03-REQ-54: the link of a waiting player that ends is no '
        'drop', () async {
      await table.join('a');
      table.start();
      await settle();
      final x = await table.join('x');
      expect(table.host.waitingPlayers, [playerOf('x')]);

      await x.link.close();
      await settle();

      expect(table.host.waitingPlayers, isEmpty);
      expect((table.host.drops, table.host.rejoins), (0, 0));
    });

    group('OKR-6 the time to 4 seated players', () {
      late DateTime now;
      late OpenTable timed;

      setUp(() {
        now = DateTime.utc(2026, 12, 24, 10, 0, 0);
        timed = OpenTable(clock: () => now);
        addTearDown(() => timed.host.close());
      });

      void pass(Duration time) => now = now.add(time);

      test('3 joiners are seated 38 s after the table opened: the time is '
          '38 s, before and after the start', () async {
        expect(timed.host.seatedAfter, isNull);
        pass(const Duration(seconds: 12));
        await timed.join('a');
        pass(const Duration(seconds: 20));
        await timed.join('b');
        expect(timed.host.seatedAfter, isNull);
        pass(const Duration(seconds: 6));
        await timed.join('c');
        expect(timed.host.seatedAfter, const Duration(seconds: 38));

        pass(const Duration(seconds: 30));
        timed.start();
        await settle();
        expect(timed.host.seatedAfter, const Duration(seconds: 38));
      });

      test('a table that starts with a bot has no such time', () async {
        pass(const Duration(seconds: 5));
        await timed.join('a');
        await timed.join('b');
        pass(const Duration(seconds: 5));
        timed.start();
        await settle();

        expect(timed.host.seatedAfter, isNull);
      });

      test('the first moment with 4 players counts: a player who leaves '
          'and comes back later changes nothing', () async {
        pass(const Duration(seconds: 9));
        await timed.join('a');
        await timed.join('b');
        final c = await timed.join('c');
        pass(const Duration(seconds: 9));
        await c.link.close();
        await settle();
        pass(const Duration(seconds: 9));
        await timed.join('d');

        expect(timed.host.seatedAfter, const Duration(seconds: 9));
        timed.start();
        expect(timed.host.seatedAfter, const Duration(seconds: 9));
      });

      test('4 players were seated, one left, and the match starts with a '
          'bot in that seat: no time', () async {
        pass(const Duration(seconds: 9));
        await timed.join('a');
        await timed.join('b');
        final c = await timed.join('c');
        expect(timed.host.seatedAfter, const Duration(seconds: 9));
        await c.link.close();
        await settle();
        timed.start();
        await settle();

        expect(timed.host.seatedAfter, isNull);
      });

      test('a player who gets the seat of a bot between rounds makes no '
          'time: the 4 players were not seated before the start', () async {
        await timed.join('a');
        await timed.join('b');
        timed.start();
        await settle();
        await timed.join('x');
        await timed.playUntil([
          0,
          1,
          2,
        ], (state) => state.phase == Phase.roundEnd);
        pass(const Duration(seconds: 50));
        timed.host.seatWaitingPlayer('p-x', 3);
        await settle();

        expect(timed.host.seating.emptySeats, isEmpty);
        expect(timed.host.seatedAfter, isNull);
      });
    });

    test('E03-REQ-57: the match ends with its result while 2 players wait '
        'for a seat: each of them gets the message that the table has '
        'ended, its link ends, and the listeners are called; the seated '
        'joiner keeps its link and the result', () async {
      final a = await table.join('a');
      table.start(targetPoints: 50);
      await settle();
      final x = await table.join('x');
      final y = await table.join('y');
      expect(table.host.waitingPlayers, [playerOf('x'), playerOf('y')]);
      var changes = 0;
      table.host.addListener(() => changes++);

      await table.playUntil([0, 1], (_) => false);
      await settle();

      expect(table.host.snapshot!.state.phase, Phase.matchEnd);
      expect(table.host.waitingPlayers, isEmpty);
      expect(changes, 1);
      for (final peer in [x, y]) {
        expect(peer.messages.last, const TableEnded(), reason: peer.id);
        expect(peer.connected, isFalse, reason: peer.id);
      }
      expect(a.connected, isTrue);
      expect(a.messages.whereType<TableEnded>(), isEmpty);
      expect(a.snapshots.last.state.phase, Phase.matchEnd);
      // The table is closed one time for the seated joiner.
      await table.host.close();
      await settle();
      expect(a.messages.whereType<TableEnded>(), hasLength(1));
      expect(x.messages.whereType<TableEnded>(), hasLength(1));
    });

    test('a match that ends with no waiting player calls no listener and '
        'sends no message', () async {
      final a = await table.join('a');
      table.start(targetPoints: 50);
      await settle();
      var changes = 0;
      table.host.addListener(() => changes++);

      await table.playUntil([0, 1], (_) => false);
      await settle();

      expect(changes, 0);
      expect(a.messages.whereType<TableEnded>(), isEmpty);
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

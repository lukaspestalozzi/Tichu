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

const anna = TablePlayer(id: 'p-anna', name: 'Anna');
const ben = TablePlayer(id: 'p-ben', name: 'Ben');
const hostPlayer = TablePlayer(id: 'p-host', name: 'Q');

/// A host with no table behind it: the host end of the link. A test says
/// what the host sends.
class FakeHost {
  FakeHost() {
    link.events.listen((event) {
      switch (event) {
        case PeerConnected(:final peerId):
          events.add('connected $peerId');
        case PeerDisconnected(:final peerId):
          events.add('disconnected $peerId');
        case MessageReceived(:final message):
          messages.add(TableMessage.fromBytes(message));
      }
    });
  }

  final link = MemoryLink();
  final events = <String>[];

  /// Every message of the joiner, oldest first.
  final messages = <TableMessage>[];

  void say(TableMessage message, [String peer = 'a']) =>
      raw(message.toBytes(), peer);

  void raw(Uint8List bytes, [String peer = 'a']) =>
      unawaited(link.send(peer, bytes));

  List<Proposal> get proposals => [...messages.whereType<Proposal>()];
}

/// The table snapshots of a short match of 4 random bots with the holders
/// of a table of 2 players and 2 bots: the state version of each one is
/// its index.
Future<List<TableSnapshot>> someSnapshots() async {
  final snapshots = <TableSnapshot>[];
  await runMatch(
    setup: shortMatch(9),
    drivers: randomDrivers(9),
    maxRounds: 1,
    onSnapshot: (snapshot) => snapshots.add(
      TableSnapshot(
        stateVersion: snapshot.stateVersion,
        state: snapshot.state,
        holders: [
          const HumanHolder('Q'),
          const HumanHolder('Anna'),
          snapshot.holders[2],
          snapshot.holders[3],
        ],
      ),
    ),
  );
  return snapshots;
}

void expectSameView(SessionView actual, SessionView expected) {
  expect(actual.stateVersion, expected.stateVersion);
  expect(actual.seat, expected.seat);
  expect(actual.view, expected.view);
  expect(actual.holders, expected.holders);
  expect(actual.legalMoves, expected.legalMoves);
  expect(actual.mustAct, expected.mustAct);
}

/// Plays the seat of [session] with the moves of a random bot: one move
/// for each view in which the match waits for the seat.
class RandomPlayer {
  RandomPlayer(this.session, int seed)
    : _brain = RandomBot(BotSpec(botId: RandomBot.id, seed: seed)) {
    session.addListener(_act);
    _act();
  }

  final GameSession session;
  final RandomBot _brain;
  final answers = <(Move, RejectReason?)>[];
  bool _busy = false;

  Future<void> _act() async {
    if (_busy || !session.view.mustAct) return;
    _busy = true;
    final move = await _brain.chooseMove(
      BotRequest(
        view: session.view.view,
        mustAct: true,
        budget: const Duration(seconds: 1),
      ),
    );
    final reason = await session.send(move!);
    answers.add((move, reason));
    _busy = false;
    unawaited(_act());
  }
}

/// Fake time for the timer of a lost table: a timer fires when the test
/// says so.
class FakeTimers {
  /// The timers that run, oldest first.
  final running = <FakeTimer>[];

  Timer create(Duration duration, void Function() callback) {
    final timer = FakeTimer(this, duration, callback);
    running.add(timer);
    return timer;
  }
}

class FakeTimer implements Timer {
  FakeTimer(this._timers, this.duration, this._callback);

  final FakeTimers _timers;
  final Duration duration;
  final void Function() _callback;

  /// The time of the timer has passed.
  void fire() {
    expect(_timers.running.remove(this), isTrue);
    _callback();
  }

  @override
  void cancel() => _timers.running.remove(this);

  @override
  bool get isActive => _timers.running.contains(this);

  @override
  int get tick => 0;
}

/// The failure of a joiner or a session whose table is closed for
/// [reason].
Matcher isTableClosed(TableClosedReason reason) =>
    isA<TableClosed>().having((closed) => closed.reason, 'reason', reason);

void main() {
  late final List<TableSnapshot> snapshots;
  late FakeHost host;
  late TableJoiner joiner;
  late FakeTimers timers;
  final log = <String>[];
  var changes = 0;

  setUpAll(() async {
    snapshots = await someSnapshots();
  });

  /// A joiner whose link to the fake host is there.
  setUp(() async {
    host = FakeHost();
    timers = FakeTimers();
    log.clear();
    changes = 0;
    joiner = TableJoiner(
      link: host.link.join('a'),
      playerId: anna.id,
      playerName: anna.name,
      createTimer: timers.create,
      log: log.add,
    )..addListener(() => changes++);
    addTearDown(joiner.close);
    await settle();
  });

  final seating = Seating([hostPlayer, anna, null, null]);

  /// Seats the joiner at seat 1 and starts the match with the snapshot of
  /// [version].
  Future<RemoteGameSession> started([int version = 0]) async {
    host
      ..say(SeatingMessage(seating, yourSeat: 1))
      ..say(SnapshotMessage(snapshots[version]));
    await settle();
    return joiner.session!;
  }

  group('table joiner before the match', () {
    test('the first message of a joiner is a hello with its versions, its '
        'player id and its name', () {
      expect(host.messages, [
        const Hello(playerId: 'p-anna', playerName: 'Anna'),
      ]);
      final hello = host.messages.single as Hello;
      expect(hello.protocolVersion, tableProtocolVersion);
      expect(hello.engineSchema, engineSchemaVersion);
      expect(hello.tableSchema, tableSchemaVersion);
      expect(joiner.connected, isTrue);
      expect(joiner.seating, isNull);
      expect(joiner.seat, isNull);
      expect(joiner.refusal, isNull);
      expect(joiner.session, isNull);
      expect(joiner.failure, isNull);
      expect(changes, 1);
    });

    test('a joiner on a link that is connected already says hello at '
        'once, one time', () async {
      final other = FakeHost();
      final end = other.link.join('a');
      final events = <LinkEvent>[];
      // The event of the connection arrives before the joiner listens.
      final early = end.events.listen(events.add);
      await settle();
      expect(end.peers, {'host'});
      await early.cancel();
      // A link gives its events to one listener: this test hands the
      // joiner an end whose first event is gone.
      final relisten = _Relisten(end);
      final late = TableJoiner(link: relisten, playerId: 'p', playerName: 'n');
      addTearDown(late.close);
      await settle();
      expect(other.messages, [const Hello(playerId: 'p', playerName: 'n')]);
      expect(late.connected, isTrue);

      // The event of the connection comes after all: no second hello.
      relisten.add(const PeerConnected('host'));
      await settle();
      expect(other.messages, [const Hello(playerId: 'p', playerName: 'n')]);
      expect(late.connected, isTrue);
    });

    test('E03-REQ-07: each seating of the host is the seating of the '
        'joiner, with its own seat', () async {
      host.say(SeatingMessage(seating, yourSeat: 1));
      await settle();
      expect(joiner.seating, seating);
      expect(joiner.seat, 1);
      expect(changes, 2);

      final next = Seating([ben, hostPlayer, null, anna]);
      host.say(SeatingMessage(next, yourSeat: 3));
      await settle();
      expect(joiner.seating, next);
      expect(joiner.seat, 3);
      expect(changes, 3);
      expect(joiner.session, isNull);
    });

    test('E03-REQ-40, E03-REQ-41: the joiner has the bots and the target '
        'points of the newest seating message', () async {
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
      expect(joiner.bots, isEmpty);
      expect(joiner.targetPoints, isNull);

      host.say(
        SeatingMessage(
          seating,
          yourSeat: 1,
          bots: const {2: rules, 3: search},
          targetPoints: 500,
        ),
      );
      await settle();
      expect(joiner.bots, const {2: rules, 3: search});
      expect(joiner.targetPoints, 500);
      expect(changes, 2);
      expect(() => joiner.bots[2] = search, throwsUnsupportedError);

      // The host player changes a level and the target points.
      host.say(
        SeatingMessage(
          seating,
          yourSeat: 1,
          bots: const {2: search, 3: search},
          targetPoints: 250,
        ),
      );
      await settle();
      expect(joiner.bots, const {2: search, 3: search});
      expect(joiner.targetPoints, 250);
      expect(changes, 3);

      // A host that names neither, as the link test: the joiner has none.
      host.say(SeatingMessage(seating, yourSeat: 1));
      await settle();
      expect(joiner.bots, isEmpty);
      expect(joiner.targetPoints, isNull);
    });

    test('a refusal: the joiner holds the reason', () async {
      host.say(const Refused(RefuseReason.tableFull));
      unawaited(host.link.disconnect('a'));
      await settle();
      expect(joiner.refusal, RefuseReason.tableFull);
      expect(joiner.connected, isFalse);
      expect(joiner.seat, isNull);
      expect(joiner.failure, isNull);
      // One call for the refusal and one for the end of the link.
      expect(changes, 3);
    });

    test('a removed listener is not called, and close ends the link', () async {
      var calls = 0;
      void listener() => calls++;
      joiner
        ..addListener(listener)
        ..removeListener(listener);
      host.say(SeatingMessage(seating, yourSeat: 1));
      await settle();
      expect(calls, 0);

      await joiner.close();
      await settle();
      expect(host.events, ['connected a', 'disconnected a']);
      expect(joiner.connected, isFalse);
      await joiner.close();
    });

    test('the session exists once the first snapshot arrives, with the '
        'seat of the newest seating', () async {
      host
        ..say(
          SeatingMessage(Seating([hostPlayer, null, null, anna]), yourSeat: 3),
        )
        ..say(SeatingMessage(seating, yourSeat: 1));
      await settle();
      expect(joiner.session, isNull);
      final before = changes;

      host.say(SnapshotMessage(snapshots[0]));
      await settle();

      final session = joiner.session!;
      expect(changes, before + 1);
      expect(session.seat, 1);
      expectSameView(session.view, SessionView.of(snapshots[0], 1));
      expect(session.view.holders[1], const HumanHolder('Anna'));
      // The joiner does not run the bots.
      expect(session.botReport, isNull);
      expect(session.failure, isNull);
    });
  });

  group('remote game session', () {
    test('E03-REQ-11: a snapshot with a higher state version: the session '
        'publishes the seat view of its seat', () async {
      final session = await started();
      final seen = <int>[];
      session.addListener(() => seen.add(session.view.stateVersion));

      for (final version in [1, 2, 3, 7]) {
        host.say(SnapshotMessage(snapshots[version]));
      }
      await settle();

      expect(seen, [1, 2, 3, 7]);
      expectSameView(session.view, SessionView.of(snapshots[7], 1));
      // The view holds nothing that the seat may not see.
      expect(session.view.view, viewFor(snapshots[7].state, 1));
      expect(session.view.view.hand, snapshots[7].state.hands[1]);
    });

    test('E03-REQ-12: snapshots with the versions 5, 4 and 5: the view '
        'stays at 5, and no listener is called for the 2 late ones', () async {
      final session = await started();
      var calls = 0;
      session.addListener(() => calls++);

      host.say(SnapshotMessage(snapshots[5]));
      await settle();
      expect(session.view.stateVersion, 5);
      expect(calls, 1);
      final view = session.view;

      // The second one has the version 5 and another game state: the
      // session does not look at it.
      host
        ..say(SnapshotMessage(snapshots[4]))
        ..say(
          SnapshotMessage(
            TableSnapshot(
              stateVersion: 5,
              state: snapshots[6].state,
              holders: snapshots[6].holders,
            ),
          ),
        );
      await settle();

      expect(session.view, same(view));
      expect(calls, 1);
      expect(session.failure, isNull);
    });

    test('E03-REQ-13: a move of the player goes to the host as a proposal '
        'with the state version of the view', () async {
      final session = await started(3);
      const move = GrandTichuDecision(true);

      final answer = session.send(move);
      // Sending is asynchronous: nothing has changed.
      expect(session.view.stateVersion, 3);
      await settle();

      expect(host.proposals, [
        const Proposal(id: 0, stateVersion: 3, move: move),
      ]);
      // The session waits for the host and changes nothing itself.
      expect(session.view.stateVersion, 3);
      var done = false;
      unawaited(answer.whenComplete(() => done = true));
      await settle();
      expect(done, isFalse);
    });

    test('E03-REQ-13, AD-6: an accepted move: the new snapshot and then '
        'the answer; send completes with null after the new view', () async {
      final session = await started(3);
      final order = <String>[];
      session.addListener(() => order.add('view ${session.view.stateVersion}'));

      unawaited(
        session.send(const GrandTichuDecision(false)).then((reason) {
          order.add('answer $reason at ${session.view.stateVersion}');
        }),
      );
      await settle();
      host
        ..say(SnapshotMessage(snapshots[4]))
        ..say(const Answer.accepted(0));
      await settle();

      expect(order, ['view 4', 'answer null at 4']);
    });

    test('E03-REQ-14: a rejected move: send completes with the reason of '
        'the engine of the host, and the view stays', () async {
      final session = await started(3);
      var calls = 0;
      session.addListener(() => calls++);
      final view = session.view;

      final answer = session.send(const Pass());
      await settle();
      host.say(const Answer.rejected(0, RejectReason.wrongPhase));

      expect(await answer, RejectReason.wrongPhase);
      expect(session.view, same(view));
      expect(calls, 0);
    });

    test('E03-REQ-15: a stale proposal: the session sends the move again '
        'with the version of its newest view, and send completes as for a '
        'local player', () async {
      final session = await started(3);
      const move = GrandTichuDecision(false);
      var done = false;
      final answer = session.send(move)..whenComplete(() => done = true);
      await settle();

      // The table of the host went on before the proposal arrived.
      host
        ..say(SnapshotMessage(snapshots[4]))
        ..say(SnapshotMessage(snapshots[5]))
        ..say(const Answer.stale(0));
      await settle();

      expect(done, isFalse);
      expect(host.proposals, [
        const Proposal(id: 0, stateVersion: 3, move: move),
        const Proposal(id: 1, stateVersion: 5, move: move),
      ]);

      // Stale again, then accepted.
      host
        ..say(SnapshotMessage(snapshots[6]))
        ..say(const Answer.stale(1));
      await settle();
      expect(
        host.proposals.last,
        const Proposal(id: 2, stateVersion: 6, move: move),
      );
      host
        ..say(SnapshotMessage(snapshots[7]))
        ..say(const Answer.accepted(2));
      expect(await answer, isNull);
      expect(session.view.stateVersion, 7);

      // And a rejection after a stale answer.
      final second = session.send(move);
      await settle();
      host
        ..say(SnapshotMessage(snapshots[8]))
        ..say(const Answer.stale(3));
      await settle();
      host.say(const Answer.rejected(4, RejectReason.alreadyDecided));
      expect(await second, RejectReason.alreadyDecided);
    });

    test('the moves of several calls reach the host one after the '
        'other', () async {
      final session = await started(3);
      final answers = [
        session.send(const GrandTichuDecision(false)),
        session.send(const CallTichu()),
        session.send(const Pass()),
      ];
      await settle();
      // One proposal is with the host.
      expect(host.proposals, hasLength(1));

      host
        ..say(SnapshotMessage(snapshots[4]))
        ..say(const Answer.accepted(0));
      await settle();
      expect(host.proposals, hasLength(2));
      expect(
        host.proposals.last,
        const Proposal(id: 1, stateVersion: 4, move: CallTichu()),
      );

      host.say(const Answer.rejected(1, RejectReason.tichuTooLate));
      await settle();
      expect(
        host.proposals.last,
        const Proposal(id: 2, stateVersion: 4, move: Pass()),
      );
      host
        ..say(SnapshotMessage(snapshots[5]))
        ..say(const Answer.accepted(2));

      expect(await Future.wait(answers), [
        null,
        RejectReason.tichuTooLate,
        null,
      ]);
    });

    test('dispose: no listener is called again, and send throws', () async {
      final session = await started(3);
      var calls = 0;
      session.addListener(() => calls++);
      var done = false;
      unawaited(session.send(const Pass()).whenComplete(() => done = true));
      await settle();

      session.dispose();
      host
        ..say(SnapshotMessage(snapshots[4]))
        ..say(const Answer.accepted(0));
      await settle();

      expect(calls, 0);
      expect(done, isFalse);
      expect(session.view.stateVersion, 3);
      expect(() => session.send(const Pass()), throwsStateError);
      // The session does not own the link: the joiner is still at the
      // table.
      expect(joiner.connected, isTrue);
      expect(joiner.failure, isNull);
      session.dispose();
    });

    test('a move while the link to the host is gone waits', () async {
      final session = await started(3);
      unawaited(host.link.disconnect('a'));
      await settle();
      expect(joiner.connected, isFalse);

      var done = false;
      unawaited(session.send(const Pass()).whenComplete(() => done = true));
      await settle();
      expect(done, isFalse);
      expect(session.failure, isNull);
    });
  });

  group('E03-REQ-16 a joiner that cannot read a message of the host', () {
    final unreadable = <String, Uint8List Function()>{
      'random bytes': () => Uint8List.fromList([0, 159, 146, 150, 255, 7]),
      'valid JSON of an unknown type': () =>
          utf8.encode('{"protocolVersion":1,"type":"dance"}'),
      'a message that only a joiner sends': () =>
          const Hello(playerId: 'p', playerName: 'n').toBytes(),
      'a snapshot of another protocol version': () => utf8.encode(
        jsonEncode({
          ...SnapshotMessage(snapshots[1]).toJson(),
          'protocolVersion': 2,
        }),
      ),
    };

    for (final MapEntry(key: what, value: bytes) in unreadable.entries) {
      test('$what before the match: the joiner has the failure and closes '
          'its end of the link', () async {
        host.say(SeatingMessage(seating, yourSeat: 1));
        await settle();
        final before = changes;

        host.raw(bytes());
        await settle();

        expect(joiner.failure, isFormatException);
        expect(joiner.session, isNull);
        expect(joiner.connected, isFalse);
        expect(changes, before + 1);
        expect(host.events.last, 'disconnected a');
        expect(log, hasLength(1));
      });

      test('$what during the match: the session has the failure and '
          'calls its listeners', () async {
        final session = await started(3);
        var calls = 0;
        session.addListener(() => calls++);
        var done = false;
        unawaited(session.send(const Pass()).whenComplete(() => done = true));
        await settle();

        host.raw(bytes());
        await settle();

        expect(session.failure, isFormatException);
        expect(joiner.failure, isNull);
        expect(calls, 1);
        expect(joiner.connected, isFalse);
        expect(host.events.last, 'disconnected a');
        // The move that waited gets no answer, and a new one gets an error.
        expect(done, isFalse);
        await expectLater(session.send(const Pass()), throwsStateError);
        // The view stays as it was.
        expect(session.view.stateVersion, 3);
        // The app leaves the table: the session is disposed.
        await joiner.close();
        expect(() => session.send(const Pass()), throwsStateError);
      });
    }

    /// A snapshot that the decoder reads and the rules cannot reach: the
    /// phase `playing` with no seat at turn.
    TableSnapshot noTurn(int from) {
      final snapshot = snapshots
          .skip(from)
          .firstWhere((snapshot) => snapshot.state.phase == Phase.playing);
      final json = jsonDecode(jsonEncode(snapshot.toJson())) as Map;
      (json['state'] as Map)['turn'] = null;
      return TableSnapshot.fromJson(json);
    }

    test('a snapshot with a game state that the engine cannot show, as '
        'the first one: the joiner has the failure and closes its end of '
        'the link', () async {
      host.say(SeatingMessage(seating, yourSeat: 1));
      await settle();

      host.say(SnapshotMessage(noTurn(0)));
      await settle();

      expect(joiner.failure, isFormatException);
      expect(joiner.session, isNull);
      expect(joiner.connected, isFalse);
      expect(host.events.last, 'disconnected a');
      expect(log, hasLength(1));
    });

    test('a snapshot with a game state that the engine cannot show, '
        'during the match: the session has the failure and keeps its '
        'view', () async {
      final session = await started(3);
      var calls = 0;
      session.addListener(() => calls++);

      host.say(SnapshotMessage(noTurn(4)));
      await settle();

      expect(session.failure, isFormatException);
      expect(calls, 1);
      expect(session.view.stateVersion, 3);
      expect(joiner.connected, isFalse);
      expect(host.events.last, 'disconnected a');
      expect(log, hasLength(1));
    });

    test('a message that has no place before the match', () async {
      for (final message in [
        SnapshotMessage(snapshots[0]),
        const Answer.accepted(0),
      ]) {
        final other = FakeHost();
        final early = TableJoiner(
          link: other.link.join('a'),
          playerId: 'p',
          playerName: 'n',
        );
        addTearDown(early.close);
        await settle();
        other.say(message);
        await settle();
        expect(early.failure, isFormatException, reason: '$message');
        expect(early.session, isNull);
        expect(other.events.last, 'disconnected a');
      }
    });

    test('a message that has no place during the match', () async {
      Future<void> check(
        String what,
        Future<void> Function(RemoteGameSession session, FakeHost host) act,
      ) async {
        final other = FakeHost();
        final late = TableJoiner(
          link: other.link.join('a'),
          playerId: 'p',
          playerName: 'n',
        );
        addTearDown(late.close);
        await settle();
        other
          ..say(SeatingMessage(seating, yourSeat: 1))
          ..say(SnapshotMessage(snapshots[3]));
        await settle();
        final session = late.session!;
        await act(session, other);
        await settle();
        expect(session.failure, isFormatException, reason: what);
        expect(session.view.stateVersion, 3, reason: what);
      }

      await check('a seating that names another seat', (session, host) async {
        host.say(
          SeatingMessage(Seating([hostPlayer, null, null, anna]), yourSeat: 3),
        );
      });
      await check('a seating with no seat', (session, host) async {
        host.say(SeatingMessage(seating, yourSeat: null));
      });
      await check('an answer with no proposal', (session, host) async {
        host.say(const Answer.accepted(0));
      });
      await check('an answer to another proposal', (session, host) async {
        unawaited(session.send(const Pass()));
        await settle();
        host.say(const Answer.rejected(1, RejectReason.wrongPhase));
      });
      await check('accepted with no new snapshot', (session, host) async {
        unawaited(session.send(const GrandTichuDecision(false)));
        await settle();
        host.say(const Answer.accepted(0));
      });
      await check('stale with no new snapshot', (session, host) async {
        unawaited(session.send(const GrandTichuDecision(false)));
        await settle();
        host.say(const Answer.stale(0));
      });
    });
  });

  group('E03-REQ-27 a joiner with no link to the host', () {
    test('the link to the host breaks: the joiner is not connected, and a '
        'timer of 60 s runs', () async {
      final session = await started(3);
      final before = changes;

      host.link.drop('a');
      await settle();

      expect(joiner.connected, isFalse);
      expect(changes, before + 1);
      expect(timers.running.single.duration, const Duration(seconds: 60));
      expect(joiner.failure, isNull);
      expect(session.failure, isNull);
      expect(log, isEmpty);
    });

    test('the timer fires: the joiner and its session report the table as '
        'lost, the joiner closes its end of the link, and the session '
        'takes no move', () async {
      final session = await started(3);
      var calls = 0;
      session.addListener(() => calls++);
      var done = false;
      unawaited(session.send(const Pass()).whenComplete(() => done = true));
      await settle();
      host.link.drop('a');
      await settle();
      final before = changes;

      timers.running.single.fire();
      await settle();

      expect(joiner.failure, isTableClosed(TableClosedReason.lost));
      expect(session.failure, same(joiner.failure));
      expect(joiner.failure, isA<Exception>());
      expect(calls, 1);
      expect(changes, before + 1);
      expect(log, hasLength(1));
      // The end of the joiner is closed: nothing is there to connect.
      expect(() => host.link.reconnect('a'), throwsStateError);
      expect(joiner.connected, isFalse);
      expect(timers.running, isEmpty);
      // The move that waited gets no answer, and a new one gets an error.
      expect(done, isFalse);
      await expectLater(session.send(const Pass()), throwsStateError);
      expect(session.view.stateVersion, 3);
    });

    test('a joiner that the host refused before a seating: no timer runs, '
        'and the joiner keeps the reason', () async {
      host.say(const Refused(RefuseReason.tableFull));
      unawaited(host.link.disconnect('a'));
      await settle();

      expect(joiner.connected, isFalse);
      expect(timers.running, isEmpty);
      expect(joiner.refusal, RefuseReason.tableFull);
      expect(joiner.failure, isNull);
    });

    test('the same before the match: the joiner reports the table as '
        'lost', () async {
      host.say(SeatingMessage(seating, yourSeat: 1));
      await settle();
      host.link.drop('a');
      await settle();

      timers.running.single.fire();
      await settle();

      expect(joiner.failure, isTableClosed(TableClosedReason.lost));
      expect(joiner.session, isNull);
      expect(() => host.link.reconnect('a'), throwsStateError);
    });

    test('the joiner takes the time from the caller', () async {
      final other = FakeHost();
      final short = TableJoiner(
        link: other.link.join('a'),
        playerId: 'p',
        playerName: 'n',
        lostAfter: const Duration(milliseconds: 20),
      );
      addTearDown(short.close);
      await settle();
      other.link.drop('a');
      await settle();
      expect(short.failure, isNull);

      await Future<void>.delayed(const Duration(milliseconds: 60));

      expect(short.failure, isTableClosed(TableClosedReason.lost));
    });

    test('the link comes back before the timer fires: the timer is '
        'cancelled, the joiner says hello again, and nothing is '
        'lost', () async {
      final session = await started(3);
      host.link.drop('a');
      await settle();
      final timer = timers.running.single;
      final before = changes;

      host.link.reconnect('a');
      await settle();

      expect(timers.running, isEmpty);
      expect(timer.isActive, isFalse);
      expect(joiner.connected, isTrue);
      expect(changes, before + 1);
      expect(host.messages, [
        const Hello(playerId: 'p-anna', playerName: 'Anna'),
        const Hello(playerId: 'p-anna', playerName: 'Anna'),
      ]);
      expect(joiner.failure, isNull);
      expect(session.failure, isNull);
      expect(joiner.session, same(session));

      // The host gives the seat back: the seating and the snapshot of the
      // rejoin.
      host
        ..say(SeatingMessage(seating, yourSeat: 1))
        ..say(SnapshotMessage(snapshots[5]));
      await settle();
      expect(session.failure, isNull);
      expect(session.view.stateVersion, 5);
      expect(joiner.seat, 1);

      // A second break has a timer of its own.
      host.link.drop('a');
      await settle();
      expect(timers.running, hasLength(1));
      await joiner.close();
      expect(timers.running, isEmpty);
    });

    test('a refusal after the joiner had a seating: the table is lost at '
        'once', () async {
      final session = await started(3);
      host.link.drop('a');
      await settle();
      host.link.reconnect('a');
      await settle();

      host.say(const Refused(RefuseReason.tableFull));
      await settle();

      expect(joiner.failure, isTableClosed(TableClosedReason.lost));
      expect(session.failure, same(joiner.failure));
      expect(joiner.connected, isFalse);
      expect(host.events.last, 'disconnected a');
      expect(timers.running, isEmpty);

      // The same for a joiner with a seat and no session.
      final other = FakeHost();
      final seated = TableJoiner(
        link: other.link.join('a'),
        playerId: 'p',
        playerName: 'n',
      );
      addTearDown(seated.close);
      await settle();
      other
        ..say(SeatingMessage(seating, yourSeat: 1))
        ..say(const Refused(RefuseReason.versionMismatch));
      await settle();
      expect(seated.failure, isTableClosed(TableClosedReason.lost));
      expect(seated.refusal, isNull);
    });
  });

  group('E03-REQ-26 the host ends the table', () {
    test('the message "table ended" during the match: the joiner and its '
        'session report the table as ended by the host, and the joiner '
        'closes its end of the link', () async {
      final session = await started(3);
      var calls = 0;
      session.addListener(() => calls++);
      var done = false;
      unawaited(session.send(const Pass()).whenComplete(() => done = true));
      await settle();
      final before = changes;

      host.say(const TableEnded());
      await settle();

      expect(joiner.failure, isTableClosed(TableClosedReason.endedByHost));
      expect(session.failure, same(joiner.failure));
      expect('${joiner.failure}', contains('endedByHost'));
      expect(calls, 1);
      expect(changes, before + 1);
      expect(joiner.connected, isFalse);
      expect(host.events.last, 'disconnected a');
      expect(log, hasLength(1));
      expect(timers.running, isEmpty);
      expect(done, isFalse);
      await expectLater(session.send(const Pass()), throwsStateError);
    });

    test('the same before the match, and for a player that waits for a '
        'seat', () async {
      host.say(const TableEnded());
      await settle();
      expect(joiner.failure, isTableClosed(TableClosedReason.endedByHost));
      expect(joiner.session, isNull);
      expect(host.events.last, 'disconnected a');

      final other = FakeHost();
      final waiting = TableJoiner(
        link: other.link.join('a'),
        playerId: 'p',
        playerName: 'n',
      );
      addTearDown(waiting.close);
      await settle();
      other
        ..say(SeatingMessage(seating, yourSeat: null))
        ..say(const TableEnded());
      await settle();
      expect(waiting.failure, isTableClosed(TableClosedReason.endedByHost));
    });
  });

  group('E03-REQ-23 a move with no answer at a break of the link', () {
    const move = GrandTichuDecision(false);

    /// The link breaks and comes back, and the joiner has said hello
    /// again.
    Future<void> breakAndRestore() async {
      host.link.drop('a');
      await settle();
      expect(joiner.connected, isFalse);
      host.link.reconnect('a');
      await settle();
      expect(joiner.connected, isTrue);
      expect(host.messages.last, isA<Hello>());
    }

    test('a listener sends a move on the view of the rejoin: the move goes '
        'to the host', () async {
      final session = await started(3);
      await breakAndRestore();
      host.say(SeatingMessage(seating, yourSeat: 1));
      await settle();
      Future<RejectReason?>? answer;
      session.addListener(() => answer ??= session.send(move));

      host.say(SnapshotMessage(snapshots[5]));
      await settle();

      expect(host.proposals, [
        const Proposal(id: 0, stateVersion: 5, move: move),
      ]);
      host
        ..say(SnapshotMessage(snapshots[6]))
        ..say(const Answer.accepted(0));
      expect(await answer, isNull);
      expect(session.view.stateVersion, 6);
    });

    test('a proposal that is with the host when the link breaks: the '
        'session does not send the move again, and send completes with '
        'null when the session shows the snapshot of the rejoin', () async {
      final session = await started(3);
      final order = <String>[];
      session.addListener(() => order.add('view ${session.view.stateVersion}'));
      unawaited(
        session.send(move).then((reason) {
          order.add('answer $reason at ${session.view.stateVersion}');
        }),
      );
      // A second move waits behind it.
      unawaited(
        session.send(const CallTichu()).then((reason) {
          order.add('answer $reason at ${session.view.stateVersion}');
        }),
      );
      await settle();
      expect(host.proposals, [
        const Proposal(id: 0, stateVersion: 3, move: move),
      ]);

      await breakAndRestore();
      expect(order, isEmpty);
      host.say(SeatingMessage(seating, yourSeat: 1));
      await settle();
      expect(order, isEmpty);
      host.say(SnapshotMessage(snapshots[5]));
      await settle();

      expect(order, ['view 5', 'answer null at 5', 'answer null at 5']);
      // No move went out again.
      expect(host.proposals, hasLength(1));
      expect(session.failure, isNull);

      // The player moves again on the view of the rejoin.
      final next = session.send(move);
      await settle();
      expect(
        host.proposals.last,
        const Proposal(id: 1, stateVersion: 5, move: move),
      );
      host
        ..say(SnapshotMessage(snapshots[6]))
        ..say(const Answer.accepted(1));
      expect(await next, isNull);
    });

    test('send while the link is gone, and send before the snapshot of the '
        'rejoin: dropped moves too', () async {
      final session = await started(3);
      host.link.drop('a');
      await settle();
      final answers = <RejectReason?>[];
      var done = 0;
      void send() => unawaited(
        session.send(move).then((reason) {
          answers.add(reason);
          done++;
        }),
      );

      send();
      await settle();
      host.link.reconnect('a');
      await settle();
      // The link is there, and the view is the one before the break.
      send();
      await settle();
      expect(done, 0);
      expect(host.proposals, isEmpty);

      host
        ..say(SeatingMessage(seating, yourSeat: 1))
        ..say(SnapshotMessage(snapshots[5]));
      await settle();

      expect(answers, [null, null]);
      expect(host.proposals, isEmpty);
      expect(session.view.stateVersion, 5);
    });

    test('the snapshot of the rejoin has the state version of the view, '
        'after the end of the match: the dropped move completes, and the '
        'view stays', () async {
      final session = await started(5);
      var calls = 0;
      session.addListener(() => calls++);
      final answer = session.send(move);
      await settle();
      final view = session.view;

      await breakAndRestore();
      host
        ..say(SeatingMessage(seating, yourSeat: 1))
        ..say(SnapshotMessage(snapshots[5]));

      expect(await answer, isNull);
      expect(session.view, same(view));
      expect(calls, 0);
    });

    test('the table is lost first: send does not complete', () async {
      final session = await started(3);
      var done = false;
      unawaited(session.send(move).whenComplete(() => done = true));
      await settle();
      host.link.drop('a');
      await settle();
      unawaited(session.send(move).whenComplete(() => done = true));

      timers.running.single.fire();
      await settle();

      expect(session.failure, isTableClosed(TableClosedReason.lost));
      expect(done, isFalse);
    });
  });

  group('story 2: a seating during the match', () {
    test('a seating with the seat of the session is the new seating of '
        'the joiner', () async {
      final session = await started(3);
      final next = Seating([hostPlayer, anna, null, ben]);
      final before = changes;

      host.say(SeatingMessage(next, yourSeat: 1));
      await settle();

      expect(joiner.seating, next);
      expect(joiner.seat, 1);
      expect(changes, before + 1);
      expect(session.failure, isNull);
      expect(joiner.failure, isNull);
      expect(joiner.connected, isTrue);
    });

    test('E03-REQ-25: a seating with no seat for the phone: the joiner '
        'waits for a seat, and a snapshot has no place', () async {
      expect(joiner.waiting, isFalse);

      host.say(SeatingMessage(seating, yourSeat: null));
      await settle();

      expect(joiner.waiting, isTrue);
      expect(joiner.seating, seating);
      expect(joiner.seat, isNull);
      expect(joiner.session, isNull);
      expect(joiner.failure, isNull);
      expect(changes, 2);

      host.say(SnapshotMessage(snapshots[3]));
      await settle();
      expect(joiner.failure, isFormatException);
      expect(joiner.session, isNull);
    });

    test('E03-REQ-55: a waiting player gets a seat: the joiner has the '
        'seat, and a game session with the next snapshot', () async {
      host.say(SeatingMessage(seating, yourSeat: null));
      await settle();
      final next = Seating([hostPlayer, ben, null, anna]);

      host
        ..say(SeatingMessage(next, yourSeat: 3))
        ..say(SnapshotMessage(snapshots[7]));
      await settle();

      expect(joiner.waiting, isFalse);
      expect(joiner.seat, 3);
      expect(joiner.seating, next);
      final session = joiner.session!;
      expect(session.seat, 3);
      expectSameView(session.view, SessionView.of(snapshots[7], 3));
    });
  });

  group('a joiner at the table of a host', () {
    late TableHost tableHost;
    late LocalGameSession hostSession;
    late RemoteGameSession a;
    late RemoteGameSession b;
    late List<TableSnapshot> hostSnapshots;

    /// What the host sent to the first joiner.
    late List<TableMessage> toA;

    /// A table with the host player (seat 0), 2 joiners (seats 1 and 2)
    /// and a bot, in the phase `grandTichu`: the bot has answered, and the
    /// 3 humans have not.
    setUp(() async {
      final link = MemoryLink();
      hostSnapshots = [];
      tableHost = TableHost(link: link, playerId: 'p-host', playerName: 'Q');
      addTearDown(tableHost.close);
      final spy = _Spy(link.join('phone of Anna'));
      toA = spy.received;
      final joiners = [
        TableJoiner(link: spy, playerId: 'p-Anna', playerName: 'Anna'),
        TableJoiner(
          link: link.join('phone of Ben'),
          playerId: 'p-Ben',
          playerName: 'Ben',
        ),
      ];
      for (final joiner in joiners) {
        addTearDown(joiner.close);
      }
      await settle();
      expect(joiners[0].seat, 1);
      expect(joiners[1].seat, 2);
      expect(joiners[0].seating, tableHost.seating);
      expect(joiners[1].seating, tableHost.seating);

      hostSession = tableHost.start(
        setup: const MatchSetup(seed: 3),
        bots: {3: randomSpec(3, 3)},
        botPace: Duration.zero,
        onSnapshot: hostSnapshots.add,
      );
      await settle();
      a = joiners[0].session!;
      b = joiners[1].session!;
      expect(hostSession.view.stateVersion, 1);
      expect(a.view.stateVersion, 1);
      expect(b.view.stateVersion, 1);
      expect(a.view.view.seatsToAct, [0, 1, 2]);
    });

    test('E03-REQ-13, E03-REQ-14, INV-1: a move that the rules reject: '
        'send completes with the reject reason of the engine, the state '
        'version stays, and no other session gets a new view', () async {
      var views = 0;
      for (final session in <GameSession>[hostSession, a, b]) {
        session.addListener(() => views++);
      }

      expect(await a.send(const Pass()), RejectReason.wrongPhase);
      // A card of another seat: the engine of the host decides.
      final foreign = hostSnapshots.last.state.hands[0].first;
      expect(await a.send(PlayCards([foreign])), RejectReason.wrongPhase);
      await settle();

      expect(views, 0);
      expect(hostSnapshots.last.stateVersion, 1);
      for (final session in <GameSession>[hostSession, a, b]) {
        expect(session.view.stateVersion, 1);
      }
    });

    test('E03-REQ-13, AD-6: a legal move: send completes with null after '
        'the new view, and every session shows the view of the snapshot '
        'of the host', () async {
      final order = <String>[];
      a.addListener(() => order.add('view ${a.view.stateVersion}'));

      final reason = await a.send(const GrandTichuDecision(true));
      order.add('answer $reason');
      await settle();

      expect(order, ['view 2', 'answer null']);
      final snapshot = hostSnapshots.last;
      expect(snapshot.stateVersion, 2);
      expect(snapshot.state.calls[1], TichuCall.grandTichu);
      for (final session in <GameSession>[hostSession, a, b]) {
        expectSameView(session.view, SessionView.of(snapshot, session.seat));
      }
      // INV-1: the joiner shows the move only as the host applied it.
      expect(a.view.view.calls[1], TichuCall.grandTichu);
    });

    test('E03-REQ-15: a move that the player made on an older view: the '
        'host answers "stale", the session proposes again, and send '
        'completes as for a local player', () async {
      // The joiner sends in the moment in which the host has a new game
      // state and the snapshot is on its way.
      Future<RejectReason?>? first;
      Future<RejectReason?>? second;
      void listener() {
        hostSession.removeListener(listener);
        expect(a.view.stateVersion, 1);
        first = a.send(const GrandTichuDecision(false));
        // After the first one this move is against the rules.
        second = a.send(const GrandTichuDecision(true));
      }

      hostSession.addListener(listener);
      expect(await hostSession.send(const GrandTichuDecision(false)), isNull);

      expect(await first, isNull);
      expect(await second, RejectReason.alreadyDecided);
      await settle();
      // The snapshot of the host player's move, "stale" for the proposal
      // on the old view, then the snapshot and the answer of the second
      // proposal.
      expect(toA.sublist(toA.length - 5), [
        SnapshotMessage(hostSnapshots[2]),
        const Answer.stale(0),
        SnapshotMessage(hostSnapshots[3]),
        const Answer.accepted(1),
        const Answer.rejected(2, RejectReason.alreadyDecided),
      ]);
      expect(hostSnapshots.last.stateVersion, 3);
      expect(hostSnapshots.last.state.grandTichuDecided, [
        true,
        true,
        false,
        true,
      ]);
      expect(a.view.stateVersion, 3);
      expect(b.view.stateVersion, 3);
    });

    test('the moves of all players in the same moment: every move is '
        'applied one time', () async {
      final answers = await Future.wait([
        b.send(const GrandTichuDecision(false)),
        a.send(const GrandTichuDecision(true)),
        hostSession.send(const GrandTichuDecision(false)),
        b.send(const GrandTichuDecision(false)),
      ]);
      await settle();

      expect(answers, [null, null, null, RejectReason.wrongPhase]);
      final snapshot = hostSnapshots.last;
      expect(snapshot.stateVersion, 4);
      expect(snapshot.state.phase, Phase.exchange);
      expect(snapshot.state.calls[1], TichuCall.grandTichu);
      for (final session in <GameSession>[hostSession, a, b]) {
        expectSameView(session.view, SessionView.of(snapshot, session.seat));
      }
    });
  });

  group('story 2: joiners that drop and rejoin at the table of a host', () {
    late MemoryLink link;
    late TableHost tableHost;
    late LocalGameSession hostSession;
    late List<TableJoiner> joiners;
    late List<TableSnapshot> hostSnapshots;

    /// Called with each snapshot of the host, after the host has sent it.
    void Function(TableSnapshot snapshot)? onHostSnapshot;
    const names = ['Anna', 'Ben', 'Cleo'];

    String phoneOf(int seat) => 'phone of ${names[seat - 1]}';

    /// A table with the host player (seat 0) and [count] joiners in the
    /// seats 1 to [count], and a bot in each other seat. The bots have
    /// answered "Grand Tichu?", and the humans have not.
    Future<void> open(int count) async {
      link = MemoryLink();
      hostSnapshots = [];
      onHostSnapshot = null;
      tableHost = TableHost(link: link, playerId: 'p-host', playerName: 'Q');
      addTearDown(tableHost.close);
      joiners = [
        for (var seat = 1; seat <= count; seat++)
          TableJoiner(
            link: link.join(phoneOf(seat)),
            playerId: 'p-${names[seat - 1]}',
            playerName: names[seat - 1],
            createTimer: timers.create,
          ),
      ];
      for (final joiner in joiners) {
        addTearDown(joiner.close);
      }
      await settle();
      hostSession = tableHost.start(
        setup: const MatchSetup(seed: 3),
        bots: {
          for (var seat = count + 1; seat < seatCount; seat++)
            seat: randomSpec(3, seat),
        },
        botPace: Duration.zero,
        onSnapshot: (snapshot) {
          hostSnapshots.add(snapshot);
          onHostSnapshot?.call(snapshot);
        },
      );
      await settle();
      expect(hostSession.view.view.phase, Phase.grandTichu);
      expect(hostSession.view.view.seatsToAct, [
        for (var seat = 0; seat <= count; seat++) seat,
      ]);
    }

    /// The humans of the seats 0 to 2 play to the round result with the
    /// fallback move of the engine, past the link.
    Future<void> playToRoundEnd() async {
      while (hostSnapshots.last.state.phase != Phase.roundEnd) {
        final state = hostSnapshots.last.state;
        final seat = seatsToAct(state).firstWhere((seat) => seat < 3);
        expect(
          await hostSession.sendFor(seat, fallbackMove(state, seat)),
          isNull,
        );
        await settle();
      }
    }

    /// Every session of a connected phone shows the newest snapshot of the
    /// host.
    void expectOneGameState(List<GameSession> sessions) {
      final snapshot = hostSnapshots.last;
      expect(tableHost.snapshot, snapshot);
      for (final session in sessions) {
        expectSameView(session.view, SessionView.of(snapshot, session.seat));
      }
    }

    test('E03-REQ-19, E03-REQ-22, E03-REQ-23, INV-4: a joiner drops and '
        'rejoins, and then sends a legal move: the host accepts it, and '
        'all 4 sessions show the same state version', () async {
      await open(3);
      final anna = joiners[0].session!;
      final ben = joiners[1].session!;
      final cleo = joiners[2].session!;
      final version = hostSession.view.stateVersion;

      link.drop(phoneOf(2));
      await settle();

      // The other phones show the seat that waits for its player.
      expect(hostSession.view.stateVersion, version + 1);
      expectOneGameState([hostSession, anna, cleo]);
      expect(anna.view.holders[2], const HumanHolder('Ben', waiting: true));
      expect(joiners[1].connected, isFalse);
      expect(ben.view.stateVersion, version);
      expect(timers.running, hasLength(1));

      link.reconnect(phoneOf(2));
      await settle();

      // The phone has its seat and the current snapshot.
      expect(timers.running, isEmpty);
      expect(joiners[1].connected, isTrue);
      expect(joiners[1].seat, 2);
      expect(joiners[1].session, same(ben));
      expect(ben.failure, isNull);
      expect(hostSession.view.stateVersion, version + 2);
      expectOneGameState([hostSession, anna, ben, cleo]);
      expect(ben.view.holders[2], const HumanHolder('Ben'));

      expect(await ben.send(const GrandTichuDecision(true)), isNull);
      await settle();

      expect(hostSnapshots.last.stateVersion, version + 3);
      expect(hostSnapshots.last.state.calls[2], TichuCall.grandTichu);
      expectOneGameState([hostSession, anna, ben, cleo]);
      for (final session in <GameSession>[hostSession, anna, ben, cleo]) {
        expect(session.view.stateVersion, version + 3);
      }
    });

    test('E03-REQ-22: a joiner rejoins while a stand-in bot holds its '
        'seat: it shows the table as the bot left it', () async {
      await open(2);
      final ben = joiners[1].session!;
      link.drop(phoneOf(2));
      await settle();
      tableHost.seatStandIn(2, const BotSpec(botId: RandomBot.id, seed: 99));
      await settle();
      expect(hostSnapshots.last.state.grandTichuDecided[2], isTrue);
      final version = hostSnapshots.last.stateVersion;
      expect(ben.view.view.grandTichuDecided[2], isFalse);

      link.reconnect(phoneOf(2));
      await settle();

      expect(hostSnapshots.last.stateVersion, version + 1);
      expectOneGameState([hostSession, joiners[0].session!, ben]);
      expect(ben.view.holders[2], const HumanHolder('Ben'));
      expect(ben.view.view.grandTichuDecided[2], isTrue);
      expect(ben.view.mustAct, isFalse);
    });

    test('E03-REQ-23: a proposal that is lost at the break: the session '
        'does not send the move again, and send completes with null at '
        'the snapshot of the rejoin', () async {
      await open(2);
      final ben = joiners[1].session!;
      final order = <String>[];
      ben.addListener(() => order.add('view ${ben.view.stateVersion}'));
      final version = ben.view.stateVersion;

      // The proposal is on the link when the link breaks.
      unawaited(
        ben.send(const GrandTichuDecision(true)).then((reason) {
          order.add('answer $reason');
        }),
      );
      link.drop(phoneOf(2));
      await settle();
      expect(order, isEmpty);
      link.reconnect(phoneOf(2));
      await settle();

      expect(order, ['view ${version + 2}', 'answer null']);
      // The table has no move of the seat: the player moves again.
      expect(hostSnapshots.last.stateVersion, version + 2);
      expect(hostSnapshots.last.state.grandTichuDecided[2], isFalse);
      expectOneGameState([hostSession, joiners[0].session!, ben]);
      expect(ben.view.mustAct, isTrue);
      expect(await ben.send(const GrandTichuDecision(false)), isNull);
      expect(ben.view.view.calls[2], TichuCall.none);
    });

    test('E03-REQ-23: a move that the host applied, with an answer that is '
        'lost at the break: send completes with null at the snapshot of '
        'the rejoin, and the move is applied one time', () async {
      await open(2);
      final ben = joiners[1].session!;
      final version = ben.view.stateVersion;
      // The link breaks in the moment in which the host has applied the
      // move: the snapshot and the answer are lost.
      onHostSnapshot = (snapshot) {
        if (snapshot.state.grandTichuDecided[2]) {
          onHostSnapshot = null;
          link.drop(phoneOf(2));
        }
      };
      var answers = 0;
      RejectReason? answer;
      unawaited(
        ben.send(const GrandTichuDecision(true)).then((reason) {
          answers++;
          answer = reason;
        }),
      );
      await settle();
      expect(answers, 0);
      expect(ben.view.stateVersion, version);
      expect(joiners[1].connected, isFalse);
      expect(hostSnapshots.last.stateVersion, version + 2);

      link.reconnect(phoneOf(2));
      await settle();

      expect(answers, 1);
      expect(answer, isNull);
      expect(hostSnapshots.last.stateVersion, version + 3);
      expect(hostSnapshots.last.state.calls[2], TichuCall.grandTichu);
      expectOneGameState([hostSession, joiners[0].session!, ben]);
      expect(ben.view.mustAct, isFalse);
    });

    test('E03-REQ-24: a joiner leaves the running match on purpose: the '
        'host handles the seat as the seat of a dropped player', () async {
      await open(2);
      final anna = joiners[0].session!;
      final version = hostSession.view.stateVersion;

      await joiners[1].close();
      await settle();

      expect(hostSession.view.stateVersion, version + 1);
      expect(
        hostSession.view.holders[2],
        const HumanHolder('Ben', waiting: true),
      );
      expectOneGameState([hostSession, anna]);
      expect(tableHost.seating[2], const TablePlayer(id: 'p-Ben', name: 'Ben'));
    });

    test('E03-REQ-25, E03-REQ-55: a new player waits during the match and '
        'gets no snapshot; with a bot seat at the end of the round its '
        'phone has a game session at that seat', () async {
      await open(2);
      final zoe = TableJoiner(
        link: link.join('phone of Zoe'),
        playerId: 'p-Zoe',
        playerName: 'Zoe',
      );
      addTearDown(zoe.close);
      await settle();
      expect(zoe.waiting, isTrue);
      expect(zoe.seating, tableHost.seating);
      expect(zoe.refusal, isNull);
      expect(tableHost.waitingPlayers, [
        const TablePlayer(id: 'p-Zoe', name: 'Zoe'),
      ]);

      await playToRoundEnd();
      expect(zoe.session, isNull);
      expect(zoe.failure, isNull);

      tableHost.seatWaitingPlayer('p-Zoe', 3);
      await settle();

      expect(zoe.waiting, isFalse);
      expect(zoe.seat, 3);
      expect(zoe.seating, tableHost.seating);
      expect(joiners[0].seating, tableHost.seating);
      final session = zoe.session!;
      expect(session.seat, 3);
      expect(session.view.holders[3], const HumanHolder('Zoe'));
      expectOneGameState([
        hostSession,
        joiners[0].session!,
        joiners[1].session!,
        session,
      ]);
      expect(joiners[0].session!.failure, isNull);
    });

    test('E03-REQ-26: the host player ends the table: each joiner and its '
        'session, and each waiting player, report the table as ended by '
        'the host', () async {
      await open(2);
      final zoe = TableJoiner(
        link: link.join('phone of Zoe'),
        playerId: 'p-Zoe',
        playerName: 'Zoe',
      );
      addTearDown(zoe.close);
      await settle();
      expect(zoe.waiting, isTrue);
      final sessions = [for (final joiner in joiners) joiner.session!];

      await tableHost.close();
      await settle();

      for (final joiner in [...joiners, zoe]) {
        expect(joiner.failure, isTableClosed(TableClosedReason.endedByHost));
        expect(joiner.connected, isFalse);
      }
      for (final session in sessions) {
        expect(session.failure, isTableClosed(TableClosedReason.endedByHost));
      }
      expect(timers.running, isEmpty);
    });

    test('E03-REQ-22: a second phone says hello with the player id of a '
        'seated player: the new phone holds the seat, and the old phone '
        'has no link any more', () async {
      await open(3);
      final ben = joiners[1].session!;
      final version = hostSession.view.stateVersion;

      final other = TableJoiner(
        link: link.join('new phone of Ben'),
        playerId: 'p-Ben',
        playerName: 'Ben',
      );
      addTearDown(other.close);
      await settle();

      final session = other.session!;
      expect(session.seat, 2);
      expect(hostSession.view.stateVersion, version + 1);
      expectOneGameState([hostSession, joiners[0].session!, session]);
      expect(await session.send(const GrandTichuDecision(false)), isNull);
      // The old phone: the host ended its link, and its timer runs.
      expect(joiners[1].connected, isFalse);
      expect(ben.view.stateVersion, version);
      expect(ben.failure, isNull);
      timers.running.single.fire();
      expect(ben.failure, isTableClosed(TableClosedReason.lost));
    });

    test('E03-REQ-27: a waiting player whose link comes back when the '
        'table has no seat for a new player: refused, and the table is '
        'lost for its phone at once', () async {
      await open(2);
      final waiting = [
        for (final name in ['Yann', 'Zoe'])
          TableJoiner(
            link: link.join('phone of $name'),
            playerId: 'p-$name',
            playerName: name,
            createTimer: timers.create,
          ),
      ];
      for (final joiner in waiting) {
        addTearDown(joiner.close);
      }
      await settle();
      expect(waiting[1].waiting, isTrue);
      await playToRoundEnd();
      // The one bot seat goes to the other waiting player.
      tableHost.seatWaitingPlayer('p-Yann', 3);
      await settle();
      expect(waiting[1].waiting, isTrue);
      expect(waiting[1].seating, tableHost.seating);

      link.drop('phone of Zoe');
      await settle();
      expect(tableHost.waitingPlayers, isEmpty);
      expect(waiting[1].failure, isNull);
      link.reconnect('phone of Zoe');
      await settle();

      expect(waiting[1].failure, isTableClosed(TableClosedReason.lost));
      expect(waiting[1].refusal, isNull);
      expect(waiting[1].connected, isFalse);
      expect(timers.running, isEmpty);
      expect(tableHost.waitingPlayers, isEmpty);
    });
  });

  group('E03-REQ-10, E03-REQ-11, INV-4 a whole match of 4 game sessions', () {
    /// Plays a match of one host player and [joinerCount] joiners over the
    /// in-memory link. Each player sends a random legal move when its seat
    /// must act. Returns the number of state versions.
    Future<int> play(int seed, int joinerCount) async {
      final problems = <String>[];
      late final TableHost host;
      final joiners = <TableJoiner>[];
      final sessions = <GameSession>[];

      /// The snapshot of the host for each state version.
      final hostSnapshots = <TableSnapshot>[];

      /// The state versions that each seat has shown, in order.
      final shown = <int, List<int>>{};
      var idleAtLast = false;

      bool same(SessionView view, TableSnapshot snapshot) {
        final expected = SessionView.of(snapshot, view.seat);
        return view.stateVersion == expected.stateVersion &&
            view.view == expected.view &&
            '${view.holders}' == '${expected.holders}' &&
            '${view.legalMoves}' == '${expected.legalMoves}';
      }

      // Each view that a session publishes is the seat view of the
      // snapshot of the host with that state version.
      void watch(GameSession session) {
        sessions.add(session);
        final versions = shown[session.seat] = [];
        void check() {
          final view = session.view;
          versions.add(view.stateVersion);
          if (!same(view, hostSnapshots[view.stateVersion])) {
            problems.add('seat ${session.seat}: view ${view.stateVersion}');
          }
        }

        check();
        session.addListener(check);
      }

      // The link is idle: every joiner has what the host sent, so every
      // session shows the newest snapshot of the host.
      void compare() {
        if (hostSnapshots.isEmpty) return;
        for (final session in sessions) {
          if (!same(session.view, hostSnapshots.last)) {
            problems.add(
              'idle at ${hostSnapshots.last.stateVersion}: seat '
              '${session.seat} shows ${session.view.stateVersion}',
            );
          }
        }
        idleAtLast = sessions.length == joinerCount + 1;
      }

      final link = MemoryLink(onIdle: compare);
      final log = <String>[];
      host = TableHost(
        link: link,
        playerId: 'p-0',
        playerName: 'P0',
        log: log.add,
        clock: () => DateTime.utc(2026),
      );
      for (var i = 1; i <= joinerCount; i++) {
        final joiner = TableJoiner(
          link: link.join('phone $i'),
          playerId: 'p-$i',
          playerName: 'P$i',
          log: log.add,
        );
        joiners.add(joiner);
        joiner.addListener(() {
          final session = joiner.session;
          if (session == null || sessions.contains(session)) return;
          watch(session);
          RandomPlayer(session, seed * 4 + session.seat);
        });
      }
      await settle();
      expect(host.seating.emptySeats, hasLength(3 - joinerCount));

      final hostSession = host.start(
        setup: shortMatch(seed),
        bots: {
          for (final seat in host.seating.emptySeats)
            seat: randomSpec(seed, seat),
        },
        botPace: Duration.zero,
        onSnapshot: (snapshot) {
          hostSnapshots.add(snapshot);
          idleAtLast = false;
        },
      );
      watch(hostSession);
      RandomPlayer(hostSession, seed * 4);

      final last = await hostSession.done;
      await settle();

      expect(last.phase, Phase.matchEnd);
      expect(problems, isEmpty);
      final versions = hostSnapshots.last.stateVersion;
      expect(hostSnapshots, hasLength(versions + 1));
      expect(host.snapshot, hostSnapshots.last);
      // After each accepted move every session showed the state version
      // and the seat view of the snapshot of the host: no version is
      // missing, and none came twice or late.
      expect(sessions, hasLength(joinerCount + 1));
      expect(shown.keys.toSet(), hasLength(joinerCount + 1));
      for (final session in sessions) {
        expect(shown[session.seat], [
          for (var v = 0; v <= versions; v++) v,
        ], reason: 'seat ${session.seat}');
        expect(session.view.view, viewFor(last, session.seat));
        expect(session.failure, isNull);
      }
      expect(idleAtLast, isTrue);
      // Only the lines of the open table and the start: no bot fault, no
      // closed link.
      expect(log, hasLength(2 + joinerCount));
      await host.close();
      for (final joiner in joiners) {
        await joiner.close();
      }
      return versions;
    }

    test('1 host player and 3 joiners', () async {
      for (final seed in [1, 2, 3]) {
        expect(await play(seed, 3), greaterThan(40), reason: 'seed $seed');
      }
    });

    test('1 host player, 1 joiner and 2 bots', () async {
      for (final seed in [4, 5]) {
        expect(await play(seed, 1), greaterThan(40), reason: 'seed $seed');
      }
    });

    test('1 host player, 2 joiners and 1 bot', () async {
      expect(await play(6, 2), greaterThan(40));
    });
  });
}

/// A link end that records each message that it receives.
class _Spy implements Link {
  _Spy(this._inner);

  final Link _inner;
  final received = <TableMessage>[];

  @override
  late final Stream<LinkEvent> events = _inner.events.map((event) {
    if (event case MessageReceived(:final message)) {
      received.add(TableMessage.fromBytes(message));
    }
    return event;
  });

  @override
  Set<String> get peers => _inner.peers;

  @override
  Future<void> send(String peerId, Uint8List message) =>
      _inner.send(peerId, message);

  @override
  Future<void> disconnect(String peerId) => _inner.disconnect(peerId);

  @override
  Future<void> close() => _inner.close();
}

/// A link end whose first listener has gone: the events go to the next
/// one.
class _Relisten implements Link {
  _Relisten(this._inner);

  final Link _inner;
  final _controller = StreamController<LinkEvent>();

  /// Gives [event] to the listener.
  void add(LinkEvent event) => _controller.add(event);

  @override
  Stream<LinkEvent> get events => _controller.stream;

  @override
  Set<String> get peers => _inner.peers;

  @override
  Future<void> send(String peerId, Uint8List message) =>
      _inner.send(peerId, message);

  @override
  Future<void> disconnect(String peerId) => _inner.disconnect(peerId);

  @override
  Future<void> close() => _inner.close();
}

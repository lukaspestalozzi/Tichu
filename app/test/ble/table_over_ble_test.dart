import 'package:flutter_test/flutter_test.dart';
import 'package:tichu_app/ble/ble_host_link.dart';
import 'package:tichu_app/ble/ble_joiner_link.dart';
import 'package:tichu_bots/tichu_bots.dart';
import 'package:tichu_engine/tichu_engine.dart';
import 'package:tichu_table/tichu_table.dart';

import 'fake_ble.dart';
import 'fake_time.dart';

const hostPhone = 'host-phone';

/// A table of the host player and 2 joiners over the fake radio, with the
/// real host link, joiner links, table host and table joiners. A random
/// bot holds seat 3. The joiner of seat 1 has frames of 20 bytes.
class BleTable {
  final radio = FakeRadio();
  final time = FakeTime();
  final log = <String>[];
  late final FakePeripheralPort hostPort = radio.peripheral(hostPhone);
  late final BleHostLink hostLink = BleHostLink(hostPort, log: log.add);
  late final TableHost host;
  final ports = <FakeCentralPort>[];
  final joiners = <TableJoiner>[];

  /// Each table snapshot of the host, by state version.
  final snapshots = <int, TableSnapshot>{};
  late final LocalGameSession hostSession;

  /// The brain of each human seat: random legal moves.
  final brains = [
    for (var seat = 0; seat < 3; seat++)
      RandomBot(BotSpec(botId: RandomBot.id, seed: 100 + seat)),
  ];

  /// The problems that a check found.
  final problems = <String>[];

  /// The seats whose next view may skip state versions: the view of a
  /// rejoin.
  final maySkip = <int>{};

  /// Opens the table and seats the joiners.
  Future<void> open() async {
    await hostLink.start('Host');
    host = TableHost(
      link: hostLink,
      playerId: 'player 0',
      playerName: 'Host',
      log: log.add,
    );
    for (var i = 1; i <= 2; i++) {
      final port = radio.central('phone-$i', mtu: i == 1 ? 23 : 185);
      final link = BleJoinerLink(
        port,
        createTimer: time.createTimer,
        log: log.add,
      );
      ports.add(port);
      joiners.add(
        TableJoiner(
          link: link,
          playerId: 'player $i',
          playerName: 'Player $i',
          createTimer: time.createTimer,
          log: log.add,
        ),
      );
      link.connect((deviceId: hostPhone, name: 'Host'));
      // One after the other: the first one gets seat 1.
      await pumpEventQueue();
    }
    expect(host.seating.emptySeats, [3]);
    expect([for (final joiner in joiners) joiner.seat], [1, 2]);
  }

  /// Starts the match. With [play] each human seat sends random legal
  /// moves by itself.
  void start({required bool play}) {
    hostSession = host.start(
      setup: const MatchSetup(seed: 7, targetPoints: 250),
      bots: const {3: BotSpec(botId: RandomBot.id, seed: 103)},
      botPace: Duration.zero,
      onSnapshot: (snapshot) => snapshots[snapshot.stateVersion] = snapshot,
    );
    if (play) _play(hostSession);
    for (final joiner in joiners) {
      joiner.addListener(() {
        final session = joiner.session;
        if (session == null || _watched.contains(session)) return;
        _watch(session);
        if (play) _play(session);
      });
    }
  }

  final _watched = <GameSession>{};

  /// Checks each view of [session]: it has the next state version, and it
  /// is the view of its seat on the snapshot of the host with that state
  /// version.
  void _watch(GameSession session) {
    _watched.add(session);
    final seat = session.seat;
    int? last;
    void check() {
      if (session.failure case final failure?) {
        problems.add('seat $seat: $failure');
        return;
      }
      final view = session.view;
      final version = view.stateVersion;
      final skip = maySkip.remove(seat);
      if (last != null && version != last! + 1 && !(skip && version > last!)) {
        problems.add('seat $seat shows $version after $last');
      }
      last = version;
      final snapshot = snapshots[version];
      if (snapshot == null) {
        problems.add('seat $seat shows $version, which the host has not');
      } else if (!shows(view, snapshot)) {
        problems.add('seat $seat does not show the snapshot $version');
      }
    }

    check();
    session.addListener(check);
  }

  /// True when [view] is the view of its seat on [snapshot].
  static bool shows(SessionView view, TableSnapshot snapshot) {
    if (view.stateVersion != snapshot.stateVersion ||
        view.view != viewFor(snapshot.state, view.seat)) {
      return false;
    }
    for (var seat = 0; seat < seatCount; seat++) {
      if (view.holders[seat] != snapshot.holders[seat]) return false;
    }
    return true;
  }

  /// Sends a random legal move for the seat of [session] in each view in
  /// which the match waits for the seat.
  void _play(GameSession session) {
    var busy = false;
    Future<void> act() async {
      if (busy || session.failure != null || !session.view.mustAct) return;
      busy = true;
      await move(session);
      busy = false;
      await act();
    }

    session.addListener(act);
    act();
  }

  /// Sends one random legal move for the seat of [session].
  Future<void> move(GameSession session) async {
    final move = await brains[session.seat].chooseMove(
      BotRequest(
        view: session.view.view,
        mustAct: true,
        budget: Table.defaultBotBudget,
      ),
    );
    await session.send(move!);
  }

  /// The sessions of the 3 human seats.
  List<GameSession> get sessions => [
    hostSession,
    for (final joiner in joiners) joiner.session!,
  ];

  Future<void> close() async {
    for (final joiner in joiners) {
      await joiner.close();
    }
    await host.close();
  }
}

void main() {
  late BleTable table;

  setUp(() => table = BleTable());

  tearDown(() => table.close());

  test('E03-REQ-31, INV-4: a host and 2 joiners play a match with random '
      'legal moves over the fake radio: every session shows the state '
      'version of the host after each move', () async {
    await table.open();
    table.start(play: true);
    final last = await table.hostSession.done.timeout(
      const Duration(seconds: 60),
    );
    await pumpEventQueue();

    expect(table.problems, isEmpty);
    expect(last.phase, Phase.matchEnd);
    final newest = table.host.snapshot!;
    expect(table.snapshots.length, newest.stateVersion + 1);
    expect(table.snapshots.length, greaterThan(100));
    for (final session in table.sessions) {
      expect(session.failure, isNull);
      expect(BleTable.shows(session.view, newest), isTrue);
      expect(session.view.view.phase, Phase.matchEnd);
    }

    // Seat 1 got every snapshot in frames of 20 bytes.
    final small = table.radio.connectionOf('phone-1')!;
    expect(small.notified.every((frame) => frame.length <= 20), isTrue);
    expect(small.notified.length, greaterThan(table.snapshots.length * 50));
    expect(small.written.every((frame) => frame.length <= 20), isTrue);
    final large = table.radio.connectionOf('phone-2')!;
    expect(large.notified.any((frame) => frame.length == 182), isTrue);
  });

  test('E03-REQ-33, E03-REQ-22: the radio breaks one joiner during the '
      'match and lets it back: the seat waits, the joiner connects again, '
      'says hello and has its seat and the current snapshot', () async {
    await table.open();
    table.start(play: false);
    await pumpEventQueue();

    /// Plays up to [count] moves of the human seats, and no move of a seat
    /// in [without]. Returns the number of moves.
    Future<int> play(int count, {Set<int> without = const {}}) async {
      for (var played = 0; played < count; played++) {
        final waiting = table.sessions.where(
          (session) => session.view.mustAct && !without.contains(session.seat),
        );
        if (waiting.isEmpty) return played;
        await table.move(waiting.first);
        await pumpEventQueue();
      }
      return count;
    }

    expect(await play(40), 40);
    final joiner = table.joiners.first;
    final session = joiner.session!;
    // The break comes while the match waits for another seat.
    while (session.view.mustAct) {
      expect(await play(1), 1);
    }
    expect(joiner.connected, isTrue);

    table.radio.breakConnection(table.ports.first);
    await pumpEventQueue();
    expect(joiner.connected, isFalse);
    expect(
      table.host.snapshot!.holders[1],
      const HumanHolder('Player 1', waiting: true),
    );
    // The other phone learns it from the snapshot.
    expect(
      table.joiners.last.session!.view.holders[1],
      const HumanHolder('Player 1', waiting: true),
    );

    // The match goes on without seat 1, and the dropped phone shows the
    // table of the break.
    final atBreak = session.view.stateVersion;
    expect(await play(10, without: {1}), greaterThan(0));
    expect(session.view.stateVersion, atBreak);
    expect(table.host.snapshot!.stateVersion, greaterThan(atBreak + 1));

    table.maySkip.add(1);
    await table.time.elapse(BleJoinerLink.retryPause);
    expect(joiner.connected, isTrue);
    expect(joiner.seat, 1);
    expect(joiner.failure, isNull);
    final current = table.host.snapshot!;
    expect(current.holders[1], const HumanHolder('Player 1'));
    expect(BleTable.shows(session.view, current), isTrue);
    expect(table.log, contains(startsWith('seat 1: its player is back')));

    // The link works in both directions after the rejoin: the match ends
    // on every phone.
    await play(100000);
    expect(table.problems, isEmpty);
    final newest = table.host.snapshot!;
    expect(newest.state.phase, Phase.matchEnd);
    for (final session in table.sessions) {
      expect(BleTable.shows(session.view, newest), isTrue);
    }
    expect(table.radio.connections, hasLength(3));
  });
}

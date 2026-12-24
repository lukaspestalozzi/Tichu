import 'dart:async';
import 'dart:convert';

import 'package:test/test.dart';
import 'package:tichu_bots/tichu_bots.dart';
import 'package:tichu_engine/tichu_engine.dart';
import 'package:tichu_table/tichu_table.dart';

import 'helpers.dart';

/// True when one legal move of one seat makes [next] from [previous]. A
/// table snapshot names no move, so the test looks for it.
bool oneMoveApart(GameState previous, GameState next) {
  for (var seat = 0; seat < seatCount; seat++) {
    for (final move in legalMoves(previous, seat)) {
      final result = apply(previous, seat, move);
      if (result is Accepted && result.state == next) return true;
    }
  }
  return false;
}

/// The state after [move] of [seat]. Fails on a rejection.
GameState applied(GameState state, int seat, Move move) {
  final result = apply(state, seat, move);
  if (result is! Accepted) fail('seat $seat, $move: $result');
  return result.state;
}

/// Checks that the table played the fallback move for each fault of a seat
/// that must act. [snapshots] holds every snapshot of a match with no
/// change of a driver, so the index is the state version.
void expectFallbackAfterFaults(
  List<BotFault> faults,
  List<TableSnapshot> snapshots,
) {
  for (final fault in faults.where((fault) => fault.mustAct)) {
    final before = snapshots[fault.stateVersion].state;
    final after = snapshots[fault.stateVersion + 1].state;
    expect(
      after,
      applied(before, fault.seat, fallbackMove(before, fault.seat)),
      reason: '$fault',
    );
  }
}

/// The script of a bot that declines Grand Tichu, so that it gets a call
/// request, and gives [answer] to each call request of the exchange.
Future<Move?>? Function(BotRequest request) onCallRequest(
  Future<Move?> Function(BotRequest request) answer,
) => (request) {
  if (request.view.phase == Phase.grandTichu) {
    return Future.value(const GrandTichuDecision(false));
  }
  return isCallRequest(request) ? answer(request) : null;
};

/// A human driver that proposes what the test gives it.
class ManualHuman implements SeatDriver {
  ManualHuman(this.name);

  final String name;
  Completer<Move?>? _answer;

  @override
  SeatHolder get holder => HumanHolder(name);

  @override
  Future<Move?> requestMove(MoveRequest request) =>
      (_answer = Completer()).future;

  /// Answers the open request with [move].
  void answer(Move move) => _answer!.complete(move);

  @override
  void cancelRequest() {}

  @override
  void moveRejected(Move move, RejectReason reason) {}
}

void main() {
  group('table loop', () {
    test('a table of 4 random bots plays a match to its end', () async {
      final snapshots = <TableSnapshot>[];
      final table = Table(
        setup: shortMatch(11),
        drivers: randomDrivers(11),
        onSnapshot: snapshots.add,
      );
      final last = await table.run();

      expect(last.phase, Phase.matchEnd);
      expect(last.winningTeam, isNotNull);
      expect(table.faults, isEmpty);
      // The first snapshot is the new game. Each accepted move raises the
      // state version by 1.
      expect(snapshots.first.stateVersion, 0);
      expect(snapshots.first.state, newGame(shortMatch(11)));
      for (var i = 0; i < snapshots.length; i++) {
        expect(snapshots[i].stateVersion, i);
        if (i > 0) expect(snapshots[i].state, isNot(snapshots[i - 1].state));
        expect(snapshots[i].holders, [
          for (var seat = 0; seat < seatCount; seat++)
            BotHolder(randomSpec(11, seat)),
        ]);
      }
      expect(snapshots.length, greaterThan(100));
      expect(snapshots.last.state, same(last));
      expect(table.snapshot, snapshots.last);
      expect(table.longestBotMove, hasLength(4));
    });

    test('each snapshot comes from the snapshot before it through one legal '
        'move, and its game state keeps the finished tricks of the '
        'round', () async {
      final snapshots = <TableSnapshot>[];
      await runMatch(
        setup: shortMatch(11),
        drivers: randomDrivers(11),
        onSnapshot: snapshots.add,
      );
      expect(snapshots.first.state.tricks, isEmpty);
      var withTricks = 0;
      for (var i = 1; i < snapshots.length; i++) {
        final previous = snapshots[i - 1].state;
        final state = snapshots[i].state;
        expect(oneMoveApart(previous, state), isTrue, reason: 'snapshot $i');
        // A trick that ended is in the next snapshot (E01-REQ-41): the
        // snapshot needs no "last move" to show it.
        if (previous.trick.isNotEmpty && state.trick.isEmpty) {
          expect(state.tricks.length, previous.tricks.length + 1);
          expect(state.tricks.last.plays, previous.trick);
        }
        if (state.tricks.isNotEmpty) withTricks++;
      }
      expect(withTricks, greaterThan(50));
    });

    test('a match of bots repeats from its seeds (AD-3)', () async {
      Future<List<GameState>> states() async {
        final states = <GameState>[];
        await runMatch(
          setup: shortMatch(5),
          drivers: randomDrivers(5),
          onSnapshot: (snapshot) => states.add(snapshot.state),
        );
        return states;
      }

      final first = await states();
      final second = await states();
      expect(second.length, first.length);
      for (var i = 0; i < first.length; i++) {
        expect(second[i], first[i], reason: 'state $i');
      }
    });

    test('a table needs 4 drivers and a budget within the time limit', () {
      expect(
        () => Table(setup: shortMatch(1), drivers: randomDrivers(1).sublist(1)),
        throwsArgumentError,
      );
      expect(
        () => Table(
          setup: shortMatch(1),
          drivers: randomDrivers(1),
          botTimeLimit: const Duration(seconds: 1),
          botBudget: const Duration(seconds: 2),
        ),
        throwsArgumentError,
      );
      final table = Table(setup: shortMatch(1), drivers: randomDrivers(1));
      expect(table.botTimeLimit, const Duration(seconds: 10));
      expect(table.botBudget, const Duration(seconds: 5));
      expect(table.snapshot.stateVersion, 0);
    });

    test('run can be called once', () async {
      final table = Table(setup: shortMatch(1), drivers: randomDrivers(1));
      await table.run();
      expect(table.run, throwsStateError);
    });

    test('stop ends the run where the match is', () async {
      late final Table table;
      table = Table(
        setup: shortMatch(1),
        drivers: randomDrivers(1),
        onSnapshot: (snapshot) {
          if (snapshot.stateVersion == 30) table.stop();
        },
      );
      final state = await table.run();
      expect(table.snapshot.stateVersion, 30);
      expect(state.phase, isNot(Phase.matchEnd));
    });

    test('runMatch stops a match after maxRounds rounds', () async {
      final report = await runMatch(
        setup: const MatchSetup(seed: 1),
        drivers: randomDrivers(1),
        maxRounds: 2,
      );
      expect(report.finished, isFalse);
      expect(report.rounds, 2);
      expect(report.state.roundIndex, 2);
      expect(report.faults, isEmpty);
    });

    test('an exception of a bot ends the run with the exception', () async {
      final drivers = randomDrivers(1);
      drivers[2] = BotDriver(
        ThrowingBot(
          randomSpec(1, 2),
          when: (request) => request.view.phase == Phase.exchange,
        ),
      );
      final table = Table(setup: shortMatch(1), drivers: drivers);
      await expectLater(table.run(), throwsStateError);
      expect(table.snapshot.state.phase, Phase.exchange);
    });
  });

  group('E01-REQ-20, INV-2 declared view', () {
    test('the input of a bot is the seat view of its seat and the time '
        'budget', () async {
      const budget = Duration(seconds: 2);
      late TableSnapshot latest;
      var callRequests = 0;
      final bots = [
        for (var seat = 0; seat < seatCount; seat++)
          RecordingBot(
            randomSpec(3, seat),
            onRequest: (request) {
              expect(request.view.seat, seat);
              expect(request.view, viewFor(latest.state, seat));
              // E01-REQ-41: a bot sees the finished tricks of the round as
              // a human in its seat does. They were played face up.
              expect(request.view.tricks, latest.state.tricks);
              expect(request.budget, budget);
              // E02-REQ-05: the call request of the exchange asks a seat
              // that must act for an optional move.
              final callRequest =
                  !request.mustAct &&
                  latest.state.phase == Phase.exchange &&
                  latest.state.exchanges.every((cards) => cards == null);
              if (callRequest) {
                callRequests++;
              } else {
                expect(
                  request.mustAct,
                  seatsToAct(latest.state).contains(seat),
                );
              }
            },
          ),
      ];
      final report = await runMatch(
        setup: shortMatch(3),
        drivers: [for (final bot in bots) BotDriver(bot)],
        botBudget: budget,
        onSnapshot: (snapshot) => latest = snapshot,
      );
      expect(report.finished, isTrue);
      expect(report.faults, isEmpty);
      expect(callRequests, greaterThan(0));
      for (final bot in bots) {
        expect(bot.requests.length, greaterThan(20));
        expect(bot.requests.where((request) => !request.mustAct), isNotEmpty);
        expect(
          bot.requests.where((request) => request.view.tricks.isNotEmpty),
          isNotEmpty,
        );
      }
    });

    test('the snapshot carries the bot specification with the declared '
        'information access', () {
      final table = Table(setup: shortMatch(3), drivers: randomDrivers(3));
      final holder = table.snapshot.holders[1] as BotHolder;
      expect(holder.spec, randomSpec(3, 1));
      expect(holder.spec.information, InformationAccess.seatView);
    });
  });

  group('E01-REQ-21, INV-6 time limit', () {
    const limit = Duration(milliseconds: 50);

    test('a bot that never answers: the table plays the fallback move and '
        'the match goes on', () async {
      final silent = SilentBot(randomSpec(2, 0));
      final drivers = randomDrivers(2);
      drivers[0] = BotDriver(silent);
      final snapshots = <TableSnapshot>[];
      late final Table table;
      table = Table(
        setup: shortMatch(2),
        drivers: drivers,
        botTimeLimit: limit,
        onSnapshot: (snapshot) {
          snapshots.add(snapshot);
          if (table.faults.length >= 5) table.stop();
        },
      );
      expect(table.botBudget, limit);
      final state = await table.run();

      final faults = table.faults;
      expect(faults.length, greaterThanOrEqualTo(5));
      for (final fault in faults) {
        expect(fault.kind, BotFaultKind.timeout);
        expect(fault.seat, 0);
        expect(fault.spec, randomSpec(2, 0));
        expect(fault.move, isNull);
      }
      expect(silent.requests, faults.length);
      // The fallback moves of seat 0: no Grand Tichu, the 3 weakest cards.
      expect(faults[0].mustAct, isTrue);
      expect(faults[0].stateVersion, 0);
      expect(faults.where((fault) => fault.mustAct).length, greaterThan(1));
      expectFallbackAfterFaults(faults, snapshots);
      // A late bot is also asked about its optional moves; no move follows.
      expect(faults.where((fault) => !fault.mustAct), isNotEmpty);
      // The match went on: the other seats moved too.
      expect(state.phase, isNot(Phase.grandTichu));
      expect(state.calls[0], TichuCall.none);
      expect(state.exchanges[0], isNotNull);
      expect(snapshots.length, greaterThan(8));
      // OKR-4 hook: the longest answer of seat 0 is the time limit.
      expect(table.longestBotMove[0], greaterThanOrEqualTo(limit * 0.8));
    });

    test('a bot that blocks its thread past the limit: its answer is late '
        'on arrival', () async {
      // The timer of the limit cannot fire while the bot blocks the thread.
      final blocking = BlockingBot(randomSpec(6, 0), limit * 2);
      final drivers = randomDrivers(6);
      drivers[0] = BotDriver(blocking);
      final snapshots = <TableSnapshot>[];
      late final Table table;
      table = Table(
        setup: shortMatch(6),
        drivers: drivers,
        botTimeLimit: limit,
        onSnapshot: (snapshot) {
          snapshots.add(snapshot);
          if (snapshot.state.phase == Phase.exchange) table.stop();
        },
      );
      final state = await table.run();
      expect(table.faults, hasLength(1));
      expect(table.faults.single.kind, BotFaultKind.timeout);
      expect(table.faults.single.seat, 0);
      expect(table.faults.single.move, isNull);
      // The fallback move, not the late Grand Tichu call.
      expect(state.calls[0], TichuCall.none);
      expectFallbackAfterFaults(table.faults, snapshots);
      expect(table.longestBotMove[0], greaterThanOrEqualTo(limit));
    });

    test('the thinking time of a bot ends where its driver says that the '
        'bot has answered: a wait of the driver is not in it '
        '(E02-REQ-10)', () async {
      const hold = Duration(milliseconds: 400);
      Future<Table> play({required bool tellTable}) async {
        final drivers = randomDrivers(8);
        final holding = HoldingBotDriver(
          BotDriver.fromSpec(randomSpec(8, 0)),
          hold,
          tellTable: tellTable,
        );
        drivers[0] = holding;
        late final Table table;
        table = Table(
          setup: shortMatch(8),
          drivers: drivers,
          onSnapshot: (snapshot) {
            // Seat 0 has answered the Grand Tichu question.
            if (snapshot.state.grandTichuDecided[0]) table.stop();
          },
        );
        await table.run();
        expect(table.faults, isEmpty);
        expect(holding.told, tellTable ? greaterThan(0) : 0);
        return table;
      }

      // The random bot answers at once. The request of the table took
      // 400 ms, and the thinking time is far below that.
      final told = await play(tellTable: true);
      expect(told.longestBotMove[0], lessThan(hold ~/ 2));
      // A driver that does not tell: the time of the whole request.
      final silent = await play(tellTable: false);
      expect(silent.longestBotMove[0], greaterThanOrEqualTo(hold * 0.8));
    });

    test('a request that the table cancels after the bot has answered: its '
        'thinking time counts (E02-REQ-10)', () async {
      const hold = Duration(milliseconds: 400);
      final drivers = randomDrivers(8);
      final holding = HoldingBotDriver(
        BotDriver.fromSpec(randomSpec(8, 0)),
        hold,
      );
      drivers[0] = holding;
      final table = Table(setup: shortMatch(8), drivers: drivers);
      final run = table.run();
      // The bot of seat 0 has answered, and its driver holds the answer
      // back: a human can move in this wait, which ends the request.
      while (holding.told == 0) {
        await Future<void>.delayed(const Duration(milliseconds: 5));
      }
      table.stop();
      final state = await run;
      expect(state.grandTichuDecided[0], isFalse);
      expect(table.longestBotMove[0], greaterThan(Duration.zero));
      expect(table.longestBotMove[0], lessThan(hold ~/ 2));
    });

    test('the request to a human seat has no botAnswered', () async {
      final requests = <MoveRequest>[];
      final drivers = randomDrivers(8);
      drivers[2] = _RecordingHuman(requests);
      final table = Table(setup: shortMatch(8), drivers: drivers);
      unawaited(table.run());
      while (requests.isEmpty) {
        await Future<void>.delayed(Duration.zero);
      }
      table.stop();
      expect(requests.single.botAnswered, isNull);
      expect(table.longestBotMove[2], Duration.zero);
    });

    test('a bot that is late 3 times: the match reaches its end', () async {
      final silent = SilentBot(randomSpec(4, 3), silentRequests: 3);
      final drivers = randomDrivers(4);
      drivers[3] = BotDriver(silent);
      final snapshots = <TableSnapshot>[];
      final lines = <String>[];
      final report = await runMatch(
        setup: shortMatch(4),
        drivers: drivers,
        botTimeLimit: limit,
        onSnapshot: snapshots.add,
        log: lines.add,
      );
      expect(report.finished, isTrue);
      expect(report.faults, hasLength(3));
      expect(
        report.faults.map((fault) => fault.kind),
        everyElement(BotFaultKind.timeout),
      );
      expectFallbackAfterFaults(report.faults, snapshots);
      // The table does not print: it writes a log line for each fault.
      expect(lines, hasLength(3));
      expect(lines.first, startsWith('bot fault: timeout, seat 3'));
    });

    test('the answer of a late bot is dropped', () async {
      // Seat 0 answers "Grand Tichu" after 3 time limits. Seat 2 is a human
      // that does not answer, so the match waits while the late answer
      // comes in.
      final late = LateBot(randomSpec(6, 0), limit * 3);
      final human = WaitingHuman();
      final drivers = randomDrivers(6);
      drivers[0] = BotDriver(late);
      drivers[2] = human;
      final table = Table(
        setup: shortMatch(6),
        drivers: drivers,
        botTimeLimit: limit,
      );
      final done = table.run();
      await Future<void>.delayed(limit * 5);

      expect(late.answeredLate, isTrue);
      expect(table.faults, hasLength(1));
      expect(table.faults.single.kind, BotFaultKind.timeout);
      expect(table.faults.single.seat, 0);
      // The table played "no Grand Tichu" for seat 0, not the late call,
      // and the late answer did not move the match.
      final state = table.snapshot.state;
      expect(state.phase, Phase.grandTichu);
      expect(state.grandTichuDecided, [true, true, false, true]);
      expect(state.calls[0], TichuCall.none);
      expect(table.snapshot.stateVersion, 3);
      expect(human.hasOpenRequest, isTrue);

      table.replaceDriver(2, BotDriver.fromSpec(randomSpec(6, 2)));
      expect((await done).phase, Phase.matchEnd);
      expect(table.faults, hasLength(1));
    });
  });

  group('E01-REQ-22, INV-1 illegal bot move', () {
    test('the table plays the fallback move and records a fault', () async {
      final illegal = IllegalBot(randomSpec(8, 1));
      final drivers = randomDrivers(8);
      drivers[1] = BotDriver(illegal);
      final snapshots = <TableSnapshot>[];
      final report = await runMatch(
        setup: shortMatch(8),
        drivers: drivers,
        onSnapshot: snapshots.add,
      );
      expect(report.finished, isTrue);
      final faults = report.faults;
      // Every answer of the bot is a fault, and the match still ends.
      expect(faults, hasLength(illegal.requests));
      for (final fault in faults) {
        expect(fault.kind, BotFaultKind.illegalMove);
        expect(fault.seat, 1);
        expect(fault.spec, randomSpec(8, 1));
        expect(fault.move, IllegalBot.illegalMove);
        expect(fault.reason, isNotNull);
      }
      expect(faults.first.reason, RejectReason.wrongPhase);
      expect(
        faults.where((fault) => fault.mustAct),
        hasLength(illegal.mustActRequests),
      );
      expect(illegal.mustActRequests, greaterThan(10));
      expectFallbackAfterFaults(faults, snapshots);
      // An illegal optional move is a fault too, and no move is played.
      expect(faults.where((fault) => !fault.mustAct), isNotEmpty);
    });

    test('"no move" from a bot that must act is an illegal move', () async {
      final noMove = NoMoveBot(randomSpec(9, 2), 6);
      final drivers = randomDrivers(9);
      drivers[2] = BotDriver(noMove);
      final snapshots = <TableSnapshot>[];
      final report = await runMatch(
        setup: shortMatch(9),
        drivers: drivers,
        onSnapshot: snapshots.add,
      );
      expect(report.finished, isTrue);
      expect(noMove.mustActNulls, greaterThan(0));
      // "No move" is allowed when the seat need not act.
      expect(report.faults, hasLength(noMove.mustActNulls));
      for (final fault in report.faults) {
        expect(fault.kind, BotFaultKind.illegalMove);
        expect(fault.mustAct, isTrue);
        expect(fault.move, isNull);
        expect(fault.reason, isNull);
      }
      expectFallbackAfterFaults(report.faults, snapshots);
    });
  });

  group('AD-4 seat drivers', () {
    test('a driver with an open request is replaced: the table asks the '
        'new driver and the match ends', () async {
      final human = WaitingHuman();
      final drivers = randomDrivers(12);
      drivers[2] = human;
      final snapshots = <TableSnapshot>[];
      final table = Table(
        setup: shortMatch(12),
        drivers: drivers,
        onSnapshot: snapshots.add,
      );
      final done = table.run();

      // The bots answer "Grand Tichu?"; then the table waits for seat 2.
      await pumpEventQueue();
      expect(table.snapshot.state.phase, Phase.grandTichu);
      expect(table.snapshot.state.grandTichuDecided, [true, true, false, true]);
      expect(table.snapshot.holders[2], const HumanHolder('Q'));
      expect(human.hasOpenRequest, isTrue);
      expect(human.requests.last.mustAct, isTrue);
      expect(human.requests.last.seat, 2);
      expect(human.requests.last.stateVersion, table.snapshot.stateVersion);
      expect(human.requests.last.state, same(table.snapshot.state));
      final version = table.snapshot.stateVersion;
      final requests = human.requests.length;

      final bot = RecordingBot(randomSpec(12, 2));
      table.replaceDriver(2, BotDriver(bot));

      // The open request is cancelled, and the new holder is published
      // with the next state version and the same game state.
      expect(human.hasOpenRequest, isFalse);
      expect(table.snapshot.stateVersion, version + 1);
      expect(table.snapshot.holders[2], BotHolder(randomSpec(12, 2)));
      expect(snapshots.last, table.snapshot);
      expect(snapshots.last.state, same(snapshots[snapshots.length - 2].state));

      final last = await done;
      expect(last.phase, Phase.matchEnd);
      expect(table.faults, isEmpty);
      // The new driver was asked about the same game state first.
      expect(bot.requests.first.view, viewFor(snapshots[version].state, 2));
      expect(bot.requests.first.mustAct, isTrue);
      expect(human.requests, hasLength(requests));
      for (var i = 0; i < snapshots.length; i++) {
        expect(snapshots[i].stateVersion, i);
      }
    });

    test(
      'replaceDriver cancels the open request of every seat before it '
      'publishes the snapshot, and the table asks every seat again',
      () async {
        final humans = [
          for (var seat = 0; seat < seatCount; seat++) WaitingHuman(),
        ];
        final openAtSnapshot = <List<bool>>[];
        final table = Table(
          setup: shortMatch(16),
          drivers: humans,
          onSnapshot: (_) => openAtSnapshot.add([
            for (final human in humans) human.hasOpenRequest,
          ]),
        );
        final done = table.run();
        await pumpEventQueue();
        expect([
          for (final human in humans) human.hasOpenRequest,
        ], everyElement(isTrue));

        final next = WaitingHuman();
        table.replaceDriver(2, next);

        // A driver that answers a request from now on answers a request of
        // the table as it is after the replacement.
        expect(openAtSnapshot.last, everyElement(isFalse));
        await pumpEventQueue();
        expect(next.hasOpenRequest, isTrue);
        for (final seat in [0, 1, 3]) {
          expect(humans[seat].hasOpenRequest, isTrue);
          expect(humans[seat].requests, hasLength(2));
          expect(humans[seat].cancels, 1);
          expect(humans[seat].requests.last.stateVersion, 1);
        }
        expect(humans[2].requests, hasLength(1));
        table.stop();
        await done;
      },
    );

    test('a bot with an open request is replaced before its time limit: '
        'no fault', () async {
      final silent = SilentBot(randomSpec(13, 0));
      final drivers = randomDrivers(13);
      drivers[0] = BotDriver(silent);
      // The time limit is 10 s: the test ends long before.
      final table = Table(setup: shortMatch(13), drivers: drivers);
      final done = table.run();
      await pumpEventQueue();
      expect(silent.requests, 1);
      expect(table.snapshot.stateVersion, 0);

      table.replaceDriver(0, BotDriver.fromSpec(randomSpec(13, 0)));
      final last = await done;
      expect(last.phase, Phase.matchEnd);
      expect(table.faults, isEmpty);
      expect(silent.requests, 1);
    }, timeout: const Timeout(Duration(seconds: 8)));

    test('a rejected move of a human goes back to its driver and the wait '
        'goes on', () async {
      final human = ScriptedHuman('Q', illegalProposals: 2);
      final drivers = randomDrivers(14);
      drivers[1] = human;
      final snapshots = <TableSnapshot>[];
      final report = await runMatch(
        setup: shortMatch(14),
        drivers: drivers,
        onSnapshot: snapshots.add,
      );
      expect(report.finished, isTrue);
      // A human has no time limit and makes no bot fault.
      expect(report.faults, isEmpty);
      expect(report.longestBotMove[1], Duration.zero);
      expect(human.rejections, [
        (const Pass(), RejectReason.wrongPhase),
        (const Pass(), RejectReason.wrongPhase),
      ]);
      // After each rejection the table asked the same seat again about the
      // same game state.
      for (final next in human.requestsAtRejection) {
        expect(human.requests[next].mustAct, isTrue);
        expect(
          human.requests[next].stateVersion,
          human.requests[next - 1].stateVersion,
        );
      }
      expect(human.requestsAtRejection, hasLength(2));
      // The human was also asked about optional moves, and the table
      // cancelled the requests that another seat overtook.
      expect(human.optionalRequests, greaterThan(0));
      expect(human.cancels, greaterThan(0));
      for (final request in human.requests) {
        expect(request.seat, 1);
        expect(request.state, same(snapshots[request.stateVersion].state));
        expect(request.mustAct, seatsToAct(request.state).contains(1));
      }
      expect(snapshots.first.holders[1], const HumanHolder('Q'));
    });

    // Rule reference, Tichu calls: no call while some seats have given
    // their exchange cards and some have not. So the bots give their cards
    // after the humans.
    test(
      'a human can call Tichu before the exchange at a table with bots',
      () async {
        final human = CallingHuman();
        final drivers = randomDrivers(21);
        drivers[2] = human;
        final snapshots = <TableSnapshot>[];
        late final Table table;
        table = Table(
          setup: shortMatch(21),
          drivers: drivers,
          onSnapshot: (snapshot) {
            snapshots.add(snapshot);
            if (snapshot.state.phase == Phase.playing) table.stop();
          },
        );
        final state = await table.run();
        expect(human.rejections, isEmpty);
        expect(state.calls[2], TichuCall.tichu);
        // The human gave its cards before every bot.
        final first = snapshots.firstWhere(
          (snapshot) => snapshot.state.exchanges.any((cards) => cards != null),
        );
        expect(first.state.exchanges[2], isNotNull);
        expect(first.state.exchanges.where((cards) => cards != null).length, 1);
      },
    );

    test('a bot takes a seat over and gives it back', () async {
      final human = ScriptedHuman('Q');
      final drivers = randomDrivers(15);
      drivers[3] = human;
      late final Table table;
      var replacements = 0;
      table = Table(
        setup: shortMatch(15),
        drivers: drivers,
        onSnapshot: (snapshot) {
          // Called for the snapshot of each replacement too: the counter
          // goes up before the call of replaceDriver.
          if (snapshot.stateVersion == 20 && replacements == 0) {
            replacements++;
            table.replaceDriver(3, BotDriver.fromSpec(randomSpec(15, 3)));
          } else if (snapshot.stateVersion == 60 && replacements == 1) {
            replacements++;
            table.replaceDriver(3, human);
          }
        },
      );
      final last = await table.run();
      expect(last.phase, Phase.matchEnd);
      expect(replacements, 2);
      expect(table.faults, isEmpty);
      expect(table.snapshot.holders[3], const HumanHolder('Q'));
      // The human was asked before the take-over and after it gave the
      // seat back, and not between.
      for (final request in human.requests) {
        expect(
          request.stateVersion <= 20 || request.stateVersion >= 61,
          isTrue,
          reason: 'state version ${request.stateVersion}',
        );
      }
      expect(human.requests.first.stateVersion, lessThan(20));
      expect(human.requests.last.stateVersion, greaterThan(61));
    });
  });
  group('E03-REQ-28, INV-1 driver change window', () {
    /// The places where the loop takes the answer of a driver. Each one
    /// gives a table that waits for the driver of seat 0, and the function
    /// that lets that driver answer with a call.
    ///
    /// In the first 2 the human of seat 1 proposes a pass in the same
    /// moment, just before: the table rejects it and then finds the answer
    /// of seat 0 already there. It takes such an answer one microtask
    /// later, and the driver of the seat can change in between.
    final cases =
        <
          String,
          (Table, void Function()) Function(
            void Function(TableSnapshot snapshot) onSnapshot,
          )
        >{
          'the proposal of a human': (onSnapshot) {
            final old = ManualHuman('Old');
            final other = ManualHuman('Other');
            final table = Table(
              setup: shortMatch(31),
              drivers: [old, other, WaitingHuman(), WaitingHuman()],
              onSnapshot: onSnapshot,
            );
            return (
              table,
              () {
                other.answer(const Pass());
                old.answer(const GrandTichuDecision(true));
              },
            );
          },
          'the answer of a bot that must act': (onSnapshot) {
            final answer = Completer<Move?>();
            final old = ScriptBot(randomSpec(31, 0), (_) => answer.future);
            final other = ManualHuman('Other');
            final table = Table(
              setup: shortMatch(31),
              drivers: [BotDriver(old), other, WaitingHuman(), WaitingHuman()],
              onSnapshot: onSnapshot,
            );
            return (
              table,
              () {
                other.answer(const Pass());
                answer.complete(const GrandTichuDecision(true));
              },
            );
          },
          'the answer of a bot to the call request': (onSnapshot) {
            final answer = Completer<Move?>();
            final old = ScriptBot(
              randomSpec(31, 0),
              onCallRequest((_) => answer.future),
            );
            final table = Table(
              setup: shortMatch(31),
              drivers: [
                BotDriver(old),
                for (var seat = 1; seat < seatCount; seat++)
                  BotDriver(
                    ScriptBot(
                      randomSpec(31, seat),
                      onCallRequest((_) => Future.value()),
                    ),
                  ),
              ],
              onSnapshot: onSnapshot,
            );
            return (table, () => answer.complete(const CallTichu()));
          },
        };

    for (final MapEntry(key: what, value: open) in cases.entries) {
      test('$what, and replaceDriver in each microtask after it: no '
          'snapshot after the snapshot of the replacement holds a move of '
          'the old driver', () async {
        final applied = <int, bool>{};
        for (var k = 0; k <= 8; k++) {
          final snapshots = <TableSnapshot>[];
          final (table, answer) = open(snapshots.add);
          final done = table.run();
          await pumpEventQueue();
          expect(table.snapshot.state.calls[0], TichuCall.none);

          answer();
          for (var hop = 0; hop < k; hop++) {
            await null;
          }
          table.replaceDriver(0, ManualHuman('New'));
          final at = snapshots.length - 1;
          await pumpEventQueue();

          expect(snapshots[at].holders[0], const HumanHolder('New'));
          // The table took the move before the replacement, or never.
          final call = snapshots[at].state.calls[0];
          for (final later in snapshots.skip(at + 1)) {
            expect(later.state.calls[0], call, reason: 'k = $k, $later');
          }
          expect(table.snapshot.state.calls[0], call, reason: 'k = $k');
          applied[k] = call != TichuCall.none;
          table.stop();
          await done;
        }
        // The hops reach from an answer that the table has not seen to a
        // move that it has applied: the window lies between them.
        expect(applied[0], isFalse);
        expect(applied[8], isTrue);
      });

      test('$what, and stop in each microtask after it: no further '
          'snapshot comes', () async {
        for (var k = 0; k <= 8; k++) {
          final snapshots = <TableSnapshot>[];
          final (table, answer) = open(snapshots.add);
          final done = table.run();
          await pumpEventQueue();

          answer();
          for (var hop = 0; hop < k; hop++) {
            await null;
          }
          table.stop();
          final count = snapshots.length;
          final last = await done;
          await pumpEventQueue();

          expect(snapshots, hasLength(count), reason: 'k = $k');
          expect(last, same(snapshots.last.state), reason: 'k = $k');
        }
      });
    }
  });

  group('E02-REQ-05 call before the exchange', () {
    test('the table asks each bot seat one time for a call before it asks '
        'any seat for exchange cards', () async {
      // Every request of the match in the order of the table.
      final asked = <(int, BotRequest)>[];
      final bots = [
        for (var seat = 0; seat < seatCount; seat++)
          RecordingBot(
            randomSpec(31, seat),
            onRequest: (request) => asked.add((seat, request)),
          ),
      ];
      final report = await runMatch(
        setup: shortMatch(31),
        drivers: [for (final bot in bots) BotDriver(bot)],
      );
      expect(report.finished, isTrue);
      expect(report.faults, isEmpty);

      for (var round = 0; round < report.rounds; round++) {
        final exchange = [
          for (final (seat, request) in asked)
            if (request.view.roundIndex == round &&
                request.view.phase == Phase.exchange)
              (seat, request),
        ];
        final calls = exchange.where((entry) => isCallRequest(entry.$2));
        // Each seat with no Grand Tichu call is asked one time, in seat
        // order.
        final grandTichu = exchange.first.$2.view.calls;
        expect(
          [for (final (seat, _) in calls) seat],
          [
            for (var seat = 0; seat < seatCount; seat++)
              if (grandTichu[seat] == TichuCall.none) seat,
          ],
          reason: 'round $round',
        );
        // The call requests come first, and no seat has given cards.
        expect(
          exchange.take(calls.length).every((entry) => isCallRequest(entry.$2)),
          isTrue,
          reason: 'round $round',
        );
        for (final (_, request) in calls) {
          expect(request.view.exchanged, everyElement(isFalse));
          expect(legalMovesInView(request.view), contains(const CallTichu()));
        }
        // Then each seat is asked for its cards. Seat 0 can get a second
        // request: a random bot answers its first one with a call in 1 of
        // 20 cases.
        final cards = exchange.skip(calls.length);
        expect(cards.every((entry) => entry.$2.mustAct), isTrue);
        expect({for (final (seat, _) in cards) seat}, {0, 1, 2, 3});
        expect(
          cards.where((entry) => entry.$1 != 0),
          hasLength(seatCount - 1),
          reason: 'round $round',
        );
      }
    });

    test('a CallTichu answer to the call request is applied', () async {
      final caller = ScriptBot(
        randomSpec(32, 1),
        onCallRequest((_) => Future.value(const CallTichu())),
      );
      final drivers = randomDrivers(32);
      drivers[1] = BotDriver(caller);
      final snapshots = <TableSnapshot>[];
      late final Table table;
      table = Table(
        setup: shortMatch(32),
        drivers: drivers,
        onSnapshot: (snapshot) {
          snapshots.add(snapshot);
          if (snapshot.state.phase == Phase.playing) table.stop();
        },
      );
      final state = await table.run();
      expect(table.faults, isEmpty);
      expect(state.calls[1], TichuCall.tichu);
      // The call is in the game state before any seat gives its cards.
      final called = snapshots.firstWhere(
        (snapshot) => snapshot.state.calls[1] == TichuCall.tichu,
      );
      expect(called.state.phase, Phase.exchange);
      expect(called.state.exchanges, everyElement(isNull));
      // The seat is asked one time: it has no call request after its call.
      expect(caller.requests.where(isCallRequest), hasLength(1));
    });

    test('exchange cards as the answer to the call request: a bot fault and '
        'no move', () async {
      final cards = <Move>[];
      final eager = ScriptBot(
        randomSpec(33, 2),
        onCallRequest((request) {
          // A legal move of the engine, and no answer to the call request.
          final move = ExchangeCards(request.view.hand.sublist(0, 3));
          expect(legalMovesInView(request.view), contains(move));
          cards.add(move);
          return Future.value(move);
        }),
      );
      final drivers = randomDrivers(33);
      drivers[2] = BotDriver(eager);
      final snapshots = <TableSnapshot>[];
      late final Table table;
      table = Table(
        setup: shortMatch(33),
        drivers: drivers,
        onSnapshot: (snapshot) {
          snapshots.add(snapshot);
          if (snapshot.state.phase == Phase.playing) table.stop();
        },
      );
      await table.run();
      expect(cards, hasLength(1));
      expect(table.faults, hasLength(1));
      final fault = table.faults.single;
      expect(fault.kind, BotFaultKind.illegalMove);
      expect(fault.seat, 2);
      expect(fault.mustAct, isFalse);
      expect(fault.move, cards.single);
      expect(fault.reason, isNull);
      expect('$fault', contains('no Tichu call'));
      // No move was played for the fault: the cards of the seat came with
      // its own request for them.
      final before = snapshots[fault.stateVersion].state;
      expect(before.exchanges, everyElement(isNull));
      expect(snapshots[fault.stateVersion + 1].state.exchanges[2], isNull);
      expect(
        eager.requests.where(
          (request) => request.mustAct && request.view.phase == Phase.exchange,
        ),
        hasLength(1),
      );
    });

    test('a bot that is late on the call request: a fault, no move, and '
        'the exchange goes on', () async {
      final silent = ScriptBot(
        randomSpec(34, 0),
        onCallRequest((_) => Completer<Move?>().future),
      );
      final drivers = randomDrivers(34);
      drivers[0] = BotDriver(silent);
      late final Table table;
      table = Table(
        setup: shortMatch(34),
        drivers: drivers,
        botTimeLimit: const Duration(milliseconds: 50),
        onSnapshot: (snapshot) {
          if (snapshot.state.phase == Phase.playing) table.stop();
        },
      );
      final state = await table.run();
      expect(state.phase, Phase.playing);
      expect(silent.requests.where(isCallRequest), hasLength(1));
      expect(table.faults, hasLength(1));
      expect(table.faults.single.kind, BotFaultKind.timeout);
      expect(table.faults.single.mustAct, isFalse);
    });

    test('a seat that called Grand Tichu has no call request', () async {
      final grand = ScriptBot(
        randomSpec(35, 3),
        (request) => request.view.phase == Phase.grandTichu
            ? Future.value(const GrandTichuDecision(true))
            : null,
      );
      final drivers = randomDrivers(35);
      drivers[3] = BotDriver(grand);
      final report = await runMatch(
        setup: shortMatch(35),
        drivers: drivers,
        maxRounds: 3,
      );
      expect(report.faults, isEmpty);
      expect(grand.requests.where(isCallRequest), isEmpty);
      expect(
        grand.requests.where((request) => request.view.phase == Phase.exchange),
        isNotEmpty,
      );
    });

    test('with a human: the call of a bot is in the game state before the '
        'human gives its cards', () async {
      final caller = ScriptBot(
        randomSpec(36, 1),
        onCallRequest((_) => Future.value(const CallTichu())),
      );
      final others = [
        for (final seat in [0, 3]) RecordingBot(randomSpec(36, seat)),
      ];
      final humanRequests = <MoveRequest>[];
      late final Table table;
      final human = ExchangeWaitingHuman((request) {
        humanRequests.add(request);
        // The table has asked every bot for its call: the match now waits
        // for the cards of the human.
        if (request.state.calls[1] == TichuCall.tichu) {
          scheduleMicrotask(table.stop);
        }
      });
      table = Table(
        setup: shortMatch(36),
        drivers: [
          BotDriver(others[0]),
          BotDriver(caller),
          human,
          BotDriver(others[1]),
        ],
      );
      final state = await table.run();
      expect(table.faults, isEmpty);
      expect(state.phase, Phase.exchange);
      expect(state.calls[1], TichuCall.tichu);
      // The human was asked for its cards only when every bot had its call
      // request, and no seat has given cards.
      expect(humanRequests, isNotEmpty);
      for (final request in humanRequests) {
        expect(request.mustAct, isTrue);
        expect(request.state.calls[1], TichuCall.tichu);
        expect(request.state.exchanges, everyElement(isNull));
      }
      expect(state.exchanges, everyElement(isNull));
      for (final bot in others) {
        // A random bot can answer its call request with a call. Then it
        // has no second one.
        expect(bot.requests.where(isCallRequest), hasLength(1));
        // No bot was asked for its cards before the human gave its cards.
        expect(
          bot.requests.where(
            (request) =>
                request.mustAct && request.view.phase == Phase.exchange,
          ),
          isEmpty,
        );
      }
      expect(caller.requests.where(isCallRequest), hasLength(1));
    });
  });

  group('a table that goes on from a snapshot (AD-5, AD-8)', () {
    test('a resumed table plays the match to its end and counts the state '
        'version on', () async {
      const seed = 31;
      final written = <TableSnapshot>[];
      await runMatch(
        setup: shortMatch(seed),
        drivers: randomDrivers(seed),
        onSnapshot: written.add,
      );
      // One start in each phase, and one in the middle of a trick.
      final starts = <int>{
        for (final phase in Phase.values)
          written.indexWhere((snapshot) => snapshot.state.phase == phase),
        written.indexWhere((snapshot) => snapshot.state.trick.length >= 2),
        written.length - 2,
      };
      expect(starts, isNot(contains(-1)));
      expect(starts.length, greaterThanOrEqualTo(6));

      for (final start in starts) {
        // The saved match: the JSON text of the snapshot.
        final text = jsonEncode(written[start].toJson());
        final saved = TableSnapshot.fromJson(jsonDecode(text));
        final snapshots = <TableSnapshot>[];
        final table = Table.resume(
          snapshot: saved,
          drivers: randomDrivers(seed),
          onSnapshot: snapshots.add,
        );
        expect(table.snapshot, written[start]);
        final last = await table.run();

        expect(last.phase, Phase.matchEnd, reason: 'start $start');
        expect(table.faults, isEmpty);
        // The first snapshot is the saved one, with its state version and
        // the finished tricks of its round. Each accepted move adds 1.
        expect(snapshots.first, written[start]);
        expect(snapshots.first.state.tricks, written[start].state.tricks);
        for (var i = 0; i < snapshots.length; i++) {
          expect(snapshots[i].stateVersion, start + i, reason: 'start $start');
          expect(snapshots[i].holders, written[start].holders);
          expect(snapshots[i].state.setup, shortMatch(seed));
        }
        // Each state comes from the state before it through one legal
        // move.
        for (var i = 1; i < snapshots.length; i++) {
          expect(
            oneMoveApart(snapshots[i - 1].state, snapshots[i].state),
            isTrue,
            reason: 'start $start, snapshot $i',
          );
        }
        expect(snapshots.last.state, same(last));
        if (written[start].state.phase == Phase.matchEnd) {
          // Nothing to play: the saved snapshot is the only one.
          expect(snapshots, hasLength(1));
        } else {
          expect(snapshots.length, greaterThan(1));
        }
      }
    });

    test('a table of 4 bots that resumes from the same snapshot twice plays '
        'the same match twice', () async {
      final written = <TableSnapshot>[];
      await runMatch(
        setup: shortMatch(32),
        drivers: randomDrivers(32),
        onSnapshot: written.add,
      );
      Future<List<TableSnapshot>> resume() async {
        final snapshots = <TableSnapshot>[];
        await Table.resume(
          snapshot: TableSnapshot.fromJson(throughText(written[50].toJson())),
          drivers: randomDrivers(32),
          onSnapshot: snapshots.add,
        ).run();
        return snapshots;
      }

      final first = await resume();
      expect(await resume(), first);
      expect(first.last.state.phase, Phase.matchEnd);
    });

    test('the holders of the drivers must equal the holders of the '
        'snapshot', () async {
      final written = <TableSnapshot>[];
      await runMatch(
        setup: shortMatch(33),
        drivers: [
          ScriptedHuman('Q'),
          for (var seat = 1; seat < seatCount; seat++)
            BotDriver.fromSpec(randomSpec(33, seat)),
        ],
        maxRounds: 1,
        onSnapshot: written.add,
      );
      final snapshot = written[20];
      List<SeatDriver> drivers({String name = 'Q', int botSeed = 33}) => [
        ScriptedHuman(name),
        for (var seat = 1; seat < seatCount; seat++)
          BotDriver.fromSpec(randomSpec(botSeed, seat)),
      ];

      // The same players: the match goes on.
      final table = Table.resume(snapshot: snapshot, drivers: drivers());
      expect(table.snapshot, snapshot);
      expect((await table.run()).phase, Phase.matchEnd);

      expect(
        () => Table.resume(
          snapshot: snapshot,
          drivers: drivers(name: 'R'),
        ),
        throwsArgumentError,
      );
      expect(
        () => Table.resume(snapshot: snapshot, drivers: drivers(botSeed: 34)),
        throwsArgumentError,
      );
      expect(
        () => Table.resume(snapshot: snapshot, drivers: randomDrivers(33)),
        throwsArgumentError,
      );
      expect(
        () =>
            Table.resume(snapshot: snapshot, drivers: drivers().sublist(0, 3)),
        throwsArgumentError,
      );
      expect(
        () => Table.resume(
          snapshot: snapshot,
          drivers: drivers(),
          botTimeLimit: const Duration(seconds: 1),
          botBudget: const Duration(seconds: 2),
        ),
        throwsArgumentError,
      );
    });
  });
}

/// A human driver that keeps each request of the table and never answers.
class _RecordingHuman implements SeatDriver {
  _RecordingHuman(this.requests);

  final List<MoveRequest> requests;

  @override
  SeatHolder get holder => const HumanHolder('Q');

  @override
  Future<Move?> requestMove(MoveRequest request) {
    requests.add(request);
    return Completer<Move?>().future;
  }

  @override
  void cancelRequest() {}

  @override
  void moveRejected(Move move, RejectReason reason) {}
}

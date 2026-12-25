import 'dart:async';
import 'dart:convert';

import 'package:test/test.dart';
import 'package:tichu_bots/tichu_bots.dart';
import 'package:tichu_engine/tichu_engine.dart';
import 'package:tichu_table/tichu_table.dart';

import 'helpers.dart';

/// The move that the scripted player proposes in [view], from the legal
/// moves alone: a pass when a pass is legal, else the first move that is
/// not a call. Null when the seat has no such move.
Move? scriptedMove(SessionView view) {
  final moves = view.legalMoves;
  if (moves.contains(const Pass())) return const Pass();
  for (final move in moves) {
    if (move is CallTichu) continue;
    if (move is GrandTichuDecision && move.call) continue;
    return move;
  }
  return null;
}

/// Plays the seat of [session] through `send`: one move for each view in
/// which the match waits for the seat. Records every view and every answer
/// of `send`.
class ScriptedPlayer {
  ScriptedPlayer(this.session, {this.onView}) {
    views.add(session.view);
    session.addListener(_onView);
    _act();
  }

  final GameSession session;
  final void Function(SessionView view)? onView;
  final views = <SessionView>[];
  final answers = <(Move, RejectReason?)>[];
  bool _sending = false;

  void _onView() {
    views.add(session.view);
    onView?.call(session.view);
    _act();
  }

  void _act() {
    if (_sending || !session.view.mustAct) return;
    final move = scriptedMove(session.view)!;
    _sending = true;
    unawaited(
      session.send(move).then((reason) {
        answers.add((move, reason));
        _sending = false;
        _act();
      }),
    );
  }
}

/// Fake time for the bot pace: timers that fire when the test moves the
/// clock.
class FakeClock {
  Duration now = Duration.zero;
  final _timers = <_FakeTimer>[];

  Timer createTimer(Duration duration, void Function() callback) {
    final timer = _FakeTimer(this, now + duration, callback);
    _timers.add(timer);
    return timer;
  }

  bool get hasTimers => _timers.isNotEmpty;

  /// Moves the clock to its next timer and fires it.
  void fireNext() {
    _timers.sort((a, b) => a.due.compareTo(b.due));
    final timer = _timers.removeAt(0);
    now = timer.due;
    timer.callback();
  }
}

class _FakeTimer implements Timer {
  _FakeTimer(this.clock, this.due, this.callback);

  final FakeClock clock;
  final Duration due;
  final void Function() callback;

  @override
  void cancel() => clock._timers.remove(this);

  @override
  bool get isActive => clock._timers.contains(this);

  @override
  int get tick => 0;
}

/// Lets every microtask and every timer of zero length run.
Future<void> settle() async {
  for (var i = 0; i < 5; i++) {
    await Future<void>.delayed(Duration.zero);
  }
}

/// The seat whose move made [next] from [previous], for two views in a
/// row of the phases `playing` and `dragonGift`.
int moverOf(SeatView previous, SeatView next) {
  for (var seat = 0; seat < seatCount; seat++) {
    if (previous.calls[seat] != next.calls[seat]) return seat;
  }
  if (next.trick.length > previous.trick.length) return next.trick.last.seat;
  // A pass, a Dragon trick that was given away, or a play that ended the
  // trick or the round: the seat at turn.
  return previous.turn!;
}

bool isPaced(Phase phase) =>
    phase == Phase.playing || phase == Phase.dragonGift;

void main() {
  group('local game session', () {
    test('a solo session seats the player at seat 0 and 3 random bots', () {
      final session = LocalGameSession.solo(seed: 5, botPace: Duration.zero);
      addTearDown(session.dispose);

      expect(session.seat, 0);
      final view = session.view;
      expect(view.stateVersion, 0);
      expect(view.seat, 0);
      expect(view.holders, [
        const HumanHolder(''),
        for (var seat = 1; seat < seatCount; seat++)
          BotHolder(randomSpec(5, seat)),
      ]);
      final state = newGame(const MatchSetup(seed: 5));
      expect(view.view, viewFor(state, 0));
      expect(view.view.targetPoints, 1000);
      expect(view.legalMoves, legalMoves(state, 0));
      expect(view.mustAct, isTrue);
    });

    test('a solo session seats the bot that the caller names at each bot '
        'seat, with the seed and the level of the seat (E02-REQ-07)', () async {
      final session = LocalGameSession.solo(
        seed: 5,
        targetPoints: 200,
        botIds: {3: RandomBot.id, 2: HeuristicBot.id, 1: HeuristicBot.id},
        botPace: Duration.zero,
      );
      addTearDown(session.dispose);
      expect(session.view.holders, const [
        HumanHolder(''),
        BotHolder(BotSpec(botId: 'heuristic', level: 1, seed: 21)),
        BotHolder(BotSpec(botId: 'heuristic', level: 1, seed: 22)),
        BotHolder(BotSpec(botId: 'random', seed: 23)),
      ]);

      // The match plays to its end against these bots, with no bot fault.
      ScriptedPlayer(session);
      final last = await session.done;
      expect(last.phase, Phase.matchEnd);
      expect(session.botReport.seats.values.map((seat) => seat.faults), [
        0,
        0,
        0,
      ]);

      // A seat with no name gets the random bot.
      final mixed = LocalGameSession.solo(
        seed: 5,
        botIds: {2: HeuristicBot.id},
        botPace: Duration.zero,
      );
      addTearDown(mixed.dispose);
      expect(mixed.view.holders, [
        const HumanHolder(''),
        BotHolder(randomSpec(5, 1)),
        const BotHolder(BotSpec(botId: 'heuristic', level: 1, seed: 22)),
        BotHolder(randomSpec(5, 3)),
      ]);
    });

    test('a solo session takes no bot for the seat of the player, for a '
        'seat that does not exist, and no unknown bot', () {
      for (final botIds in [
        {0: RandomBot.id},
        {4: RandomBot.id},
        {-1: RandomBot.id},
        {2: 'nobody'},
      ]) {
        expect(
          () => LocalGameSession.solo(seed: 1, botIds: botIds),
          throwsArgumentError,
          reason: '$botIds',
        );
      }
    });

    test('the constructor checks its arguments', () {
      const setup = MatchSetup(seed: 1);
      BotSpec spec(int seat) => randomSpec(1, seat);
      expect(
        () => LocalGameSession(setup: setup, bots: {1: spec(1), 2: spec(2)}),
        throwsArgumentError,
      );
      expect(
        () => LocalGameSession(
          setup: setup,
          bots: {0: spec(0), 1: spec(1), 2: spec(2), 3: spec(3)},
        ),
        throwsArgumentError,
      );
      expect(
        () => LocalGameSession(
          setup: setup,
          seat: 4,
          bots: {1: spec(1), 2: spec(2), 3: spec(3)},
        ),
        throwsRangeError,
      );
    });

    test('a scripted player plays a short match to its end through send '
        '(E01-REQ-28)', () async {
      final log = <String>[];
      final session = LocalGameSession(
        setup: shortMatch(21),
        bots: {
          for (var seat = 1; seat < seatCount; seat++)
            seat: randomSpec(21, seat),
        },
        botPace: Duration.zero,
        log: log.add,
      );
      addTearDown(session.dispose);
      final player = ScriptedPlayer(session);

      final last = await session.done;

      expect(last.phase, Phase.matchEnd);
      expect(session.view.view.phase, Phase.matchEnd);
      expect(session.view.view.winningTeam, last.winningTeam);
      expect(session.view.view, viewFor(last, 0));
      expect(session.view.mustAct, isFalse);
      expect(session.view.legalMoves, isEmpty);
      // Each accepted move is one view, and no view is lost.
      for (var i = 0; i < player.views.length; i++) {
        expect(player.views[i].stateVersion, i);
      }
      // The player made every kind of move that a seat must make, and the
      // table accepted each one.
      await settle();
      expect(player.answers, isNotEmpty);
      for (final (move, reason) in player.answers) {
        expect(reason, isNull, reason: '$move');
      }
      final kinds = {for (final (move, _) in player.answers) move.runtimeType};
      expect(
        kinds,
        containsAll([
          GrandTichuDecision,
          ExchangeCards,
          PlayCards,
          Pass,
          StartNextRound,
        ]),
      );
      expect(log, isEmpty);
    });

    test('a view holds the finished tricks of the round (E01-REQ-41) and '
        'no exchange card of another seat before the cards change '
        'hands', () async {
      final snapshots = <TableSnapshot>[];
      final session = LocalGameSession.solo(
        seed: 5,
        targetPoints: 200,
        botPace: Duration.zero,
        onSnapshot: snapshots.add,
      );
      addTearDown(session.dispose);
      final player = ScriptedPlayer(session);
      await session.done;

      expect(player.views.first.view.tricks, isEmpty);
      expect(player.views.length, snapshots.length);
      var hidden = 0;
      var tricksEnded = 0;
      var rounds = 0;
      for (var i = 1; i < player.views.length; i++) {
        final view = player.views[i].view;
        final before = player.views[i - 1].view;
        final state = snapshots[i].state;
        // The tricks of the view are the tricks of the game state: they
        // are public.
        expect(view.tricks, state.tricks, reason: 'view $i');
        if (view.tricks.length > before.tricks.length) {
          expect(view.tricks.length, before.tricks.length + 1);
          tricksEnded++;
        }
        if (view.roundIndex > before.roundIndex) {
          expect(before.tricks, isNotEmpty);
          expect(view.tricks, isEmpty);
          rounds++;
        }
        // A bot has given its cards and another seat has not: the snapshot
        // holds the cards, and the view shows only that the bot is done.
        if (state.phase == Phase.exchange && state.exchanges[1] != null) {
          expect(view.exchanged[1], isTrue);
          expect(view.received, isNull);
          expect(view.hand, state.hands[0]);
          hidden++;
        }
      }
      expect(hidden, greaterThan(0));
      expect(tricksEnded, greaterThan(20));
      expect(rounds, greaterThan(0));
    });

    test('the same seed and the same moves give the same match', () async {
      Future<List<SessionView>> play() async {
        final session = LocalGameSession.solo(
          seed: 8,
          targetPoints: 200,
          botPace: Duration.zero,
        );
        final player = ScriptedPlayer(session);
        await session.done;
        session.dispose();
        return player.views;
      }

      final first = await play();
      final second = await play();
      expect(second.length, first.length);
      expect(second.last.view, first.last.view);
    });

    test('a rejected move returns its reason and the wait goes on '
        '(E01-REQ-31)', () async {
      final session = LocalGameSession.solo(seed: 3, botPace: Duration.zero);
      addTearDown(session.dispose);
      var notified = 0;
      session.addListener(() => notified++);
      await settle();
      // The 3 bots have answered "Grand Tichu?"; the table waits for the
      // player.
      expect(session.view.stateVersion, 3);
      expect(session.view.mustAct, isTrue);
      final hand = session.view.view.hand;

      expect(await session.send(const Pass()), RejectReason.wrongPhase);
      expect(
        await session.send(PlayCards([hand.first])),
        RejectReason.wrongPhase,
      );
      await settle();
      // No new view: the game state did not change.
      expect(session.view.stateVersion, 3);
      expect(session.view.view.hand, hand);
      expect(notified, 3);

      // The wait goes on: the next move is accepted.
      expect(await session.send(const GrandTichuDecision(false)), isNull);
      expect(session.view.view.phase, Phase.exchange);
      expect(session.view.view.hand, hasLength(14));

      // A rejection in the exchange: the same card twice.
      final card = session.view.view.hand.first;
      expect(
        await session.send(ExchangeCards([card, card, card])),
        RejectReason.invalidExchange,
      );
      expect(session.view.view.phase, Phase.exchange);
      expect(session.view.view.exchanged[0], isFalse);
    });

    test('the future of an accepted move completes after the new view '
        '(AD-6)', () async {
      final session = LocalGameSession.solo(seed: 3, botPace: Duration.zero);
      addTearDown(session.dispose);
      await settle();
      final before = session.view.stateVersion;
      final answer = session.send(const GrandTichuDecision(true));
      // Sending is asynchronous: nothing has changed yet.
      expect(session.view.stateVersion, before);
      expect(await answer, isNull);
      expect(session.view.stateVersion, greaterThan(before));
      expect(session.view.view.calls[0], TichuCall.grandTichu);
    });

    test('send with no legal move returns the reason of the engine', () async {
      final session = LocalGameSession.solo(seed: 4, botPace: Duration.zero);
      addTearDown(session.dispose);
      final answers = <Future<RejectReason?>>[];
      SessionView? idle;
      // The first view of the phase `playing` in which the seat has no
      // legal move: not at turn, no bomb, no Tichu call.
      ScriptedPlayer(
        session,
        onView: (view) {
          if (idle != null) return;
          if (view.view.phase != Phase.playing || view.legalMoves.isNotEmpty) {
            return;
          }
          idle = view;
          answers
            ..add(session.send(PlayCards([view.view.hand.first])))
            ..add(session.send(const Pass()))
            ..add(session.send(const GrandTichuDecision(false)));
        },
      );
      while (idle == null) {
        await settle();
      }
      expect(await Future.wait(answers), [
        RejectReason.notYourTurn,
        RejectReason.notYourTurn,
        RejectReason.wrongPhase,
      ]);
    });

    test('send at the end of the match returns a reason', () async {
      final session = LocalGameSession.solo(
        seed: 8,
        targetPoints: 100,
        botPace: Duration.zero,
      );
      addTearDown(session.dispose);
      ScriptedPlayer(session);
      await session.done;
      expect(
        await session.send(const StartNextRound()),
        RejectReason.wrongPhase,
      );
    });

    test('several sends reach the table one after the other', () async {
      final session = LocalGameSession.solo(seed: 3, botPace: Duration.zero);
      addTearDown(session.dispose);
      // Sent before the table has asked the seat.
      expect(await session.send(const GrandTichuDecision(false)), isNull);
      await settle();
      final hand = session.view.view.hand;
      expect(hand, hasLength(14));

      final answers = await Future.wait([
        session.send(const CallTichu()),
        session.send(const CallTichu()),
        session.send(ExchangeCards(hand.sublist(0, 3))),
        session.send(ExchangeCards(hand.sublist(3, 6))),
      ]);

      expect(answers, [
        null,
        RejectReason.tichuAlreadyCalled,
        null,
        RejectReason.alreadyExchanged,
      ]);
      expect(session.view.view.calls[0], TichuCall.tichu);
      expect(session.view.view.given, hand.sublist(0, 3));
    });

    test('a move that meets the move of a bot in the same moment is not '
        'lost', () async {
      // The bot of seat 1 answers "Grand Tichu?" when the test says so. The
      // player sends its answer a number of microtasks later. In some of
      // these runs the table takes the bot first and drops the answer of
      // the player; the session must send it again.
      for (var gap = 0; gap < 12; gap++) {
        final release = Completer<void>();
        final session = LocalGameSession(
          setup: const MatchSetup(seed: 6),
          bots: {
            for (var seat = 1; seat < seatCount; seat++)
              seat: randomSpec(6, seat),
          },
          botPace: Duration.zero,
          botFactory: (spec) => spec == randomSpec(6, 1)
              ? _HeldBot(spec, release.future)
              : RandomBot(spec),
        );
        await settle();
        expect(session.view.stateVersion, 0, reason: 'gap $gap');

        release.complete();
        for (var i = 0; i < gap; i++) {
          await Future<void>.microtask(() {});
        }
        final reason = await session.send(const GrandTichuDecision(true));
        await settle();

        expect(reason, isNull, reason: 'gap $gap');
        expect(session.view.view.phase, Phase.exchange, reason: 'gap $gap');
        expect(
          session.view.view.calls[0],
          TichuCall.grandTichu,
          reason: 'gap $gap',
        );
        session.dispose();
      }
    });

    test('dispose stops the match', () async {
      final session = LocalGameSession.solo(seed: 3, botPace: Duration.zero);
      var notified = 0;
      session.addListener(() => notified++);
      await settle();
      final seen = notified;
      final version = session.view.stateVersion;

      session.dispose();
      final last = await session.done;

      expect(last.phase, Phase.grandTichu);
      expect(
        () => session.send(const GrandTichuDecision(false)),
        throwsStateError,
      );
      await settle();
      expect(notified, seen);
      expect(session.view.stateVersion, version);
      // A second call does nothing.
      session.dispose();
    });

    test('a removed listener is not called', () async {
      final session = LocalGameSession.solo(seed: 3, botPace: Duration.zero);
      addTearDown(session.dispose);
      var calls = 0;
      void listener() => calls++;
      session
        ..addListener(listener)
        ..removeListener(listener);
      await settle();
      expect(session.view.stateVersion, 3);
      expect(calls, 0);
    });

    test('an exception of a bot ends the match with that error', () async {
      final session = LocalGameSession(
        setup: const MatchSetup(seed: 2),
        bots: {
          for (var seat = 1; seat < seatCount; seat++)
            seat: randomSpec(2, seat),
        },
        botPace: Duration.zero,
        botFactory: (spec) =>
            spec == randomSpec(2, 2) ? ThrowingBot(spec) : RandomBot(spec),
      );
      addTearDown(session.dispose);
      expect(session.failure, isNull);
      var failureSeen = false;
      session.addListener(() => failureSeen = session.failure != null);
      await expectLater(session.done, throwsStateError);
      // The screen learns of it: the session keeps the error and calls its
      // listeners.
      expect(session.failure, isStateError);
      expect(failureSeen, isTrue);
    });
  });

  group('bot pace (E01-REQ-32)', () {
    test('a bot move in the phases playing and dragonGift comes at least '
        '1 s after the view before it', () async {
      final clock = FakeClock();
      final times = <Duration>[Duration.zero];
      final session = LocalGameSession.solo(
        seed: 12,
        targetPoints: 200,
        createTimer: clock.createTimer,
      );
      addTearDown(session.dispose);
      expect(session.botPace, const Duration(seconds: 1));
      final player = ScriptedPlayer(
        session,
        onView: (_) => times.add(clock.now),
      );
      var ended = false;
      unawaited(session.done.then((_) => ended = true));

      while (!ended) {
        await settle();
        if (ended) break;
        // The match stands still: only the pace holds a bot back.
        expect(clock.hasTimers, isTrue);
        clock.fireNext();
      }

      final views = player.views;
      expect(views.length, times.length);
      var pacedBotMoves = 0;
      var longestRun = 0;
      var run = 0;
      for (var i = 1; i < views.length; i++) {
        final previous = views[i - 1].view;
        final next = views[i].view;
        final waited = times[i] - times[i - 1];
        if (!isPaced(previous.phase)) {
          // Grand Tichu answers, exchange cards and "ready for the next
          // round" are not held back.
          expect(waited, Duration.zero, reason: 'view $i');
          run = 0;
          continue;
        }
        if (moverOf(previous, next) == 0) {
          // A move of the player is shown at once.
          expect(waited, Duration.zero, reason: 'view $i');
          run = 0;
          continue;
        }
        expect(
          waited,
          greaterThanOrEqualTo(const Duration(seconds: 1)),
          reason: 'view $i',
        );
        pacedBotMoves++;
        run++;
        if (run > longestRun) longestRun = run;
      }
      expect(pacedBotMoves, greaterThan(40));
      // 3 bots played or passed in a row, each one at least 1 s after the
      // bot before it.
      expect(longestRun, greaterThanOrEqualTo(3));
    });

    test('with no pace no timer is started', () async {
      final clock = FakeClock();
      final session = LocalGameSession.solo(
        seed: 12,
        targetPoints: 100,
        botPace: Duration.zero,
        createTimer: clock.createTimer,
      );
      addTearDown(session.dispose);
      ScriptedPlayer(session);
      await session.done;
      expect(clock.hasTimers, isFalse);
      expect(clock.now, Duration.zero);
    });

    test('dispose cancels the timer of the pace', () async {
      final clock = FakeClock();
      final session = LocalGameSession.solo(
        seed: 12,
        createTimer: clock.createTimer,
      );
      final player = ScriptedPlayer(session);
      while (!clock.hasTimers) {
        await settle();
      }
      expect(isPaced(player.views.last.view.phase), isTrue);
      session.dispose();
      expect(clock.hasTimers, isFalse);
      await session.done;
    });

    test('the pace does not turn a bot move into a fault, and a late bot '
        'still gets its fault (INV-6)', () async {
      // The bot of seat 1 needs 60 ms for its first answer. That is longer
      // than the time limit of 30 ms and shorter than the limit of the
      // table, 30 ms plus the pace of 150 ms.
      final log = <String>[];
      final late = <LateBot>[];
      final session = LocalGameSession(
        setup: const MatchSetup(seed: 9, targetPoints: 100),
        bots: {
          for (var seat = 1; seat < seatCount; seat++)
            seat: randomSpec(9, seat),
        },
        botPace: const Duration(milliseconds: 150),
        botTimeLimit: const Duration(milliseconds: 30),
        botFactory: (spec) {
          if (spec != randomSpec(9, 1)) return RandomBot(spec);
          late.add(LateBot(spec, const Duration(milliseconds: 60)));
          return late.single;
        },
        log: log.add,
      );
      addTearDown(session.dispose);

      // The player waits, so the table waits for the bot of seat 1.
      while (session.view.stateVersion < 3) {
        await Future<void>.delayed(const Duration(milliseconds: 20));
      }
      // The late answer was a Grand Tichu call. The table played the
      // fallback move instead: no call.
      expect(late.single.answeredLate, isTrue);
      expect(log, hasLength(1));
      expect(log.single, startsWith('bot fault: timeout, seat 1'));
      expect(session.view.view.grandTichuDecided, [false, true, true, true]);
      expect(session.view.view.calls[1], TichuCall.none);

      // Each bot move of the first tricks waits for the pace, which is
      // longer than the time limit of the bots: no new fault.
      final player = ScriptedPlayer(session);
      var paced = 0;
      session.addListener(() {
        final views = player.views;
        if (views.length > 1 &&
            isPaced(views[views.length - 2].view.phase) &&
            moverOf(views[views.length - 2].view, views.last.view) != 0) {
          paced++;
        }
      });
      while (paced < 4) {
        await Future<void>.delayed(const Duration(milliseconds: 20));
      }
      expect(log, hasLength(1));
    });
  });
  group('bot report (E02-REQ-10)', () {
    test('with a bot pace of 1 s and bots that answer at once, the longest '
        'thinking time of each bot seat is far below 1 s (OKR-4)', () async {
      const pace = Duration(seconds: 1);
      final session = LocalGameSession.solo(
        seed: 12,
        botIds: {1: HeuristicBot.id, 2: RandomBot.id, 3: HeuristicBot.id},
        botPace: pace,
      );
      addTearDown(session.dispose);
      // A new session: nothing is measured yet.
      final first = session.botReport;
      expect(first.resumed, isFalse);
      expect(first.seats.keys, [1, 2, 3]);
      for (final seat in first.seats.values) {
        expect(seat.faults, 0);
      }

      final player = ScriptedPlayer(session);
      var paced = 0;
      final watch = Stopwatch()..start();
      session.addListener(() {
        final views = player.views;
        if (views.length > 1 &&
            isPaced(views[views.length - 2].view.phase) &&
            moverOf(views[views.length - 2].view, views.last.view) != 0) {
          paced++;
        }
      });
      while (paced < 2) {
        await Future<void>.delayed(const Duration(milliseconds: 50));
      }
      // The session held 2 bot moves back for the pace.
      expect(watch.elapsed, greaterThanOrEqualTo(pace));

      final report = session.botReport;
      expect(report.resumed, isFalse);
      expect(report.seats.keys, [1, 2, 3]);
      for (final MapEntry(key: seat, value: bot) in report.seats.entries) {
        expect(
          bot.longestThinkingTime,
          lessThan(const Duration(milliseconds: 500)),
          reason: 'seat $seat',
        );
        expect(bot.faults, 0, reason: 'seat $seat');
        // The moves of the bot at its turn and their time together: each
        // bot has answered "Grand Tichu?" at least, and no move took longer
        // than the longest one.
        expect(bot.moves, greaterThanOrEqualTo(1), reason: 'seat $seat');
        expect(bot.thinkingTime, greaterThan(Duration.zero));
        expect(
          bot.thinkingTime,
          lessThanOrEqualTo(bot.longestThinkingTime * bot.moves),
        );
        expect(bot.meanThinkingTime, bot.thinkingTime ~/ bot.moves);
      }
      // Each bot was asked: a time was measured.
      expect(
        report.seats.values.every(
          (bot) => bot.longestThinkingTime > Duration.zero,
        ),
        isTrue,
      );
      expect(() => report.seats[1] = report.seats[2]!, throwsUnsupportedError);
    });

    test('a bot that does not answer in time: the fault is counted, and '
        'the time limit counts as its thinking time (INV-6)', () async {
      const limit = Duration(milliseconds: 150);
      // The bot of seat 1 never answers its first request. The bot of
      // seat 2 answers its first request after 250 ms: later than the time
      // limit and before the limit of the table, 150 ms plus the pace.
      final session = LocalGameSession(
        setup: const MatchSetup(seed: 9, targetPoints: 100),
        bots: {
          for (var seat = 1; seat < seatCount; seat++)
            seat: randomSpec(9, seat),
        },
        botPace: const Duration(milliseconds: 300),
        botTimeLimit: limit,
        botFactory: (spec) => spec == randomSpec(9, 1)
            ? SilentBot(spec, silentRequests: 1)
            : spec == randomSpec(9, 2)
            ? LateBot(spec, const Duration(milliseconds: 250))
            : RandomBot(spec),
      );
      addTearDown(session.dispose);

      // The player waits. The 3 bots answer the Grand Tichu question, each
      // one with its answer or with the fallback move of the table.
      while (session.view.stateVersion < 3) {
        await Future<void>.delayed(const Duration(milliseconds: 20));
      }
      final report = session.botReport;
      // One move each, the answer to "Grand Tichu?", with the time limit
      // as its time.
      const late = BotSeatReport(
        longestThinkingTime: limit,
        faults: 1,
        moves: 1,
        thinkingTime: limit,
      );
      expect(report.seats[1], late);
      expect(report.seats[2], late);
      expect(report.seats[3]!.faults, 0);
      expect(report.seats[3]!.longestThinkingTime, lessThan(limit));
    });

    test('a bot that proposes an illegal move: the fault is counted', () async {
      final session = LocalGameSession(
        setup: const MatchSetup(seed: 9, targetPoints: 100),
        bots: {
          for (var seat = 1; seat < seatCount; seat++)
            seat: randomSpec(9, seat),
        },
        botPace: Duration.zero,
        botFactory: (spec) =>
            spec == randomSpec(9, 3) ? IllegalBot(spec) : RandomBot(spec),
      );
      addTearDown(session.dispose);
      await settle();
      expect(session.view.view.grandTichuDecided, [false, true, true, true]);
      final report = session.botReport;
      expect(report.seats[1]!.faults, 0);
      expect(report.seats[2]!.faults, 0);
      expect(report.seats[3]!.faults, greaterThanOrEqualTo(1));
      // The report of a disposed session stays.
      session.dispose();
      expect(session.botReport.seats[3], report.seats[3]);
    });

    test('a session that goes on from a saved match says so, and it counts '
        'from there', () async {
      final texts = <String>[];
      final first = LocalGameSession(
        setup: const MatchSetup(seed: 9, targetPoints: 100),
        bots: {
          for (var seat = 1; seat < seatCount; seat++)
            seat: randomSpec(9, seat),
        },
        botPace: Duration.zero,
        botFactory: (spec) =>
            spec == randomSpec(9, 3) ? IllegalBot(spec) : RandomBot(spec),
        onSnapshot: (snapshot) => texts.add(jsonEncode(snapshot.toJson())),
      );
      await settle();
      expect(first.botReport.resumed, isFalse);
      expect(first.botReport.seats[3]!.faults, greaterThanOrEqualTo(1));
      first.dispose();

      // The snapshot holds no fault and no thinking time. No seat is asked
      // before the player gives an answer: the bots have answered.
      final idle = FakeClock();
      final resumed = LocalGameSession.resume(
        TableSnapshot.fromJson(jsonDecode(texts.last)),
        createTimer: idle.createTimer,
      );
      addTearDown(resumed.dispose);
      await settle();
      final report = resumed.botReport;
      expect(report.resumed, isTrue);
      expect(report.seats.keys, [1, 2, 3]);
      for (final seat in report.seats.values) {
        expect(
          seat,
          const BotSeatReport(longestThinkingTime: Duration.zero, faults: 0),
        );
      }
    });
  });

  group('OKR-4 the deals of the search bots in the bot report', () {
    BotSpec searchSpecOf(int seed, int seat) => BotSpec(
      botId: SearchBot.id,
      level: SearchBot.level,
      seed: seed * 4 + seat,
      playouts: 3,
    );

    test('a seat with a search bot that has searched has the fewest deals '
        'of one of its searches; a seat with another bot, or with a search '
        'bot that has not searched, has none', () async {
      // The search bots of the seats 2 and 3, and the heuristic bot.
      final session = LocalGameSession(
        setup: const MatchSetup(seed: 12, targetPoints: 200),
        bots: {
          1: BotSpec(botId: HeuristicBot.id, level: 1, seed: 12 * 4 + 1),
          2: searchSpecOf(12, 2),
          3: searchSpecOf(12, 3),
        },
        botPace: Duration.zero,
      );
      addTearDown(session.dispose);
      // The bots have answered "Grand Tichu?" with no search.
      await settle();
      expect(session.view.view.grandTichuDecided, [false, true, true, true]);
      final first = session.botReport;
      expect(first.seats.keys, [1, 2, 3]);
      for (final seat in first.seats.values) {
        expect(seat.fewestDeals, isNull);
        expect(seat.longestThinkingTime, greaterThan(Duration.zero));
      }

      final player = ScriptedPlayer(session);
      // Until both search bots have searched, or the match ends.
      while (session.view.view.phase != Phase.matchEnd &&
          (session.botReport.seats[2]!.fewestDeals == null ||
              session.botReport.seats[3]!.fewestDeals == null)) {
        await Future<void>.delayed(const Duration(milliseconds: 5));
      }
      expect(player.views.length, greaterThan(4));
      final report = session.botReport;
      // The count of the specification is the number of deals of each
      // search.
      expect(report.seats[2]!.fewestDeals, 3);
      expect(report.seats[3]!.fewestDeals, 3);
      expect(report.seats[1]!.fewestDeals, isNull);
      for (final seat in report.seats.values) {
        expect(seat.faults, 0);
      }
      // The searches, their deals together and their mean. No search of a
      // bot with a deal count and no time limit ends by time.
      for (final seat in [2, 3]) {
        final bot = report.seats[seat]!;
        expect(bot.searches, greaterThanOrEqualTo(1));
        expect(bot.dealsPlayed, 3 * bot.searches);
        expect(bot.meanDeals, 3);
        expect(bot.searchesEndedByTime, 0);
      }
      expect(report.seats[1]!.searches, 0);
      expect(report.seats[1]!.dealsPlayed, 0);
      expect(report.seats[1]!.meanDeals, isNull);
    });

    test('the session asks the bot of each seat for the number when it '
        'builds the report: any bot that counts deals has one', () async {
      final counters = <int, CountingBot>{};
      final session = LocalGameSession(
        setup: const MatchSetup(seed: 9, targetPoints: 100),
        bots: {
          for (var seat = 1; seat < seatCount; seat++)
            seat: randomSpec(9, seat),
        },
        botPace: Duration.zero,
        botFactory: (spec) => spec == randomSpec(9, 2)
            ? RandomBot(spec)
            : counters[spec.seed - 36] = CountingBot(spec),
      );
      addTearDown(session.dispose);
      expect(counters.keys, [1, 3]);
      expect(session.botReport.seats[1]!.fewestDeals, isNull);
      counters[1]!
        ..fewestDeals = 41
        ..searches = 4
        ..dealsPlayed = 250
        ..searchesEndedByTime = 3;
      counters[3]!.fewestDeals = 200;
      var report = session.botReport;
      expect(report.seats[1]!.fewestDeals, 41);
      expect(report.seats[1]!.searches, 4);
      expect(report.seats[1]!.dealsPlayed, 250);
      expect(report.seats[1]!.meanDeals, 62.5);
      expect(report.seats[1]!.searchesEndedByTime, 3);
      expect(report.seats[2]!.fewestDeals, isNull);
      expect(report.seats[2]!.searches, 0);
      expect(report.seats[3]!.fewestDeals, 200);
      counters[1]!.fewestDeals = 7;
      // A report that was built does not change.
      expect(report.seats[1]!.fewestDeals, 41);
      report = session.botReport;
      expect(report.seats[1]!.fewestDeals, 7);
      // The number is a measurement: the match goes on as with 3 random
      // bots.
      await settle();
      expect(session.view.view.grandTichuDecided, [false, true, true, true]);
      expect(report.seats[1]!.faults, 0);
    });

    test('a session that goes on from a saved match counts the deals from '
        'there', () async {
      final texts = <String>[];
      final bots = {
        for (var seat = 1; seat < seatCount; seat++)
          seat: searchSpecOf(5, seat),
      };
      final first = LocalGameSession(
        setup: const MatchSetup(seed: 5, targetPoints: 100),
        bots: bots,
        botPace: Duration.zero,
        onSnapshot: (snapshot) => texts.add(jsonEncode(snapshot.toJson())),
      );
      ScriptedPlayer(first);
      while (first.view.view.phase != Phase.matchEnd &&
          first.botReport.seats.values.any(
            (seat) => seat.fewestDeals == null,
          )) {
        await Future<void>.delayed(const Duration(milliseconds: 5));
      }
      expect(first.botReport.seats.values.map((seat) => seat.fewestDeals), [
        3,
        3,
        3,
      ]);
      first.dispose();

      final idle = FakeClock();
      final resumed = LocalGameSession.resume(
        TableSnapshot.fromJson(jsonDecode(texts.last)),
        createTimer: idle.createTimer,
        botFactory: CountingBot.new,
      );
      addTearDown(resumed.dispose);
      expect(resumed.view.holders.sublist(1), [
        for (final spec in bots.values) BotHolder(spec),
      ]);
      final report = resumed.botReport;
      expect(report.resumed, isTrue);
      for (final seat in report.seats.values) {
        expect(seat.fewestDeals, isNull);
      }
    });

    test('the fewest deals are part of the value of a seat report', () {
      const time = Duration(milliseconds: 40);
      const with41 = BotSeatReport(
        longestThinkingTime: time,
        faults: 0,
        fewestDeals: 41,
      );
      expect(
        with41,
        const BotSeatReport(
          longestThinkingTime: time,
          faults: 0,
          fewestDeals: 41,
        ),
      );
      expect(
        with41.hashCode,
        const BotSeatReport(
          longestThinkingTime: time,
          faults: 0,
          fewestDeals: 41,
        ).hashCode,
      );
      const none = BotSeatReport(longestThinkingTime: time, faults: 0);
      expect(none.fewestDeals, isNull);
      expect(with41, isNot(none));
      expect(
        with41,
        isNot(
          const BotSeatReport(
            longestThinkingTime: time,
            faults: 0,
            fewestDeals: 42,
          ),
        ),
      );
      expect(
        with41.toString(),
        'BotSeatReport(0 moves in ${Duration.zero}, longest $time, 0 faults, '
        '0 searches, 0 deals, fewest 41, 0 ended by time)',
      );
      expect(
        none.toString(),
        'BotSeatReport(0 moves in ${Duration.zero}, longest $time, 0 faults)',
      );
      // Each count is part of the value.
      const full = BotSeatReport(
        longestThinkingTime: time,
        faults: 0,
        moves: 5,
        thinkingTime: Duration(milliseconds: 100),
        fewestDeals: 41,
        searches: 4,
        dealsPlayed: 250,
        searchesEndedByTime: 3,
      );
      BotSeatReport copy({
        int moves = 5,
        int thinkingMs = 100,
        int searches = 4,
        int dealsPlayed = 250,
        int searchesEndedByTime = 3,
      }) => BotSeatReport(
        longestThinkingTime: time,
        faults: 0,
        moves: moves,
        thinkingTime: Duration(milliseconds: thinkingMs),
        fewestDeals: 41,
        searches: searches,
        dealsPlayed: dealsPlayed,
        searchesEndedByTime: searchesEndedByTime,
      );
      expect(full, copy());
      expect(full.hashCode, copy().hashCode);
      expect(full, isNot(copy(moves: 6)));
      expect(full, isNot(copy(thinkingMs: 101)));
      expect(full, isNot(copy(searches: 5)));
      expect(full, isNot(copy(dealsPlayed: 251)));
      expect(full, isNot(copy(searchesEndedByTime: 2)));
      expect(full.meanThinkingTime, const Duration(milliseconds: 20));
      expect(full.meanDeals, 62.5);
      expect(none.meanThinkingTime, isNull);
      expect(none.meanDeals, isNull);
      expect(
        full.toString(),
        'BotSeatReport(5 moves in ${const Duration(milliseconds: 100)}, '
        'longest $time, 0 faults, 4 searches, 250 deals, fewest 41, '
        '3 ended by time)',
      );
    });
  });

  group('snapshots of a local game session (E01-REQ-37)', () {
    test('onSnapshot gets the first snapshot in the constructor and one '
        'after each accepted move, in order', () async {
      final snapshots = <TableSnapshot>[];
      final session = LocalGameSession.solo(
        seed: 6,
        targetPoints: 200,
        botPace: Duration.zero,
        onSnapshot: snapshots.add,
      );
      addTearDown(session.dispose);
      // The first snapshot is there before the constructor returns.
      expect(snapshots, hasLength(1));
      expect(snapshots.single.stateVersion, 0);
      expect(
        snapshots.single.state,
        newGame(const MatchSetup(seed: 6, targetPoints: 200)),
      );
      expect(snapshots.single.state.tricks, isEmpty);

      // At each view the newest snapshot is the one of that view: the
      // session hands the snapshot out before it calls its listeners.
      final player = ScriptedPlayer(
        session,
        onView: (view) {
          expect(snapshots.last.stateVersion, view.stateVersion);
        },
      );
      final last = await session.done;

      expect(last.phase, Phase.matchEnd);
      expect(snapshots.length, player.views.length);
      for (var i = 0; i < snapshots.length; i++) {
        expect(snapshots[i].stateVersion, i);
        expect(snapshots[i].holders, session.view.holders);
        // The view of the session is the view of seat 0 on the snapshot.
        expect(player.views[i].view, viewFor(snapshots[i].state, 0));
      }
      expect(snapshots.last.state, last);
      // The snapshot holds the full game state, also the exchange cards of
      // a bot, which the view hides.
      final exchange = snapshots.firstWhere(
        (snapshot) =>
            snapshot.state.phase == Phase.exchange &&
            snapshot.state.exchanges[1] != null,
      );
      expect(exchange.state.exchanges[1], hasLength(3));
      final view = player.views[exchange.stateVersion].view;
      expect(view.exchanged[1], isTrue);
      expect(view.received, isNull);
    });

    test('a disposed session hands out no snapshot', () async {
      // The player sends a move and leaves, with the dispose a few
      // microtasks after the move.
      for (var gap = 0; gap < 8; gap++) {
        final snapshots = <TableSnapshot>[];
        final session = LocalGameSession.solo(
          seed: 3,
          botPace: Duration.zero,
          onSnapshot: snapshots.add,
        );
        await settle();
        // The 3 bots have answered "Grand Tichu?".
        expect(snapshots, hasLength(4));
        unawaited(session.send(const GrandTichuDecision(false)));
        for (var i = 0; i < gap; i++) {
          await Future<void>.microtask(() {});
        }
        final seen = snapshots.length;
        session.dispose();
        await session.done;
        await settle();
        expect(snapshots, hasLength(seen), reason: 'gap $gap');
        // The last snapshot is the one of the last view.
        expect(snapshots.last.stateVersion, session.view.stateVersion);
      }
    });
  });

  group('a session that goes on from a snapshot (E01-REQ-38)', () {
    /// Plays the solo match with [seed] to its end and returns the JSON
    /// text of each snapshot and the view of each state version.
    Future<({List<String> texts, List<SessionView> views})> written(
      int seed, {
      int seat = 0,
      String playerName = '',
    }) async {
      final texts = <String>[];
      final session = LocalGameSession(
        setup: MatchSetup(seed: seed, targetPoints: 200),
        bots: {
          for (var s = 0; s < seatCount; s++)
            if (s != seat) s: randomSpec(seed, s),
        },
        seat: seat,
        playerName: playerName,
        botPace: Duration.zero,
        onSnapshot: (snapshot) => texts.add(jsonEncode(snapshot.toJson())),
      );
      final player = ScriptedPlayer(session);
      await session.done;
      expect(texts.length, player.views.length);
      return (texts: texts, views: player.views);
    }

    void expectSameView(SessionView actual, SessionView expected) {
      expect(actual.stateVersion, expected.stateVersion);
      expect(actual.seat, expected.seat);
      expect(actual.view, expected.view);
      expect(actual.holders, expected.holders);
      expect(actual.legalMoves, expected.legalMoves);
      expect(actual.view.tricks, expected.view.tricks);
      expect(actual.mustAct, expected.mustAct);
    }

    test('a session that resumes from the JSON text of a snapshot in the '
        'middle of a trick shows the same view as the session that wrote '
        'it', () async {
      final match = await written(14);
      // In the middle of a trick: 2 plays lie on the table, and the player
      // is at turn.
      final start = match.views.indexWhere(
        (view) =>
            view.view.phase == Phase.playing &&
            view.view.trick.length >= 2 &&
            view.mustAct,
      );
      expect(start, greaterThan(0));
      final expected = match.views[start];
      expect(expected.view.hand, isNotEmpty);

      final snapshots = <TableSnapshot>[];
      final session = LocalGameSession.resume(
        TableSnapshot.fromJson(jsonDecode(match.texts[start])),
        botPace: Duration.zero,
        onSnapshot: snapshots.add,
      );
      addTearDown(session.dispose);

      // The same hand, trick, finished tricks, totals, holders and legal
      // moves, with the state version of the saved snapshot.
      expect(session.seat, 0);
      expectSameView(session.view, expected);
      expect(session.view.stateVersion, start);
      expect(session.view.view.trick, expected.view.trick);
      expect(session.view.view.totals, expected.view.totals);
      // The first snapshot of the resumed session is the saved one.
      expect(snapshots, hasLength(1));
      expect(jsonEncode(snapshots.single.toJson()), match.texts[start]);

      // Play goes on to the end of the match, and the state version counts
      // on.
      final player = ScriptedPlayer(session);
      final last = await session.done;
      expect(last.phase, Phase.matchEnd);
      for (var i = 0; i < player.views.length; i++) {
        expect(player.views[i].stateVersion, start + i);
        expect(snapshots[i].stateVersion, start + i);
      }
      expect(player.views.length, greaterThan(10));
      await settle();
      for (final (move, reason) in player.answers) {
        expect(reason, isNull, reason: '$move');
      }
      expect(session.failure, isNull);
    });

    test('a session resumes in every phase with the view that was '
        'saved', () async {
      final match = await written(15);
      final starts = <int>{
        for (final phase in Phase.values)
          match.views.indexWhere((view) => view.view.phase == phase),
        // The exchange cards of a bot: the view hides them, the saved
        // snapshot holds them.
        match.views.indexWhere(
          (view) => view.view.phase == Phase.exchange && view.view.exchanged[1],
        ),
        // A trick has just ended: the view shows it from the finished
        // tricks of the saved game state.
        match.views.indexWhere(
          (view) =>
              view.view.phase == Phase.playing &&
              view.view.trick.isEmpty &&
              view.view.tricks.length > 1,
        ),
        match.views.indexWhere(
          (view) => view.view.phase == Phase.playing && !view.mustAct,
        ),
      };
      expect(starts, isNot(contains(-1)));
      for (final start in starts) {
        final session = LocalGameSession.resume(
          TableSnapshot.fromJson(jsonDecode(match.texts[start])),
          botPace: Duration.zero,
        );
        expectSameView(session.view, match.views[start]);
        final player = ScriptedPlayer(session);
        final last = await session.done;
        expect(last.phase, Phase.matchEnd, reason: 'start $start');
        expect(player.views.last.stateVersion, start + player.views.length - 1);
        session.dispose();
      }
    });

    test('the session plays the human seat of the snapshot, with its '
        'name', () async {
      final match = await written(16, seat: 2, playerName: 'Q');
      final session = LocalGameSession.resume(
        TableSnapshot.fromJson(jsonDecode(match.texts[30])),
        botPace: Duration.zero,
      );
      addTearDown(session.dispose);
      expect(session.seat, 2);
      expect(session.view.holders, [
        BotHolder(randomSpec(16, 0)),
        BotHolder(randomSpec(16, 1)),
        const HumanHolder('Q'),
        BotHolder(randomSpec(16, 3)),
      ]);
      expectSameView(session.view, match.views[30]);
      ScriptedPlayer(session);
      expect((await session.done).phase, Phase.matchEnd);
    });

    test('resume needs one human seat and 3 bot seats', () async {
      final match = await written(17);
      final snapshot = TableSnapshot.fromJson(jsonDecode(match.texts[10]));
      TableSnapshot withHolders(List<SeatHolder> holders) => TableSnapshot(
        stateVersion: snapshot.stateVersion,
        state: snapshot.state,
        holders: holders,
      );
      final bot = BotHolder(randomSpec(17, 1));
      expect(
        () => LocalGameSession.resume(withHolders([bot, bot, bot, bot])),
        throwsArgumentError,
      );
      expect(
        () => LocalGameSession.resume(
          withHolders([const HumanHolder(''), bot, const HumanHolder(''), bot]),
        ),
        throwsArgumentError,
      );
      expect(
        () => LocalGameSession.resume(
          withHolders([const HumanHolder(''), bot, bot]),
        ),
        throwsArgumentError,
      );
      // An unknown bot id is a bug of the app: `createBot` throws.
      expect(
        () => LocalGameSession.resume(
          withHolders([
            const HumanHolder(''),
            bot,
            bot,
            const BotHolder(BotSpec(botId: 'genius', seed: 1)),
          ]),
        ),
        throwsArgumentError,
      );
    });

    test('in a trick the first bot move comes one bot pace after the '
        'start, in another phase at once', () async {
      final match = await written(18);
      // A bot is at turn in a trick.
      final inTrick = match.views.indexWhere(
        (view) => view.view.phase == Phase.playing && view.view.turn != 0,
      );
      final clock = FakeClock();
      final session = LocalGameSession.resume(
        TableSnapshot.fromJson(jsonDecode(match.texts[inTrick])),
        createTimer: clock.createTimer,
      );
      addTearDown(session.dispose);
      var views = 0;
      session.addListener(() => views++);
      await settle();
      // The bot has its answer, and the pace holds it back.
      expect(views, 0);
      expect(session.view.stateVersion, inTrick);
      expect(clock.hasTimers, isTrue);
      clock.fireNext();
      await settle();
      expect(clock.now, const Duration(seconds: 1));
      expect(views, greaterThan(0));
      expect(session.view.stateVersion, greaterThan(inTrick));

      // The bots have not answered "Grand Tichu?" yet: no wait.
      final idle = FakeClock();
      final early = LocalGameSession.resume(
        TableSnapshot.fromJson(jsonDecode(match.texts[0])),
        createTimer: idle.createTimer,
      );
      addTearDown(early.dispose);
      await settle();
      expect(early.view.stateVersion, 3);
      expect(idle.hasTimers, isFalse);
    });
  });

  group('a session with more than one human seat (E03)', () {
    /// A session with the player at seat 0, [humans] at their seats and a
    /// random bot at each other seat.
    LocalGameSession table(
      int seed,
      Map<int, HumanHolder> humans, {
      int seat = 0,
      MatchSetup? setup,
      void Function(TableSnapshot snapshot)? onSnapshot,
      BotFactory botFactory = createBot,
    }) => LocalGameSession(
      setup: setup ?? MatchSetup(seed: seed),
      seat: seat,
      playerName: 'Anna',
      otherHumans: humans,
      bots: {
        for (var s = 0; s < seatCount; s++)
          if (s != seat && !humans.containsKey(s)) s: randomSpec(seed, s),
      },
      botPace: Duration.zero,
      botFactory: botFactory,
      onSnapshot: onSnapshot,
    );

    test('the other humans hold their seats in the first snapshot, and '
        'the bot report covers the bot seats only', () {
      final session = table(5, {2: const HumanHolder('Ben')});
      addTearDown(session.dispose);

      expect(session.seat, 0);
      expect(session.view.holders, [
        const HumanHolder('Anna'),
        BotHolder(randomSpec(5, 1)),
        const HumanHolder('Ben'),
        BotHolder(randomSpec(5, 3)),
      ]);
      expect(session.botReport.seats.keys, [1, 3]);

      final humansOnly = table(5, {
        1: const HumanHolder('B'),
        2: const HumanHolder('C'),
        3: const HumanHolder('D'),
      });
      addTearDown(humansOnly.dispose);
      expect(humansOnly.botReport.seats, isEmpty);
      expect(humansOnly.view.holders, [
        const HumanHolder('Anna'),
        const HumanHolder('B'),
        const HumanHolder('C'),
        const HumanHolder('D'),
      ]);
    });

    test('the constructor checks the human seats and the bot seats', () {
      const setup = MatchSetup(seed: 1);
      BotSpec spec(int seat) => randomSpec(1, seat);
      const ben = HumanHolder('Ben');
      // The seat of the session is no other human.
      expect(
        () => LocalGameSession(
          setup: setup,
          otherHumans: {0: ben},
          bots: {1: spec(1), 2: spec(2), 3: spec(3)},
        ),
        throwsArgumentError,
      );
      expect(
        () => LocalGameSession(
          setup: setup,
          otherHumans: {4: ben},
          bots: {1: spec(1), 2: spec(2), 3: spec(3)},
        ),
        throwsArgumentError,
      );
      // A bot for a human seat.
      expect(
        () => LocalGameSession(
          setup: setup,
          otherHumans: {2: ben},
          bots: {1: spec(1), 2: spec(2), 3: spec(3)},
        ),
        throwsArgumentError,
      );
      // No bot for an empty seat.
      expect(
        () => LocalGameSession(
          setup: setup,
          otherHumans: {2: ben},
          bots: {1: spec(1)},
        ),
        throwsArgumentError,
      );
    });

    test('sendFor has the rules of send: a rejected move returns its '
        'reason, an accepted move completes after the new view', () async {
      final session = table(3, {2: const HumanHolder('Ben')});
      addTearDown(session.dispose);
      var notified = 0;
      session.addListener(() => notified++);
      await settle();
      // The 2 bots have answered "Grand Tichu?"; the table waits for the
      // 2 humans.
      expect(session.view.stateVersion, 2);
      expect(session.view.view.seatsToAct, [0, 2]);

      expect(await session.sendFor(2, const Pass()), RejectReason.wrongPhase);
      await settle();
      expect(session.view.stateVersion, 2);
      expect(notified, 2);

      final answer = session.sendFor(2, const GrandTichuDecision(true));
      // Sending is asynchronous: nothing has changed yet.
      expect(session.view.stateVersion, 2);
      expect(await answer, isNull);
      expect(session.view.stateVersion, 3);
      expect(session.view.view.calls[2], TichuCall.grandTichu);
      expect(session.view.view.seatsToAct, [0]);

      // The seat has answered: the reason of the engine, and no new view.
      expect(
        await session.sendFor(2, const GrandTichuDecision(false)),
        RejectReason.alreadyDecided,
      );
      expect(session.view.stateVersion, 3);
      // The seat of the session goes through the same door.
      expect(await session.sendFor(0, const GrandTichuDecision(false)), isNull);
      expect(session.view.view.phase, Phase.exchange);
    });

    test('sendFor takes a human seat of the session only', () async {
      final session = table(3, {2: const HumanHolder('Ben')});
      expect(() => session.sendFor(1, const Pass()), throwsArgumentError);
      expect(() => session.sendFor(4, const Pass()), throwsArgumentError);
      session.dispose();
      expect(() => session.sendFor(2, const Pass()), throwsStateError);
    });

    test('several moves of one seat reach the table one after the other, '
        'and the seats do not wait for each other', () async {
      final session = table(3, {1: const HumanHolder('Ben')});
      addTearDown(session.dispose);
      // Sent before the table has asked any seat.
      final answers = await Future.wait([
        session.sendFor(1, const GrandTichuDecision(false)),
        session.sendFor(1, const GrandTichuDecision(true)),
        session.send(const GrandTichuDecision(true)),
        session.send(const Pass()),
      ]);
      expect(answers, [
        null,
        RejectReason.alreadyDecided,
        null,
        RejectReason.wrongPhase,
      ]);
      await settle();
      expect(session.view.view.phase, Phase.exchange);
      expect(session.view.view.calls, [
        TichuCall.grandTichu,
        TichuCall.none,
        TichuCall.none,
        TichuCall.none,
      ]);
    });

    test(
      '2 human seats that answer in the same moment: no move is lost',
      () async {
        // The table takes one of the 2 answers and drops the other one. The
        // session sends the dropped move again.
        for (var gap = 0; gap < 8; gap++) {
          final session = table(6, {
            1: const HumanHolder('B'),
            2: const HumanHolder('C'),
            3: const HumanHolder('D'),
          });
          await settle();
          expect(session.view.stateVersion, 0);

          final answers = <Future<RejectReason?>>[
            session.sendFor(3, const GrandTichuDecision(false)),
            session.sendFor(1, const GrandTichuDecision(true)),
          ];
          for (var i = 0; i < gap; i++) {
            await Future<void>.microtask(() {});
          }
          answers
            ..add(session.send(const GrandTichuDecision(false)))
            ..add(session.sendFor(2, const GrandTichuDecision(false)));

          expect(await Future.wait(answers), [null, null, null, null]);
          expect(session.view.stateVersion, 4, reason: 'gap $gap');
          expect(session.view.view.phase, Phase.exchange, reason: 'gap $gap');
          expect(session.view.view.calls[1], TichuCall.grandTichu);
          session.dispose();
        }
      },
    );

    test('4 human seats play a short match to its end through send and '
        'sendFor', () async {
      final snapshots = <TableSnapshot>[];
      late final LocalGameSession session;
      final sending = <int>{};
      final answers = <(int, Move, RejectReason?)>[];

      void act() {
        if (snapshots.isEmpty) return;
        final snapshot = snapshots.last;
        for (final seat in seatsToAct(snapshot.state)) {
          if (!sending.add(seat)) continue;
          final move = scriptedMove(SessionView.of(snapshot, seat))!;
          unawaited(
            session.sendFor(seat, move).then((reason) {
              answers.add((seat, move, reason));
              sending.remove(seat);
              act();
            }),
          );
        }
      }

      session = table(
        21,
        {
          1: const HumanHolder('B'),
          2: const HumanHolder('C'),
          3: const HumanHolder('D'),
        },
        setup: shortMatch(21),
        onSnapshot: (snapshot) {
          snapshots.add(snapshot);
          // The first snapshot comes in the constructor.
          scheduleMicrotask(act);
        },
      );
      addTearDown(session.dispose);

      final last = await session.done;
      await settle();

      expect(last.phase, Phase.matchEnd);
      expect(session.view.view, viewFor(last, 0));
      for (var i = 0; i < snapshots.length; i++) {
        expect(snapshots[i].stateVersion, i);
      }
      // Every move of every seat went through `apply` of the table, and
      // every accepted move is one snapshot.
      final accepted = answers.where((answer) => answer.$3 == null).length;
      expect(accepted, snapshots.length - 1);
      expect({for (final answer in answers) answer.$1}, {0, 1, 2, 3});
      expect(sending, isEmpty);
    });

    test('a move for a seat with no legal move gets the reason of the '
        'engine at once', () async {
      final session = table(4, {2: const HumanHolder('Ben')});
      addTearDown(session.dispose);
      expect(await session.send(const GrandTichuDecision(false)), isNull);
      expect(await session.sendFor(2, const GrandTichuDecision(false)), isNull);
      await settle();
      expect(session.view.view.phase, Phase.exchange);
      // No trick is open: a play is out of place for both seats.
      expect(
        await session.sendFor(2, const StartNextRound()),
        RejectReason.wrongPhase,
      );
    });
  });

  group('replaceHolder: a new holder for a seat during the match (E03)', () {
    const ben = HumanHolder('Ben');
    const benWaits = HumanHolder('Ben', waiting: true);
    final standInSpec = BotSpec(botId: RandomBot.id, seed: 77);
    final standIn = BotHolder(standInSpec, standInFor: 'Ben');

    /// A session with Anna at seat 0, Ben at seat 2 and a random bot at
    /// the seats 1 and 3. The bots have answered "Grand Tichu?".
    Future<LocalGameSession> table(
      int seed, {
      List<TableSnapshot>? snapshots,
      Duration botPace = Duration.zero,
      Duration botTimeLimit = Table.defaultBotTimeLimit,
      BotFactory botFactory = createBot,
      TimerFactory createTimer = Timer.new,
    }) async {
      final session = LocalGameSession(
        setup: MatchSetup(seed: seed),
        playerName: 'Anna',
        otherHumans: const {2: ben},
        bots: {1: randomSpec(seed, 1), 3: randomSpec(seed, 3)},
        botPace: botPace,
        botTimeLimit: botTimeLimit,
        botFactory: botFactory,
        createTimer: createTimer,
        onSnapshot: snapshots?.add,
      );
      addTearDown(session.dispose);
      await settle();
      expect(session.view.view.phase, Phase.grandTichu);
      expect(session.view.view.seatsToAct, [0, 2]);
      return session;
    }

    test('a waiting human, a stand-in bot and the human again: the next '
        'snapshot has that holder at the seat and a state version that is '
        '1 higher', () async {
      final snapshots = <TableSnapshot>[];
      final session = await table(5, snapshots: snapshots);
      var views = 0;
      session.addListener(() => views++);
      final version = session.view.stateVersion;
      final state = snapshots.last.state;

      session.replaceHolder(2, benWaits);
      expect(snapshots.last.stateVersion, version + 1);
      expect(snapshots.last.holders[2], benWaits);
      expect(snapshots.last.state, same(state));
      expect(session.view.stateVersion, version + 1);
      expect(session.view.holders, snapshots.last.holders);
      expect(views, 1);
      // A waiting seat is a human seat: the table asks no bot for it.
      await settle();
      expect(session.view.stateVersion, version + 1);
      expect(session.botReport.seats.keys, [1, 3]);

      session.replaceHolder(2, standIn);
      expect(snapshots.last.stateVersion, version + 2);
      expect(snapshots.last.holders[2], standIn);
      expect(snapshots.last.state, same(state));
      expect(session.botReport.seats.keys, [1, 2, 3]);
      // The bot plays the seat.
      await settle();
      expect(session.view.stateVersion, version + 3);
      expect(session.view.view.grandTichuDecided[2], isTrue);
      expect(
        () => session.sendFor(2, const GrandTichuDecision(false)),
        throwsArgumentError,
      );

      session.replaceHolder(2, ben);
      expect(snapshots.last.stateVersion, version + 4);
      expect(snapshots.last.holders[2], ben);
      expect(session.botReport.seats.keys, [1, 3]);
      for (var i = 0; i < snapshots.length; i++) {
        expect(snapshots[i].stateVersion, i);
      }
    });

    test('a human holder, waiting or not, gives a seat that sendFor '
        'serves', () async {
      final session = await table(6);
      session.replaceHolder(2, benWaits);
      expect(await session.sendFor(2, const Pass()), RejectReason.wrongPhase);
      expect(await session.sendFor(2, const GrandTichuDecision(true)), isNull);
      expect(session.view.view.calls[2], TichuCall.grandTichu);

      session.replaceHolder(2, ben);
      expect(await session.send(const GrandTichuDecision(false)), isNull);
      await settle();
      expect(session.view.view.phase, Phase.exchange);
      expect(
        await session.sendFor(2, const StartNextRound()),
        RejectReason.wrongPhase,
      );
    });

    test('the moves of the old human seat that wait are dropped: they get '
        'no answer, and the table does not apply them', () async {
      final snapshots = <TableSnapshot>[];
      final session = await table(7, snapshots: snapshots);
      final version = session.view.stateVersion;
      var answers = 0;
      // The first move is with the table, the second one waits.
      for (final move in const [GrandTichuDecision(true), CallTichu()]) {
        unawaited(session.sendFor(2, move).whenComplete(() => answers++));
      }

      session.replaceHolder(2, ben);
      await settle();

      expect(answers, 0);
      expect(session.view.stateVersion, version + 1);
      expect(session.view.view.grandTichuDecided[2], isFalse);
      // The new seat takes the moves of its player.
      expect(await session.sendFor(2, const GrandTichuDecision(false)), isNull);
      expect(session.view.view.calls[2], TichuCall.none);
      expect(answers, 0);
    });

    test('a move of another seat in the moment of a holder change is not '
        'lost', () async {
      final session = await table(12);
      session.replaceHolder(2, benWaits);
      // The table has not asked the seats again yet.
      expect(await session.send(const GrandTichuDecision(true)), isNull);
      expect(session.view.view.calls[0], TichuCall.grandTichu);

      // The same for a move that the table had when the holder changed.
      final answer = session.sendFor(2, const GrandTichuDecision(true));
      session.replaceHolder(2, benWaits);
      var done = false;
      unawaited(answer.whenComplete(() => done = true));
      await settle();
      expect(done, isFalse);
      expect(session.view.view.grandTichuDecided[2], isFalse);
    }, timeout: const Timeout(Duration(seconds: 5)));

    test('a bot holder gives a bot of the bot factory of the session, and '
        'the session paces it like its other bots', () async {
      final clock = FakeClock();
      final built = <BotSpec>[];
      final snapshots = <TableSnapshot>[];
      final session = await table(
        8,
        snapshots: snapshots,
        botPace: const Duration(seconds: 1),
        createTimer: clock.createTimer,
        botFactory: (spec) {
          built.add(spec);
          return createBot(spec);
        },
      );
      // The humans play until the match waits for seat 2 in a trick.
      GameState state() => snapshots.last.state;
      while (!(state().phase == Phase.playing &&
          seatsToAct(state()).contains(2))) {
        final actors = seatsToAct(state());
        if (actors.contains(0)) {
          expect(await session.send(fallbackMove(state(), 0)), isNull);
        } else if (actors.contains(2)) {
          expect(await session.sendFor(2, fallbackMove(state(), 2)), isNull);
        } else {
          await settle();
          if (clock.hasTimers) clock.fireNext();
        }
        await settle();
      }
      expect(built, [randomSpec(8, 1), randomSpec(8, 3)]);
      final version = session.view.stateVersion;
      final before = clock.now;

      session.replaceHolder(2, standIn);
      expect(built.last, standInSpec);
      expect(session.view.stateVersion, version + 1);

      // The bot has its answer, and the answer waits for the pace.
      await settle();
      expect(session.view.stateVersion, version + 1);
      expect(clock.hasTimers, isTrue);
      clock.fireNext();
      await settle();
      expect(clock.now - before, const Duration(seconds: 1));
      expect(session.view.stateVersion, version + 2);
      expect(snapshots.last.state, isNot(same(snapshots[version + 1].state)));
      expect(session.botReport.seats[2]!.faults, 0);
    });

    test('E03-REQ-28: a stand-in bot that answers after the player took '
        'the seat back: the table does not apply the answer', () async {
      // The player takes the seat back in each microtask after the answer
      // of the bot.
      final applied = <int, bool>{};
      for (var k = -1; k <= 12; k++) {
        final answer = Completer<Move?>();
        final snapshots = <TableSnapshot>[];
        late final ScriptBot bot;
        final session = await table(
          9,
          snapshots: snapshots,
          botFactory: (spec) => spec == standInSpec
              ? bot = ScriptBot(spec, (_) => answer.future)
              : createBot(spec),
        );
        session.replaceHolder(2, standIn);
        await settle();
        expect(bot.requests, hasLength(1));
        expect(bot.requests.single.mustAct, isTrue);

        // The index of the snapshot in which the player has the seat back.
        final int at;
        if (k < 0) {
          // The answer comes when the player has the seat.
          session.replaceHolder(2, ben);
          at = snapshots.length - 1;
          await settle();
          answer.complete(const GrandTichuDecision(true));
        } else {
          answer.complete(const GrandTichuDecision(true));
          for (var hop = 0; hop < k; hop++) {
            await null;
          }
          session.replaceHolder(2, ben);
          at = snapshots.length - 1;
        }
        await settle();
        expect(snapshots[at].holders[2], ben);
        expect(snapshots[at - 1].holders[2], standIn);

        final call = snapshots[at].state.calls[2];
        for (final later in snapshots.skip(at + 1)) {
          expect(later.state.calls[2], call, reason: 'k = $k, $later');
        }
        expect(session.view.view.calls[2], call, reason: 'k = $k');
        expect(session.view.holders[2], ben);
        applied[k] = call != TichuCall.none;
        session.dispose();
      }
      expect(applied[-1], isFalse);
      expect(applied[0], isFalse);
      expect(applied[12], isTrue);
    });

    test('the own seat of the session or a seat out of range: '
        'ArgumentError, and nothing changes', () async {
      final session = await table(10);
      final view = session.view;
      for (final seat in [0, -1, 4]) {
        for (final holder in [ben, benWaits, standIn]) {
          expect(
            () => session.replaceHolder(seat, holder),
            throwsArgumentError,
            reason: 'seat $seat, $holder',
          );
        }
      }
      expect(session.view, same(view));
    });

    test('a disposed session and a session whose match has ended: '
        'StateError', () async {
      final disposed = await table(11);
      disposed.dispose();
      expect(() => disposed.replaceHolder(2, benWaits), throwsStateError);

      final snapshots = <TableSnapshot>[];
      final ended = LocalGameSession.solo(
        seed: 3,
        targetPoints: 100,
        botPace: Duration.zero,
        onSnapshot: snapshots.add,
      );
      addTearDown(ended.dispose);
      ScriptedPlayer(ended);
      final last = await ended.done;
      expect(last.phase, Phase.matchEnd);
      final count = snapshots.length;
      expect(
        () => ended.replaceHolder(1, const HumanHolder('Ben')),
        throwsStateError,
      );
      expect(snapshots, hasLength(count));
      expect(ended.view.holders[1], isA<BotHolder>());
    });
  });
}

/// A bot that answers its first request when [release] completes, with "no
/// Grand Tichu", and then answers like the random bot.
class _HeldBot implements Bot {
  _HeldBot(this.spec, this.release) : _inner = RandomBot(spec);

  @override
  final BotSpec spec;
  final Future<void> release;
  final Bot _inner;
  int _requests = 0;

  @override
  Future<Move?> chooseMove(BotRequest request) async {
    if (++_requests > 1) return _inner.chooseMove(request);
    await release;
    return const GrandTichuDecision(false);
  }
}

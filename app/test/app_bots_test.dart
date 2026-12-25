import 'dart:async';

import 'package:flutter_test/flutter_test.dart';
import 'package:tichu_app/app_bots.dart';
import 'package:tichu_app/bot_levels.dart';
import 'package:tichu_app/solo.dart';
import 'package:tichu_bots/tichu_bots.dart';
import 'package:tichu_engine/tichu_engine.dart';
import 'package:tichu_table/tichu_table.dart';

// These tests start real isolates, so they are plain tests: an isolate
// does not answer under the fake clock of `testWidgets`.

const Duration requestBudget = Duration(seconds: 5);

BotSpec searchSpec(
  int seed, {
  int? playouts,
  Duration? budget,
  int level = 2,
}) => BotSpec(
  botId: SearchBot.id,
  level: level,
  seed: seed,
  playouts: playouts,
  budget: budget,
);

/// What 4 heuristic bots are asked in the first round of the match with
/// [seed], in the order in which a table asks: the optional moves first,
/// then the seat that must act.
List<BotRequest> requestsOfRound(int seed) {
  final player = HeuristicBot(
    BotSpec(botId: HeuristicBot.id, level: HeuristicBot.level, seed: seed),
  );
  final requests = <BotRequest>[];
  var state = newGame(MatchSetup(seed: seed));
  Move? ask(int seat, {required bool mustAct}) {
    final request = BotRequest(
      view: viewFor(state, seat),
      mustAct: mustAct,
      budget: requestBudget,
    );
    requests.add(request);
    return player.choose(request);
  }

  while (state.phase != Phase.roundEnd && state.phase != Phase.matchEnd) {
    final actors = seatsToAct(state);
    var seat = -1;
    Move? move;
    for (var s = 0; s < seatCount && move == null; s++) {
      if (actors.contains(s) || legalMoves(state, s).isEmpty) continue;
      move = ask(s, mustAct: false);
      seat = s;
    }
    if (move == null) {
      seat = actors.first;
      move = ask(seat, mustAct: true);
    }
    state = (apply(state, seat, move!) as Accepted).state;
  }
  return requests;
}

/// The first lead of the round: the seat holds 14 cards, and so do the 3
/// other seats. No search of the round has more to play out.
BotRequest firstLeadOf(List<BotRequest> requests) => requests.firstWhere(
  (request) =>
      request.mustAct &&
      request.view.phase == Phase.playing &&
      request.view.trick.isEmpty &&
      request.view.tricks.isEmpty,
);

/// A request whose search fails: the view shows fewer unseen cards than
/// the other seats hold.
BotRequest brokenRequest() {
  final deck = fullDeck();
  final state = GameState(
    setup: const MatchSetup(seed: 0),
    phase: Phase.playing,
    hands: [
      [deck[0], deck[3]],
      [deck[1], deck[2]],
      const [],
      const [],
    ],
    turn: 0,
    tricks: [
      for (var id = 2; id < Card.count; id++)
        if (id != 3)
          FinishedTrick(
            plays: [
              TrickPlay(1, classify([deck[id]])!),
            ],
            takenBy: 1,
          ),
    ],
  );
  return BotRequest(
    view: viewFor(state, 0),
    mustAct: true,
    budget: requestBudget,
  );
}

/// Runs [work] and counts the ticks of a timer of 5 ms in the thread of
/// the test until the future of [work] completes. A computation that
/// blocks this thread lets no tick through.
Future<int> ticksWhile(Future<Object?> Function() work) async {
  var ticks = 0;
  final timer = Timer.periodic(const Duration(milliseconds: 5), (_) => ticks++);
  await work();
  timer.cancel();
  return ticks;
}

/// Lets every microtask run, and no timer and no message of an isolate.
Future<void> microtasks() async {
  for (var i = 0; i < 2000; i++) {
    await null;
  }
}

/// Waits until [done] holds.
Future<void> until(bool Function() done) async {
  final watch = Stopwatch()..start();
  while (!done()) {
    if (watch.elapsed > const Duration(seconds: 30)) fail('no end in 30 s');
    await Future<void>.delayed(const Duration(milliseconds: 5));
  }
}

/// The seats that have answered "Grand Tichu?".
List<bool> decided(GameSession session) => session.view.view.grandTichuDecided;

void main() {
  final requests = requestsOfRound(11);

  group('E02-REQ-17 the bots of the app', () {
    test('the app builds a bot that searches in another isolate for a '
        'specification of the 2 search levels and of the level "Expert", '
        'and the random bot and the heuristic bot as before', () {
      for (final level in [
        searchBotLevel,
        searchStrongBotLevel,
        expertBotLevel,
      ]) {
        final spec = level.spec(7);
        final bot = createAppBot(spec);
        expect(bot, isA<BackgroundSearchBot>());
        expect(bot.spec, spec);
        // No search yet.
        expect((bot as DealCounter).fewestDeals, isNull);
      }
      expect(
        createAppBot(searchSpec(7, playouts: 80)),
        isA<BackgroundSearchBot>(),
      );
      final random = createAppBot(randomBotLevel.spec(7));
      expect(random, isA<RandomBot>());
      expect(random.spec, randomBotLevel.spec(7));
      final rules = createAppBot(rulesBotLevel.spec(7));
      expect(rules, isA<HeuristicBot>());
      expect(rules.spec, rulesBotLevel.spec(7));
      // The bots of `createAppBot` are the bots that `createBot` knows.
      for (final MapEntry(key: botId, value: level) in botLevels.entries) {
        final spec = BotSpec(botId: botId, level: level, seed: 3);
        expect(createAppBot(spec).spec, spec);
      }
    });

    test('a specification that no bot takes is an ArgumentError when the '
        'bot is built, not in the first request', () {
      expect(
        () => createAppBot(const BotSpec(botId: 'genius', seed: 7)),
        throwsArgumentError,
      );
      expect(
        () => createAppBot(searchSpec(7, budget: Duration.zero)),
        throwsArgumentError,
      );
      expect(
        () => BackgroundSearchBot(
          searchSpec(7, budget: const Duration(microseconds: 1500)),
        ),
        throwsArgumentError,
      );
    });

    test('with a playout count the answer from the other isolate is the '
        'move that the search bot gives in the thread of the caller, for '
        'requests of every phase of a round', () async {
      final spec = searchSpec(11 * 4 + 2, playouts: 3);
      final background = BackgroundSearchBot(spec);
      final inThread = SearchBot(spec);
      final phases = <Phase>{};
      var searched = 0;
      var noMove = 0;
      for (var i = 0; i < requests.length; i += 5) {
        final request = requests[i];
        final expected = inThread.choose(request);
        final move = await background.chooseMove(request);
        expect(move, expected, reason: 'request $i');
        phases.add(request.view.phase);
        if (move == null) {
          noMove++;
          expect(request.mustAct, isFalse);
        } else if (move is! ExchangeCards) {
          expect(legalMovesInView(request.view), contains(move));
        }
        if (inThread.search(request) != null) searched++;
      }
      expect(phases, containsAll([Phase.grandTichu, Phase.exchange]));
      expect(phases, contains(Phase.playing));
      expect(searched, greaterThan(3));
      expect(noMove, greaterThan(0));
      // The deals of the searches in the other isolate reach the bot of
      // the app, for the bot report.
      expect(background.fewestDeals, 3);
      expect(background.searches, searched);
      expect(background.dealsPlayed, 3 * searched);
      expect(background.searchesEndedByTime, 0);
    });

    test('E02-REQ-23: the expert bot answers from the other isolate with '
        'the move that it gives in the thread of the caller, and its deals '
        'reach the bot of the app', () async {
      const spec = BotSpec(
        botId: ExpertBot.id,
        level: ExpertBot.level,
        seed: 11 * 4 + 2,
        playouts: 2,
      );
      final background = createAppBot(spec);
      expect(background, isA<BackgroundSearchBot>());
      final inThread = createBot(spec);
      final phases = <Phase>{};
      for (var i = 0; i < requests.length; i += 5) {
        final request = requests[i];
        final expected = await inThread.chooseMove(request);
        expect(await background.chooseMove(request), expected, reason: '$i');
        phases.add(request.view.phase);
      }
      expect(phases, containsAll([Phase.grandTichu, Phase.exchange]));
      expect(phases, contains(Phase.playing));
      // A bot that does not search has no place in another isolate.
      expect(
        () => BackgroundSearchBot(rulesBotLevel.spec(7)),
        throwsArgumentError,
      );
      // The searches of the round have played deals: at least the 2 of the
      // limit, in a search of one stage.
      expect((background as DealCounter).fewestDeals, greaterThanOrEqualTo(2));
      final counted = background as DealCounter;
      final expected = inThread as DealCounter;
      expect(counted.fewestDeals, expected.fewestDeals);
      expect(counted.searches, greaterThan(3));
      expect(counted.searches, expected.searches);
      expect(counted.dealsPlayed, expected.dealsPlayed);
      expect(counted.searchesEndedByTime, 0);
    });

    test('a request that the search bot answers with no search counts no '
        'deals', () async {
      final bot = BackgroundSearchBot(searchSpec(7, playouts: 3));
      final request = requests.firstWhere(
        (request) => request.view.phase == Phase.grandTichu,
      );
      expect(await bot.chooseMove(request), isA<GrandTichuDecision>());
      expect(bot.fewestDeals, isNull);
    });

    test('the search runs in another isolate: the thread of the caller '
        'goes on while the bot searches by time, and the answer is a legal '
        'move', () async {
      final request = firstLeadOf(requests);
      expect(request.view.hand, hasLength(14));
      const budget = Duration(milliseconds: 400);
      final spec = searchSpec(7, budget: budget);

      // The search bot in the thread of the caller: no tick of a timer
      // before its answer.
      Move? direct;
      final blocked = await ticksWhile(
        () async => direct = await createBot(spec).chooseMove(request),
      );
      expect(blocked, 0);
      expect(legalMovesInView(request.view), contains(direct));

      // The bot of the app: the timer ticks while the bot searches.
      final bot = createAppBot(spec);
      Move? move;
      final watch = Stopwatch()..start();
      final ticks = await ticksWhile(
        () async => move = await bot.chooseMove(request),
      );
      final used = watch.elapsed;
      expect(ticks, greaterThanOrEqualTo(5));
      expect(legalMovesInView(request.view), contains(move));
      final deals = (bot as DealCounter).fewestDeals;
      expect(deals, greaterThanOrEqualTo(1));
      expect(deals, lessThanOrEqualTo(SearchBot.maxDeals));
      // The bound of the bot is its budget. The test allows for a machine
      // that stalls.
      expect(used, lessThan(budget * 5));
    });

    test('the bot of the app uses the shorter one of the budget of its '
        'specification and the budget of the request', () async {
      final request = firstLeadOf(requests);
      // A specification with 4 s and a request with 50 ms: an answer after
      // 4 s would fail here.
      final bot = createAppBot(searchStrongBotLevel.spec(7));
      final watch = Stopwatch()..start();
      final move = await bot.chooseMove(
        BotRequest(
          view: request.view,
          mustAct: true,
          budget: const Duration(milliseconds: 50),
        ),
      );
      expect(watch.elapsed, lessThan(const Duration(seconds: 2)));
      expect(legalMovesInView(request.view), contains(move));
    });

    test('an error in the other isolate reaches the caller as an error of '
        'the request', () async {
      final request = brokenRequest();
      final spec = searchSpec(7, playouts: 2);
      // The error of the search bot in the thread of the caller.
      expect(() => SearchBot(spec).choose(request), throwsStateError);
      final bot = BackgroundSearchBot(spec);
      await expectLater(
        bot.chooseMove(request),
        throwsA(
          isA<StateError>().having(
            (error) => error.message,
            'message',
            contains('fewer unseen cards'),
          ),
        ),
      );
      expect(bot.fewestDeals, isNull);
      // The bot answers the next request.
      expect(await bot.chooseMove(firstLeadOf(requests)), isA<PlayCards>());
    });
  });

  group('E02-REQ-17 the bots of a solo match', () {
    const match = (
      bots: {3: searchBotLevel, 2: searchStrongBotLevel, 1: rulesBotLevel},
      targetPoints: 1000,
    );

    test('a new match and a saved match that goes on: the search bots '
        'answer from another isolate, and the heuristic bot answers as '
        'before', () async {
      final snapshots = <TableSnapshot>[];
      final session = newSoloSession(match, snapshots.add);
      addTearDown(session.dispose);
      // The first question of a match goes to the 3 bots: "Grand Tichu?".
      // The heuristic bot of seat 1 answers in the thread of the session,
      // with no turn of the event loop. The answer of a search bot comes
      // from another isolate: it needs the event loop of this thread.
      await microtasks();
      expect(decided(session), [false, true, false, false]);
      await until(() => decided(session).skip(1).every((done) => done));

      // "Continue" of the first snapshot of that match: no seat has
      // answered there.
      final saved = snapshots.first;
      expect(saved.state.grandTichuDecided, everyElement(isFalse));
      session.dispose();
      final resumed = resumeSoloSession(saved, (_) {});
      addTearDown(resumed.dispose);
      expect(resumed.view.holders, saved.holders);
      await microtasks();
      expect(decided(resumed), [false, true, false, false]);
      await until(() => decided(resumed).skip(1).every((done) => done));
      expect(resumed.botReport!.resumed, isTrue);
      resumed.dispose();

      // For comparison, the same match with the bots of `createBot`: the
      // search bots answer in the thread of the session too.
      final inThread = LocalGameSession.resume(saved);
      addTearDown(inThread.dispose);
      await microtasks();
      expect(decided(inThread), [false, true, true, true]);
    });

    test('a match with the bots of the app at the 2 search levels runs to '
        'its end: every search in another isolate, by time, with no bot '
        'fault', () async {
      // The specifications of the levels with short budgets: the match of
      // the test takes seconds, not minutes.
      BotSpec quick(BotLevel level, int seat, int milliseconds) => BotSpec(
        botId: level.botId,
        level: level.level,
        seed: 3 * 4 + seat,
        information: level.information,
        budget: Duration(milliseconds: milliseconds),
      );
      final session = LocalGameSession(
        setup: const MatchSetup(seed: 3, targetPoints: 100),
        bots: {
          1: rulesBotLevel.spec(3 * 4 + 1),
          2: quick(searchStrongBotLevel, 2, 40),
          3: quick(searchBotLevel, 3, 10),
        },
        botPace: Duration.zero,
        botFactory: createAppBot,
      );
      addTearDown(session.dispose);

      // The player passes when a pass is legal and else makes the first
      // move that is no call.
      var sending = false;
      void act() {
        if (sending || !session.view.mustAct) return;
        final moves = session.view.legalMoves;
        final move = moves.contains(const Pass())
            ? const Pass()
            : moves.firstWhere(
                (move) =>
                    move is! CallTichu &&
                    !(move is GrandTichuDecision && move.call),
              );
        sending = true;
        unawaited(
          // A move that meets the bomb of a bot can come back rejected:
          // the player then moves again in the new view.
          session.send(move).then((_) {
            sending = false;
            act();
          }),
        );
      }

      session.addListener(act);
      act();
      final state = await session.done.timeout(const Duration(minutes: 5));
      expect(state.phase, Phase.matchEnd);
      expect(session.failure, isNull);

      final report = session.botReport;
      for (final MapEntry(key: seat, value: bot) in report.seats.entries) {
        expect(bot.faults, 0, reason: 'seat $seat');
        expect(
          bot.longestThinkingTime,
          lessThan(const Duration(seconds: 5)),
          reason: 'seat $seat',
        );
      }
      // The heuristic bot counts no deals. Each search bot has searched.
      expect(report.seats[1]!.fewestDeals, isNull);
      for (final seat in [2, 3]) {
        expect(report.seats[seat]!.fewestDeals, greaterThanOrEqualTo(1));
        expect(
          report.seats[seat]!.fewestDeals,
          lessThanOrEqualTo(SearchBot.maxDeals),
        );
      }
    }, timeout: const Timeout(Duration(minutes: 6)));
  });
}

import 'package:test/test.dart';
import 'package:tichu_bots/tichu_bots.dart';
import 'package:tichu_engine/tichu_engine.dart';

import 'support.dart';

BotSpec searchSpec(int seed, {int? playouts = 4, Duration? budget}) => BotSpec(
  botId: SearchBot.id,
  level: SearchBot.level,
  seed: seed,
  playouts: playouts,
  budget: budget,
);

/// A clock for the search by time: it moves by the next entry of [steps]
/// with each read, and by the last entry after the end of the list. The
/// search bot reads its clock one time after each deal, so an entry is the
/// time of one deal.
class TestClock {
  TestClock(this.steps);

  /// A clock that moves by [step] with each deal.
  TestClock.every(Duration step) : this([step]);

  final List<Duration> steps;

  /// How many searches started the clock.
  int starts = 0;

  /// How many times the bot read the clock of its last search.
  int reads = 0;

  /// The time of the last read.
  Duration time = Duration.zero;

  Duration Function() start() {
    starts++;
    reads = 0;
    time = Duration.zero;
    return () {
      time += steps[reads < steps.length ? reads : steps.length - 1];
      reads++;
      return time;
    };
  }
}

/// A clock that no search may start: the clock of a search by count.
Duration Function() noClock() => fail('a search by count reads no clock');

const Duration ms10 = Duration(milliseconds: 10);
const Duration ms100 = Duration(milliseconds: 100);

BotRequest requestOf(SeatView view, {bool mustAct = true}) =>
    BotRequest(view: view, mustAct: mustAct, budget: budget);

/// True for a request that the search bot answers in a round that is in
/// play.
bool inPlay(BotRequest request) =>
    request.view.phase == Phase.playing ||
    request.view.phase == Phase.dragonGift;

/// The cards that every seat saw: the finished tricks and the open trick.
Set<Card> playedCards(SeatView view) => {
  for (final trick in view.tricks) ...trick.cards,
  for (final play in view.trick) ...play.combination.cards,
};

/// Plays the round of [state] to its end with a heuristic bot in every
/// seat, in the order in which the table asks: a bomb out of turn first,
/// then the seat that must act. Returns the state with the score.
GameState playRound(GameState state) {
  final player = HeuristicBot(heuristicSpec(1));
  var steps = 0;
  while (state.phase == Phase.playing || state.phase == Phase.dragonGift) {
    expect(++steps, lessThan(2000));
    final actors = seatsToAct(state);
    var seat = -1;
    Move? move;
    for (var s = 0; s < seatCount && move == null; s++) {
      if (actors.contains(s) || legalMoves(state, s).isEmpty) continue;
      move = player.choose(requestOf(viewFor(state, s), mustAct: false));
      seat = s;
    }
    if (move == null) {
      seat = actors.first;
      move = player.choose(requestOf(viewFor(state, seat)));
    }
    state = (apply(state, seat, move!) as Accepted).state;
  }
  return state;
}

/// The score of the round of [state] for the team of [seat] less the score
/// of the other team.
double resultFor(GameState state, int seat) {
  final score = state.result!.score;
  return (score[teamOf(seat)] - score[1 - teamOf(seat)]).toDouble();
}

void main() {
  group('E02-REQ-12 search bot in recorded matches', () {
    // What search bots with the playout count 2 were asked in 8 matches.
    final recording = Recording();

    setUpAll(() async {
      const s = SearchBot.id;
      const h = HeuristicBot.id;
      Future<void> play(int seed, List<String> botIds) => record(
        recording,
        seed: seed,
        botIds: botIds,
        targetPoints: 500,
        recordedBotId: s,
        playouts: 2,
      );
      for (var seed = 1; seed <= 3; seed++) {
        await play(seed, [s, h, s, h]);
        await play(seed, [h, s, h, s]);
      }
      await play(4, [s, s, s, s]);
      await play(5, [s, s, s, s]);
    });

    test('INV-1: the matches of the search bot against the heuristic bot and '
        'of 4 search bots reach their end', () {
      // `record` fails when the engine rejects a move of a bot.
      expect(recording.matches, 8);
      expect(recording.finished, 8);
      expect(recording.asked.length, greaterThan(2000));
    });

    test('INV-1: every answer is a move of legalMovesInView; "no move" comes '
        'only when the seat need not act', () {
      for (final (:request, :move) in recording.asked) {
        if (move == null) {
          expect(request.mustAct, isFalse);
          continue;
        }
        if (move is ExchangeCards) {
          // The engine accepts 3 different cards of the hand. The test of
          // the heuristic bot reads the full list of 2,184 moves.
          expect(request.mustAct, isTrue);
          expect(move.cards.toSet(), hasLength(3));
          expect(request.view.hand, containsAll(move.cards));
          continue;
        }
        if (!legalMovesInView(request.view).contains(move)) {
          fail('${situationOf(request)}: $move is not legal');
        }
      }
    });

    test('the recording holds requests in the phases and situations of a '
        'match', () {
      final counts = <String, int>{};
      for (final (:request, move: _) in recording.asked) {
        final situation = situationOf(request);
        counts[situation] = (counts[situation] ?? 0) + 1;
      }
      printOnFailure('requests: $counts');
      for (final situation in [
        'grandTichu',
        'callRequest',
        'exchange',
        'lead',
        'lead, open wish',
        'answer to single',
        'answer to single, open wish',
        'answer to pair',
        'answer to triple',
        'answer to fullHouse',
        'answer to straight',
        'answer to pairSequence',
        'dragonGift',
        'optional call',
        'optional bomb',
        'nextRound',
      ]) {
        expect(counts[situation] ?? 0, greaterThan(0), reason: situation);
      }
    });

    test('before the first play and for "next round": the answer of the '
        'heuristic bot for the same request, with no playout', () {
      final heuristic = HeuristicBot(heuristicSpec(1));
      final search = SearchBot(searchSpec(1, playouts: 2));
      final phases = <Phase>{};
      for (final (:request, :move) in recording.asked) {
        if (inPlay(request)) continue;
        phases.add(request.view.phase);
        expect(move, heuristic.choose(request));
        expect(search.search(request), isNull);
      }
      expect(
        phases,
        containsAll([Phase.grandTichu, Phase.exchange, Phase.roundEnd]),
      );
    });

    test('one legal move: that move, with no playout. A Tichu call that the '
        'heuristic bot does not make is not counted', () {
      final heuristic = HeuristicBot(heuristicSpec(1));
      final search = SearchBot(searchSpec(1, playouts: 2));
      var found = 0;
      var withCall = 0;
      for (final (:request, :move) in recording.asked) {
        if (!inPlay(request) || !request.mustAct) continue;
        final legal = legalMovesInView(request.view);
        final others = [
          for (final move in legal)
            if (move is! CallTichu) move,
        ];
        if (others.length != 1) continue;
        if (legal.length == 2) {
          // The call and one other move.
          if (heuristic.choose(request) is CallTichu) continue;
          withCall++;
        }
        found++;
        expect(move, others.single);
        expect(search.search(request), isNull);
      }
      expect(found, greaterThan(100));
      expect(withCall, greaterThan(0));
    });

    test('2 or more legal moves: the bot plays each candidate on each deal '
        'and answers with the candidate of the best mean result', () {
      var found = 0;
      var notTheHeuristicMove = 0;
      final heuristic = HeuristicBot(heuristicSpec(1));
      for (var i = 0; i < recording.asked.length; i += 3) {
        final (:request, :move) = recording.asked[i];
        if (!inPlay(request) || !request.mustAct) continue;
        final legal = legalMovesInView(request.view);
        // 2 or more legal moves besides a Tichu call that the heuristic bot
        // does not make.
        final called = heuristic.choose(request) is CallTichu;
        if (legal.where((move) => called || move is! CallTichu).length < 2) {
          continue;
        }
        found++;
        // A new bot with the seed of the seat: the same search again.
        final seed = recording.states[i].setup.seed * 4 + request.view.seat;
        final report = SearchBot(searchSpec(seed, playouts: 2))
            .search(request)!;
        final candidates = report.candidates;
        expect(candidates.length, greaterThanOrEqualTo(2));
        expect(candidates.toSet(), hasLength(candidates.length));
        expect(legal, containsAll(candidates));
        // The move of the heuristic bot is always a candidate.
        expect(candidates, contains(heuristic.choose(request)));
        expect(report.deals, 2);
        expect(report.means, hasLength(candidates.length));
        // The first of the candidates with the best mean.
        var best = 0;
        for (var c = 1; c < candidates.length; c++) {
          if (report.means[c] > report.means[best]) best = c;
        }
        expect(report.best, candidates[best]);
        expect(move, report.best);
        if (best != 0) notTheHeuristicMove++;
        // A result is the difference of 2 round scores.
        for (final mean in report.means) {
          expect(mean, inInclusiveRange(-800, 800));
        }
      }
      expect(found, greaterThan(100));
      expect(notTheHeuristicMove, greaterThan(0));
    });

    test('a playout plays a candidate to the end of the round: with one '
        'other seat in play the deal is sure, and each mean is the result '
        'of the round after that move', () {
      var found = 0;
      for (var i = 0; i < recording.asked.length; i++) {
        final (:request, move: _) = recording.asked[i];
        final view = request.view;
        if (view.phase != Phase.playing || !request.mustAct) continue;
        if (view.cardCounts.where((count) => count > 0).length != 2) continue;
        final report = SearchBot(searchSpec(7, playouts: 3)).search(request);
        if (report == null) continue;
        found++;
        final state = recording.states[i];
        for (var c = 0; c < report.candidates.length; c++) {
          final after = (apply(
            state,
            view.seat,
            report.candidates[c]!,
          ) as Accepted).state;
          expect(
            report.means[c],
            resultFor(playRound(after), view.seat),
            reason: 'request $i, ${report.candidates[c]}',
          );
        }
      }
      expect(found, greaterThan(20));
    });

    test('a playout is the round as the table plays it: from the real game '
        'state after the move of a request, it gives the result that the '
        'round has with a heuristic bot in every seat', () {
      final bot = SearchBot(searchSpec(7));
      var found = 0;
      for (var i = 0; i < recording.asked.length; i++) {
        final (:request, :move) = recording.asked[i];
        if (!inPlay(request) || move == null) continue;
        found++;
        final state = recording.states[i];
        final after = (apply(state, request.view.seat, move) as Accepted).state;
        expect(
          bot.playOut(state, request.view.seat, move),
          resultFor(playRound(after), request.view.seat),
          reason: 'request $i, ${situationOf(request)}, $move',
        );
      }
      expect(found, greaterThan(1500));
    });

    test('AD-7: a deal fits the view', () {
      var found = 0;
      var givenInAHand = 0;
      var mahJongInAHand = 0;
      for (var i = 0; i < recording.asked.length; i += 2) {
        final (:request, move: _) = recording.asked[i];
        if (!inPlay(request)) continue;
        found++;
        final view = request.view;
        final seat = view.seat;
        final state = recording.states[i];
        final played = playedCards(view);
        final hands = dealUnseenCards(view, Rng(i));
        expect(hands, hasLength(seatCount));
        // The own hand is the hand of the view.
        expect(hands[seat], view.hand);
        final all = <Card>{};
        for (var other = 0; other < seatCount; other++) {
          // Every seat has its card count.
          expect(hands[other], hasLength(view.cardCounts[other]));
          expect(hands[other], [...hands[other]]..sort());
          for (final card in hands[other]) {
            expect(all.add(card), isTrue, reason: '$card is in 2 hands');
            // No card that the view shows as played is in a hand.
            expect(played, isNot(contains(card)));
          }
        }
        // The deal holds the cards of the real hands, and no other card.
        expect(all, {for (final hand in state.hands) ...hand});
        // An exchange card that the bot gave and that was not played is in
        // the hand of the seat that got it.
        final given = view.given!;
        for (var k = 0; k < 3; k++) {
          if (played.contains(given[k])) continue;
          givenInAHand++;
          final receiver = (seat + 1 + k) % seatCount;
          expect(hands[receiver], contains(given[k]));
          expect(state.hands[receiver], contains(given[k]));
        }
        // The Mah Jong is with the seat that led the first trick.
        if (!played.contains(Card.mahJong)) {
          mahJongInAHand++;
          expect(
            hands.indexWhere((hand) => hand.contains(Card.mahJong)),
            state.hands.indexWhere((hand) => hand.contains(Card.mahJong)),
          );
        }
      }
      expect(found, greaterThan(500));
      expect(givenInAHand, greaterThan(100));
      expect(mahJongInAHand, greaterThan(10));
    });

    test('the deals of a request differ, and the cards that the view does '
        'not place go to other seats from deal to deal', () {
      // The first lead of a round: the 3 other seats hold 14 cards each.
      final index = recording.asked.indexWhere(
        (asked) =>
            asked.request.view.phase == Phase.playing &&
            asked.request.mustAct &&
            asked.request.view.tricks.isEmpty &&
            asked.request.view.trick.isEmpty,
      );
      final view = recording.asked[index].request.view;
      final deals = {
        for (var seed = 0; seed < 20; seed++)
          dealUnseenCards(view, Rng(seed)).toString(),
      };
      expect(deals, hasLength(20));
      // The same random numbers give the same deal.
      expect(dealUnseenCards(view, Rng(5)), dealUnseenCards(view, Rng(5)));
    });

    test('a deal that fits the calls: the same cards as a plain deal, with '
        'a better hand for a seat that has called', () {
      final judge = HeuristicBot(
        const BotSpec(botId: HeuristicBot.id, level: 1, seed: 0),
        params: HeuristicParams.tuned,
      );
      var withCall = 0;
      var withNoCall = 0;
      var plainCost = 0.0;
      var fittingCost = 0.0;
      for (var i = 0; i < recording.asked.length; i++) {
        final (:request, move: _) = recording.asked[i];
        if (!inPlay(request)) continue;
        final view = request.view;
        final seat = view.seat;
        final plain = dealUnseenCards(view, Rng(i));
        final fitting = dealFittingCalls(view, Rng(i), judge);
        final callers = [
          for (var other = 0; other < seatCount; other++)
            if (other != seat &&
                view.calls[other] != TichuCall.none &&
                view.cardCounts[other] > 0)
              other,
        ];
        if (callers.isEmpty) {
          withNoCall++;
          expect(fitting, plain);
          continue;
        }
        withCall++;
        expect(fitting[seat], view.hand);
        for (var other = 0; other < seatCount; other++) {
          expect(fitting[other], hasLength(view.cardCounts[other]));
          expect(fitting[other], [...fitting[other]]..sort());
        }
        expect(
          {for (final hand in fitting) ...hand},
          {for (final hand in plain) ...hand},
        );
        // The first 14 cards of a seat that has called.
        final played = [for (var s = 0; s < seatCount; s++) <Card>[]];
        for (final trick in view.tricks) {
          for (final play in trick.plays) {
            played[play.seat].addAll(play.combination.cards);
          }
        }
        for (final play in view.trick) {
          played[play.seat].addAll(play.combination.cards);
        }
        for (final caller in callers) {
          plainCost += judge.costOfFreshHand(
            [...plain[caller], ...played[caller]]..sort(),
          );
          fittingCost += judge.costOfFreshHand(
            [...fitting[caller], ...played[caller]]..sort(),
          );
        }
        // The same random numbers give the same deal.
        expect(dealFittingCalls(view, Rng(i), judge), fitting);
      }
      expect(withCall, greaterThan(50));
      expect(withNoCall, greaterThan(50));
      expect(fittingCost, lessThan(plainCost - withCall * 0.5));
    });

    test('E02-REQ-13, AD-3: 2 search bots with the same seed and playout '
        'count give the same move for the same request, also after other '
        'requests', () async {
      var searched = 0;
      for (var i = 0; i < recording.asked.length; i += 5) {
        final (:request, :move) = recording.asked[i];
        final seed = recording.states[i].setup.seed * 4 + request.view.seat;
        // 2 new bots with the seed of the bot of the match.
        final first = createBot(searchSpec(seed, playouts: 2));
        final second = createBot(searchSpec(seed, playouts: 2));
        final answer = await first.chooseMove(request);
        expect(await second.chooseMove(request), answer);
        // The bot of the match gave the same answer after all the requests
        // before this one.
        expect(answer, move);
        // And the same bot gives it again.
        expect(await first.chooseMove(request), answer);
        if ((first as SearchBot).search(request) != null) searched++;
      }
      expect(searched, greaterThan(100));
    });

    test('E02-REQ-15: a search by time that plays 2 deals gives the move of '
        'the search by count with the count 2, for every kind of request', () {
      // 45 ms for each deal and a budget of 100 ms: after the second deal
      // no third one fits.
      var searched = 0;
      for (var i = 0; i < recording.asked.length; i += 4) {
        final (:request, :move) = recording.asked[i];
        final seed = recording.states[i].setup.seed * 4 + request.view.seat;
        final clock = TestClock.every(const Duration(milliseconds: 45));
        final bot = SearchBot(
          searchSpec(seed, playouts: null, budget: ms100),
          startClock: clock.start,
        );
        final answer = bot.choose(request);
        // The bot of the match had the count 2.
        expect(answer, move, reason: 'request $i, ${situationOf(request)}');
        expect(clock.starts, 1);
        if (bot.fewestDeals == null) {
          // No search: no deal, and no read of the clock.
          expect(clock.reads, 0);
          continue;
        }
        searched++;
        expect(clock.reads, 2);
        expect(bot.fewestDeals, 2);
      }
      expect(searched, greaterThan(100));
    });

    test('the seed of the specification is the source of the random '
        'numbers: another seed gives other results', () {
      var same = 0;
      var other = 0;
      for (var i = 0; i < recording.asked.length && other < 20; i++) {
        final request = recording.asked[i].request;
        final first = SearchBot(searchSpec(1, playouts: 2)).search(request);
        if (first == null || request.view.hand.length < 8) continue;
        final second = SearchBot(searchSpec(2, playouts: 2)).search(request)!;
        expect(second.candidates, first.candidates);
        if (second.means.toString() == first.means.toString()) {
          same++;
        } else {
          other++;
        }
      }
      expect(other, 20);
      expect(same, lessThan(other));
    });
  });

  group('E02-REQ-13 the playout count of the search bot', () {
    // Seat 0 leads with 6 cards, the other seats hold 5 cards each.
    final view = viewOf('3j 3s 8p 9r Kj As');

    test('the bot is built from its specification', () {
      final bot = createBot(searchSpec(7, playouts: 20));
      expect(bot, isA<SearchBot>());
      expect(bot.spec, searchSpec(7, playouts: 20));
      expect(bot.spec.information, InformationAccess.seatView);
      expect((bot as SearchBot).playouts, 20);
      expect(botLevels[SearchBot.id], 2);
    });

    test('the count is the number of deals of a request', () {
      for (final count in [1, 3, 20]) {
        final report = SearchBot(searchSpec(7, playouts: count))
            .search(requestOf(view))!;
        expect(report.deals, count);
      }
    });

    // With a time budget in the specification too, the count is a limit
    // of a search by time (E02-REQ-21).
    test('with a count and no time budget in its specification the bot '
        'reads no clock, whatever the budget of the request is', () {
      final expected = SearchBot(searchSpec(7, playouts: 8))
          .search(requestOf(view))!;
      expect(expected.means, goldenMeans);
      final bot = SearchBot(searchSpec(7, playouts: 8), startClock: noClock);
      for (final time in const [
        Duration.zero,
        Duration(milliseconds: 1),
        Duration(hours: 1),
      ]) {
        final report = bot.search(
          BotRequest(view: view, mustAct: true, budget: time),
        )!;
        expect(report.deals, 8);
        expect(report.candidates, expected.candidates);
        expect(report.means, expected.means);
        expect(report.best, expected.best);
      }
    });

    test('AD-3: the random numbers of a request do not change from run to '
        'run', () {
      // Fixed numbers: a mix that changes with the run of the program (as
      // `Object.hash` may) would change the deals and with them the means.
      final report = SearchBot(searchSpec(7, playouts: 8))
          .search(requestOf(view))!;
      expect(report.candidates, [
        play('3j 3s'),
        play('3j'),
        play('8p'),
        play('As'),
      ]);
      expect(report.means, goldenMeans);
      expect(report.best, play('8p'));
      expect(
        dealUnseenCards(view, Rng(1)).map((hand) => hand.join(' ')).toList(),
        goldenDeal,
      );
    });
  });

  group('E02-REQ-15 search by time', () {
    // Seat 0 leads with 6 cards, the other seats hold 5 cards each.
    final view = viewOf('3j 3s 8p 9r Kj As');

    SearchBot timed(TestClock clock, {Duration? own, int seed = 7}) =>
        SearchBot(
          searchSpec(seed, playouts: null, budget: own),
          startClock: clock.start,
        );

    BotRequest requestWith(Duration time) =>
        BotRequest(view: view, mustAct: true, budget: time);

    /// The report of a search by count with the same seed.
    SearchReport counted(int deals) =>
        SearchBot(searchSpec(7, playouts: deals)).search(requestOf(view))!;

    test('a budget of 100 ms and 10 ms for each deal: the bot plays more '
        'than 1 deal and fewer than 10, stops before the clock passes the '
        'budget and gives a legal move', () async {
      final clock = TestClock.every(ms10);
      final bot = timed(clock, own: ms100);
      expect(bot.playouts, isNull);
      final report = bot.search(requestOf(view))!;
      expect(report.deals, greaterThan(1));
      expect(report.deals, lessThan(10));
      // After 9 deals the tenth one would end at the budget: one tenth of
      // the budget stays free.
      expect(report.deals, 9);
      expect(clock.starts, 1);
      // One read of the clock after each deal.
      expect(clock.reads, report.deals);
      expect(clock.time, lessThanOrEqualTo(ms100));
      expect(legalMovesInView(view), contains(report.best));
      // The deals are those of a search by count with as many deals.
      final same = counted(9);
      expect(report.candidates, same.candidates);
      expect(report.means, same.means);
      expect(report.best, same.best);
      // The answer of the bot is the move of its search.
      final answer = await timed(
        TestClock.every(ms10),
        own: ms100,
      ).chooseMove(requestOf(view));
      expect(answer, report.best);
    });

    test('the first deal alone is longer than the budget: the bot gives its '
        'move after that one deal', () {
      for (final step in const [
        Duration(milliseconds: 91),
        Duration(milliseconds: 150),
        Duration(seconds: 30),
      ]) {
        final clock = TestClock.every(step);
        final report = timed(clock, own: ms100).search(requestOf(view))!;
        expect(report.deals, 1, reason: '$step');
        expect(clock.reads, 1);
        expect(legalMovesInView(view), contains(report.best));
        expect(report.means, counted(1).means);
      }
    });

    test('the time used plus the longest deal so far must fit: after a '
        'long deal the bot does not start one more that could be as '
        'long', () {
      // 10 ms, then 40 ms: 50 ms are used, and a deal of 40 ms more ends
      // at 90 ms, so the third deal runs. After it 60 ms are used, and a
      // deal of 40 ms would end at 100 ms.
      final clock = TestClock(const [
        ms10,
        Duration(milliseconds: 40),
        ms10,
        ms10,
      ]);
      final report = timed(clock, own: ms100).search(requestOf(view))!;
      expect(report.deals, 3);
      expect(clock.time, const Duration(milliseconds: 60));
    });

    test('the bot uses the shorter one of the budget of its specification '
        'and the budget of the request; with none in the specification '
        'the budget of the request', () {
      const second = Duration(seconds: 1);
      const four = Duration(seconds: 4);
      // 100 ms for each deal: 9 deals in 1 s, 36 deals in 4 s.
      for (final (own, time, deals) in const [
        (four, second, 9),
        (second, four, 9),
        (null, second, 9),
        (second, second, 9),
        (four, four, 36),
        (null, four, 36),
        (four, Duration(hours: 1), 36),
      ]) {
        final clock = TestClock.every(ms100);
        final report = timed(clock, own: own).search(requestWith(time))!;
        expect(report.deals, deals, reason: 'own $own, request $time');
        expect(clock.time, lessThanOrEqualTo(time));
        if (own != null) expect(clock.time, lessThanOrEqualTo(own));
      }
    });

    test('a request for an optional move gets a quarter of the budget: a '
        'bomb out of turn does not hold the next seat up for a whole '
        'budget', () {
      // Seat 0 holds a bomb, seat 1 has played, and seat 2 is on turn.
      final bombView = viewOf(
        '9j 9s 9p 9r 2j 4s',
        trick: [(1, 'Ks')],
        turn: 2,
        others: const [6, 6, 6],
      );
      const ms400 = Duration(milliseconds: 400);
      // 10 ms for each deal: 9 deals in a quarter of 400 ms, 36 in 400 ms.
      final clock = TestClock.every(ms10);
      final report = timed(clock, own: ms400).search(
        BotRequest(
          view: bombView,
          mustAct: false,
          budget: const Duration(seconds: 5),
        ),
      )!;
      expect(report.candidates, contains(null));
      expect(report.deals, 9);
      expect(clock.time, lessThanOrEqualTo(ms100));
      // A seat that must act has the whole budget.
      final whole = TestClock.every(ms10);
      expect(timed(whole, own: ms400).search(requestWith(ms400))!.deals, 36);
    });

    test('the deal limit: with a clock that never moves the bot stops at '
        '200 deals', () {
      expect(SearchBot.maxDeals, 200);
      final clock = TestClock.every(Duration.zero);
      final report = timed(clock, own: ms100).search(requestOf(view))!;
      expect(report.deals, 200);
      expect(clock.reads, 200);
      expect(legalMovesInView(view), contains(report.best));
      // Also with a budget that 200 deals do not use up.
      final fast = TestClock.every(const Duration(milliseconds: 1));
      expect(
        timed(
          fast,
          own: const Duration(seconds: 4),
        ).search(requestOf(view))!.deals,
        200,
      );
    });

    test('E02-REQ-21: a playout count and a time budget in the '
        'specification are 2 limits, and the search stops at the first '
        'one', () {
      SearchBot limited(TestClock clock, int deals, Duration own) => SearchBot(
        searchSpec(7, playouts: deals, budget: own),
        startClock: clock.start,
      );

      // The count first: 100 ms have room for 9 deals of 10 ms.
      final byCount = TestClock.every(ms10);
      final report = limited(byCount, 5, ms100).search(requestOf(view))!;
      expect(report.deals, 5);
      expect(byCount.reads, 5);
      // The deals are those of a search by count with as many deals.
      expect(report.means, counted(5).means);
      expect(report.best, counted(5).best);

      // The time first.
      final byTime = TestClock.every(ms10);
      expect(limited(byTime, 50, ms100).search(requestOf(view))!.deals, 9);

      // The count takes the place of the limit of 200 deals.
      final fast = TestClock.every(const Duration(milliseconds: 1));
      expect(
        limited(
          fast,
          400,
          const Duration(seconds: 4),
        ).search(requestOf(view))!.deals,
        400,
      );
    });

    test('a request with a budget of zero: one deal, and a legal move', () {
      final clock = TestClock.every(const Duration(microseconds: 1));
      final report = timed(clock).search(requestWith(Duration.zero))!;
      expect(report.deals, 1);
      expect(legalMovesInView(view), contains(report.best));
    });

    test('each search starts its own clock', () {
      final clock = TestClock.every(ms10);
      final bot = timed(clock, own: ms100);
      expect(bot.search(requestOf(view))!.deals, 9);
      expect(bot.search(requestOf(view))!.deals, 9);
      expect(clock.starts, 2);
    });

    test('a request that the bot answers with no search: no deal, and no '
        'read of the clock', () {
      final clock = TestClock.every(ms10);
      final bot = timed(clock, own: ms100);
      final grandTichu = requestOf(
        viewOf(
          '2j 3s 4p 6r 7j 8s 9p Jr',
          phase: Phase.grandTichu,
          others: const [8, 8, 8],
          turn: null,
        ),
      );
      expect(bot.search(grandTichu), isNull);
      expect(
        bot.choose(grandTichu),
        HeuristicBot(heuristicSpec(1)).choose(grandTichu),
      );
      expect(clock.reads, 0);
      expect(bot.fewestDeals, isNull);
    });

    test('with the clock of the machine the bot of createBot gives a legal '
        'move within its budget', () async {
      const own = Duration(milliseconds: 300);
      final bot = createBot(searchSpec(7, playouts: null, budget: own));
      final watch = Stopwatch()..start();
      final move = await bot.chooseMove(requestOf(view));
      final used = watch.elapsed;
      expect(legalMovesInView(view), contains(move));
      final deals = (bot as DealCounter).fewestDeals;
      expect(deals, greaterThanOrEqualTo(1));
      expect(deals, lessThanOrEqualTo(SearchBot.maxDeals));
      // The bound of the bot is its budget. The test allows for a machine
      // that stalls in the last deal.
      expect(used, lessThan(own * 3));
    });

    test('a specification with a budget below 1 ms or with parts of a '
        'millisecond is an ArgumentError', () {
      for (final own in const [
        Duration.zero,
        Duration(microseconds: 500),
        Duration(microseconds: 1500),
        Duration(milliseconds: -1),
      ]) {
        expect(
          () => SearchBot(searchSpec(7, playouts: null, budget: own)),
          throwsArgumentError,
          reason: '$own',
        );
        expect(
          () => createBot(searchSpec(7, budget: own)),
          throwsArgumentError,
          reason: '$own',
        );
      }
    });
  });

  group('OKR-4 the deals of a search bot for the bot report', () {
    final view = viewOf('3j 3s 8p 9r Kj As');

    test('the bot counts the fewest deals of its searches', () {
      // The second search has time for 4 deals only.
      final steps = [ms10];
      final bot = SearchBot(
        searchSpec(7, playouts: null, budget: ms100),
        startClock: () => TestClock(steps).start(),
      );
      expect(bot, isA<DealCounter>());
      expect(bot.fewestDeals, isNull);
      expect(bot.search(requestOf(view))!.deals, 9);
      expect(bot.fewestDeals, 9);
      steps[0] = const Duration(milliseconds: 20);
      expect(bot.search(requestOf(view))!.deals, 4);
      expect(bot.fewestDeals, 4);
      steps[0] = ms10;
      expect(bot.choose(requestOf(view)), isNotNull);
      expect(bot.fewestDeals, 4);
    });

    test('the bot counts its searches, their deals and the searches that '
        'the time limit ended before the deal limit', () {
      // 10 ms a deal: a budget of 100 ms has time for 9 deals.
      final byTime = SearchBot(
        searchSpec(7, playouts: null, budget: ms100),
        startClock: () => TestClock.every(ms10).start(),
      );
      expect(byTime.searches, 0);
      expect(byTime.dealsPlayed, 0);
      expect(byTime.searchesEndedByTime, 0);
      byTime.search(requestOf(view));
      byTime.search(requestOf(view));
      expect(byTime.searches, 2);
      expect(byTime.dealsPlayed, 18);
      expect(byTime.searchesEndedByTime, 2);
      // A deal limit of 5 ends the search before the time does.
      final byDeals = SearchBot(
        searchSpec(7, playouts: 5, budget: ms100),
        startClock: () => TestClock.every(ms10).start(),
      );
      byDeals.search(requestOf(view));
      expect(byDeals.searches, 1);
      expect(byDeals.dealsPlayed, 5);
      expect(byDeals.searchesEndedByTime, 0);
      // A search by count has no time limit.
      final byCount = SearchBot(searchSpec(7, playouts: 3));
      byCount.search(requestOf(view));
      byCount.search(requestOf(view));
      expect(byCount.searches, 2);
      expect(byCount.dealsPlayed, 6);
      expect(byCount.searchesEndedByTime, 0);
    });

    test('a bot that has not searched has no count, also after requests '
        'that it answers with no search', () async {
      final bot = createBot(searchSpec(7, playouts: 3)) as SearchBot;
      expect(bot.fewestDeals, isNull);
      final request = requestOf(
        viewOf(
          '2j 3s 4p 6r 7j 8s 9p Jr',
          phase: Phase.grandTichu,
          others: const [8, 8, 8],
          turn: null,
        ),
      );
      expect(await bot.chooseMove(request), isA<GrandTichuDecision>());
      expect(bot.fewestDeals, isNull);
    });

    test('with a playout count the fewest deals are the count', () async {
      final bot = createBot(searchSpec(7, playouts: 3)) as SearchBot;
      await bot.chooseMove(requestOf(view));
      await bot.chooseMove(requestOf(view));
      expect(bot.fewestDeals, 3);
    });

    test('the count changes no answer: a bot that has searched gives the '
        'same report as a new bot', () {
      final bot = SearchBot(searchSpec(7, playouts: 5));
      final first = bot.search(requestOf(view))!;
      final again = bot.search(requestOf(view))!;
      final fresh = SearchBot(searchSpec(7, playouts: 5))
          .search(requestOf(view))!;
      expect(again.means, first.means);
      expect(fresh.means, first.means);
      expect(again.best, fresh.best);
    });
  });

  group('the search bot in single positions', () {
    SearchBot bot({int playouts = 6}) =>
        SearchBot(searchSpec(3, playouts: playouts));

    test('with the only other seat in play it finds the play that wins the '
        'round, where the heuristic bot gives the round away', () {
      // Seat 2 and seat 3 have finished. Seat 1 holds the other 3 cards.
      final view = endgameView();
      final heuristic = HeuristicBot(heuristicSpec(1)).choose(requestOf(view));
      final report = bot().search(requestOf(view))!;
      printOnFailure('${report.candidates} ${report.means}');
      expect(report.candidates.first, heuristic);
      expect(report.best, isNot(heuristic));
      expect(report.means.first, lessThan(0));
      final best = report.candidates.indexOf(report.best);
      expect(report.means[best], greaterThan(0));
    });

    test('2 full houses with the same triple are 2 candidates', () {
      final report = bot().search(
        requestOf(viewOf('9j 9s 9p 3j 3s Kj Ks 5r', others: const [8, 8, 8])),
      )!;
      expect(report.candidates, contains(play('9j 9s 9p 3j 3s')));
      expect(report.candidates, contains(play('9j 9s 9p Kj Ks')));
    });

    test('the other seats call Tichu before the candidates are played, as '
        'at the table: every candidate meets the same calls', () {
      // The first lead of a round. In this deal seat 1 holds a hand with
      // which the heuristic bot calls Tichu.
      final view = viewOf(
        'Mah 2j 2s 2p 3j 3s 3p 4j 4s 4p 5j 7r 9r Jr',
        others: const [14, 14, 14],
      );
      final hands = [
        view.hand,
        parseCards('Dra Phx Aj As Ap Ar Kj Ks Kp Kr Qj Qs Qp Qr'),
        parseCards('Dog 2r 3r 4r 5s 5p 6j 6s 7j 8s 9j Tp Ts Js'),
        parseCards('5r 6p 6r 7s 7p 8j 8p 8r 9s 9p Tj Tr Jj Jp'),
      ];
      expect({for (final hand in hands) ...hand}, hasLength(56));
      final seat1 = viewFor(bot().rootOf(view, hands), 1);
      expect(
        HeuristicBot(heuristicSpec(1)).choose(
          requestOf(
            viewOf(
              'Dra Phx Aj As Ap Ar Kj Ks Kp Kr Qj Qs Qp Qr',
              others: const [14, 14, 14],
              turn: 1,
            ),
            mustAct: false,
          ),
        ),
        const CallTichu(),
      );
      final root = bot().rootOf(view, hands);
      expect(root.calls[1], TichuCall.tichu);
      expect(root.calls[0], TichuCall.none);
      expect(root.hands, hands);
      expect(root.turn, 0);
      expect(seat1.hand, hands[1]);
    });

    test('a bomb out of turn on the trick of an opponent: the candidates '
        'are "no move" and the bomb', () {
      final view = viewOf(
        '9j 9s 9p 9r 2j 4s',
        trick: [(1, 'Ks')],
        turn: 2,
        others: const [6, 6, 6],
      );
      final report = bot().search(requestOf(view, mustAct: false))!;
      expect(report.candidates, hasLength(2));
      expect(report.candidates, contains(null));
      expect(report.candidates, contains(play('9j 9s 9p 9r')));
      final answer = bot().choose(requestOf(view, mustAct: false));
      expect(answer, report.best);
      expect(answer, anyOf(isNull, play('9j 9s 9p 9r')));
    });

    test('no bomb on the trick of the partner, and no playout', () {
      final view = viewOf(
        '9j 9s 9p 9r 2j 4s',
        trick: [(2, 'Ks')],
        turn: 3,
        others: const [6, 6, 6],
      );
      final request = requestOf(view, mustAct: false);
      expect(bot().search(request), isNull);
      expect(bot().choose(request), isNull);
    });

    test('the gift of a Dragon trick: the candidates are the 2 seats of the '
        'other team', () {
      final view = viewOf(
        '2j 4s 6p',
        phase: Phase.dragonGift,
        trick: [(1, 'As'), (0, 'Dra')],
        others: const [3, 5, 1],
      );
      final report = bot().search(requestOf(view))!;
      expect(report.candidates.toSet(), {
        const GiveDragonTrick(1),
        const GiveDragonTrick(3),
      });
      expect(bot().choose(requestOf(view)), report.best);
    });

    test('a Tichu call while the seat need not act: the answer of the '
        'heuristic bot, with no playout', () {
      const others = [14, 14, 14];
      final strong = viewOf(
        'Dra Phx Aj As Ap Kj Ks Qj Qs Jj Tj 9j 8s 2j',
        turn: 1,
        others: others,
      );
      final weak = viewOf(
        '2j 3s 4p 6r 7j 8s 9p Jr Qj Ks 2s 3p 4r 6j',
        turn: 1,
        others: others,
      );
      final heuristic = HeuristicBot(heuristicSpec(1));
      for (final view in [strong, weak]) {
        final request = requestOf(view, mustAct: false);
        expect(bot().search(request), isNull);
        expect(bot().choose(request), heuristic.choose(request));
      }
      expect(
        bot().choose(requestOf(strong, mustAct: false)),
        const CallTichu(),
      );
      expect(bot().choose(requestOf(weak, mustAct: false)), isNull);
    });

    test('a Tichu call of the heuristic bot at the turn of the seat: the '
        'candidates are the call and the play with no call', () {
      final view = viewOf(
        'Dra Phx Aj As Ap Kj Ks Qj Qs Jj Tj 9j 8s Mah',
        others: const [14, 14, 14],
      );
      final request = requestOf(view);
      expect(HeuristicBot(heuristicSpec(1)).choose(request), const CallTichu());
      final report = bot().search(request)!;
      expect(report.candidates, hasLength(2));
      expect(report.candidates.first, const CallTichu());
      expect(report.candidates.last, isA<PlayCards>());
      expect(legalMovesInView(view), contains(report.candidates.last));
      expect(report.candidates, contains(bot().choose(request)));
    });

    test('a view that shows fewer unseen cards than the other seats hold is '
        'a StateError', () {
      // Seat 1 holds 2 cards, and all cards but one are played.
      final deck = fullDeck();
      final state = GameState(
        setup: const MatchSetup(seed: 0),
        phase: Phase.playing,
        hands: [
          [deck[0]],
          [deck[1], deck[2]],
          const [],
          const [],
        ],
        turn: 0,
        tricks: [
          for (var id = 2; id < Card.count; id++)
            FinishedTrick(
              plays: [
                TrickPlay(1, classify([deck[id]])!),
              ],
              takenBy: 1,
            ),
        ],
      );
      expect(
        () => dealUnseenCards(viewFor(state, 0), Rng(1)),
        throwsStateError,
      );
    });
  });
}

PlayCards play(String cards, {int? wish}) =>
    PlayCards(parseCards(cards), wish: wish);

/// A lead of seat 0 against seat 1 alone: the seats 2 and 3 have finished,
/// and every card that is in no hand lies in a finished trick. So the view
/// of seat 0 tells the hand of seat 1.
SeatView endgameView() {
  final hands = [
    parseCards('3j 6j 8p'),
    parseCards('5r 6r Kp'),
    const <Card>[],
    const <Card>[],
  ];
  final inHands = {for (final hand in hands) ...hand};
  final state = GameState(
    setup: const MatchSetup(seed: 0),
    phase: Phase.playing,
    hands: hands,
    turn: 0,
    finishOrder: const [2, 3],
    tricks: [
      for (final card in fullDeck())
        if (!inHands.contains(card))
          FinishedTrick(
            plays: [
              TrickPlay(card == Card.dog ? 2 : 3, classify([card])!),
            ],
            takenBy: 3,
          ),
    ],
  );
  return viewFor(state, 0);
}

/// The values of the test "the random numbers of a request do not change
/// from run to run".
const List<double> goldenMeans = [48.125, 41.875, 60.0, 31.875];
const List<String> goldenDeal = [
  '3j 3s 8p 9r Kj As',
  '5j 6r 8j 8s Dra',
  '2r 6j Tr Qs Dog',
  '5r 7s 8r Jr Ap',
];

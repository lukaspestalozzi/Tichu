import 'package:test/test.dart';
import 'package:tichu_bots/tichu_bots.dart';
import 'package:tichu_engine/tichu_engine.dart';

import 'support.dart';

BotSpec searchSpec(int seed, {int? playouts = 4}) => BotSpec(
  botId: SearchBot.id,
  level: SearchBot.level,
  seed: seed,
  playouts: playouts,
);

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

    test('no count: a fixed default count, whatever the time budget is', () {
      final bot = SearchBot(searchSpec(7, playouts: null));
      expect(bot.spec.playouts, isNull);
      expect(bot.playouts, SearchBot.defaultPlayouts);
      final withCount = SearchBot(
        searchSpec(7, playouts: SearchBot.defaultPlayouts),
      );
      SearchReport reportFor(SearchBot bot, Duration budget) =>
          bot.search(BotRequest(view: view, mustAct: true, budget: budget))!;
      final expected = reportFor(withCount, budget);
      for (final time in const [
        Duration.zero,
        Duration(milliseconds: 1),
        Duration(hours: 1),
      ]) {
        final report = reportFor(bot, time);
        expect(report.deals, SearchBot.defaultPlayouts);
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

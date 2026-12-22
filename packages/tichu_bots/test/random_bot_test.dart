import 'package:test/test.dart';
import 'package:tichu_bots/tichu_bots.dart';
import 'package:tichu_engine/tichu_engine.dart';

const Duration budget = Duration(seconds: 5);

BotSpec randomSpec(int seed) => BotSpec(botId: RandomBot.id, seed: seed);

/// What a match of 4 random bots asked its bots, and where it stopped.
class Recording {
  final requests = <BotRequest>[];
  late GameState last;
  int rounds = 0;
}

/// Plays a match of 4 random bots for at most [maxRounds] rounds and records
/// every request. Fails when the engine rejects a move of a bot.
Future<Recording> record({required int seed, required int maxRounds}) async {
  final recording = Recording();
  final bots = [
    for (var seat = 0; seat < seatCount; seat++)
      RandomBot(randomSpec(seed * 4 + seat)),
  ];
  var state = newGame(MatchSetup(seed: seed));
  while (state.phase != Phase.matchEnd && recording.rounds < maxRounds) {
    final actors = seatsToAct(state);
    var seat = -1;
    Move? move;
    // The optional moves first: a Tichu call or a bomb out of turn.
    for (var s = 0; s < seatCount && move == null; s++) {
      if (actors.contains(s) || legalMoves(state, s).isEmpty) continue;
      final request = BotRequest(
        view: viewFor(state, s),
        mustAct: false,
        budget: budget,
      );
      recording.requests.add(request);
      move = await bots[s].chooseMove(request);
      seat = s;
    }
    if (move == null) {
      seat = actors.first;
      final request = BotRequest(
        view: viewFor(state, seat),
        mustAct: true,
        budget: budget,
      );
      recording.requests.add(request);
      move = await bots[seat].chooseMove(request);
      expect(move, isNotNull, reason: 'seat $seat must act');
    }
    final result = apply(state, seat, move!);
    if (result is! Accepted) fail('seed $seed, seat $seat, $move: $result');
    if (state.phase != Phase.roundEnd &&
        (result.state.phase == Phase.roundEnd ||
            result.state.phase == Phase.matchEnd)) {
      recording.rounds++;
    }
    state = result.state;
  }
  recording.last = state;
  return recording;
}

Future<List<Move?>> answers(BotSpec spec, List<BotRequest> requests) async {
  final bot = createBot(spec);
  return [for (final request in requests) await bot.chooseMove(request)];
}

void main() {
  group('E01-REQ-19 random bot', () {
    late List<BotRequest> requests;

    setUpAll(() async {
      requests = (await record(seed: 1, maxRounds: 3)).requests;
      expect(requests.length, greaterThan(300));
      expect(requests.where((request) => !request.mustAct), isNotEmpty);
    });

    test('two bots with the same seed give the same moves for the same seat '
        'views', () async {
      final first = await answers(randomSpec(42), requests);
      final second = await answers(randomSpec(42), requests);
      expect(second, first);
      expect(first.whereType<Move>().length, greaterThan(100));
    });

    test('a bot with another seed gives other moves', () async {
      final first = await answers(randomSpec(42), requests);
      final other = await answers(randomSpec(43), requests);
      expect(other, isNot(first));
    });

    test('every answer is a legal move; "no move" comes only when the seat '
        'need not act', () async {
      final moves = await answers(randomSpec(7), requests);
      for (var i = 0; i < requests.length; i++) {
        final move = moves[i];
        if (move == null) {
          expect(requests[i].mustAct, isFalse, reason: 'request $i');
        } else {
          expect(
            legalMovesInView(requests[i].view).contains(move),
            isTrue,
            reason: 'request $i: $move',
          );
        }
      }
    });

    test('calls Grand Tichu in about 1 of 20 hands', () async {
      final view = viewFor(newGame(const MatchSetup(seed: 3)), 2);
      final bot = RandomBot(randomSpec(5));
      var calls = 0;
      for (var i = 0; i < 4000; i++) {
        final move = await bot.chooseMove(
          BotRequest(view: view, mustAct: true, budget: budget),
        );
        expect(move, isA<GrandTichuDecision>());
        if ((move as GrandTichuDecision).call) calls++;
      }
      // Expected 200.
      expect(calls, inInclusiveRange(130, 270));
    });

    test('answers 1 of 4 requests when the seat need not act', () async {
      // Seat 2 is not at turn and holds a bomb on an open trick.
      final state = GameState(
        setup: const MatchSetup(seed: 0),
        phase: Phase.playing,
        hands: [
          parseCards('2j'),
          parseCards('3j'),
          parseCards('9j 9s 9p 9r'),
          parseCards('4j'),
        ],
        turn: 1,
        trick: [TrickPlay(0, classify(parseCards('Kj'))!)],
      );
      final bomb = PlayCards(parseCards('9j 9s 9p 9r'));
      expect(legalMoves(state, 2), [bomb]);
      final view = viewFor(state, 2);
      final bot = RandomBot(randomSpec(5));
      var moves = 0;
      for (var i = 0; i < 8000; i++) {
        final move = await bot.chooseMove(
          BotRequest(view: view, mustAct: false, budget: budget),
        );
        if (move == null) continue;
        expect(move, bomb);
        moves++;
      }
      // Expected 2,000.
      expect(moves, inInclusiveRange(1800, 2200));
    });

    test('gives no move when the only optional move is a call that it does '
        'not make', () async {
      // Before the first lead a seat that is not at turn may call Tichu and
      // has no other move.
      var state = newGame(const MatchSetup(seed: 3));
      for (var seat = 0; seat < seatCount; seat++) {
        state = (apply(
          state,
          seat,
          const GrandTichuDecision(false),
        ) as Accepted).state;
      }
      for (var seat = 0; seat < seatCount; seat++) {
        state =
            (apply(state, seat, fallbackMove(state, seat)) as Accepted).state;
      }
      final waiting = nextSeat(state.turn!);
      expect(legalMoves(state, waiting), [const CallTichu()]);
      final view = viewFor(state, waiting);
      final bot = RandomBot(randomSpec(9));
      var calls = 0;
      for (var i = 0; i < 16000; i++) {
        final move = await bot.chooseMove(
          BotRequest(view: view, mustAct: false, budget: budget),
        );
        if (move == null) continue;
        expect(move, const CallTichu());
        calls++;
      }
      // Expected 200: 1 of 4 requests, and a call in 1 of 20 of them.
      expect(calls, inInclusiveRange(130, 270));
    });

    test('E02-REQ-05: the call request of the exchange gets a call or no '
        'move, and never exchange cards', () async {
      // The exchange starts: every seat holds 14 cards and has given none.
      var state = newGame(const MatchSetup(seed: 3));
      for (var seat = 0; seat < seatCount; seat++) {
        state = (apply(
          state,
          seat,
          GrandTichuDecision(seat == 3),
        ) as Accepted).state;
      }
      expect(state.phase, Phase.exchange);
      final view = viewFor(state, 1);
      // The engine lists the call and the exchange cards of the seat.
      final legal = legalMovesInView(view);
      expect(legal, contains(const CallTichu()));
      expect(legal.whereType<ExchangeCards>(), hasLength(2184));
      final bot = RandomBot(randomSpec(9));
      var calls = 0;
      for (var i = 0; i < 16000; i++) {
        final move = await bot.chooseMove(
          BotRequest(view: view, mustAct: false, budget: budget),
        );
        if (move == null) continue;
        expect(move, const CallTichu());
        calls++;
      }
      // Expected 200: 1 of 4 requests, and a call in 1 of 20 of them.
      expect(calls, inInclusiveRange(130, 270));

      // A seat that called Grand Tichu cannot call: no move.
      final grand = viewFor(state, 3);
      for (var i = 0; i < 400; i++) {
        expect(
          await bot.chooseMove(
            BotRequest(view: grand, mustAct: false, budget: budget),
          ),
          isNull,
        );
      }
      // The request for the cards of the seat still gets exchange cards or
      // a call.
      var cards = 0;
      for (var i = 0; i < 400; i++) {
        final move = await bot.chooseMove(
          BotRequest(view: view, mustAct: true, budget: budget),
        );
        expect(legal, contains(move));
        if (move is ExchangeCards) cards++;
      }
      expect(cards, greaterThan(300));
    });

    test('a match of 4 random bots reaches its end', () async {
      final recording = await record(seed: 2, maxRounds: 500);
      expect(recording.last.phase, Phase.matchEnd);
      expect(recording.last.winningTeam, isNotNull);
    });
  });
}

import 'package:test/test.dart';
import 'package:tichu_bots/tichu_bots.dart';
import 'package:tichu_engine/tichu_engine.dart';

const Duration budget = Duration(seconds: 5);

BotSpec heuristicSpec(int seed) =>
    BotSpec(botId: HeuristicBot.id, level: HeuristicBot.level, seed: seed);

/// One request to a heuristic bot and its answer.
typedef Asked = ({BotRequest request, Move? move});

/// What the heuristic bots of some matches were asked, and how the matches
/// ended.
class Recording {
  final asked = <Asked>[];
  int matches = 0;
  int finished = 0;
}

/// Plays the match with [seed] to its end and adds every request to a
/// heuristic bot to [recording]. [botIds] names the bot of each seat.
///
/// The loop asks the bots as the table does: the call request of the
/// exchange, then the optional moves, then the first seat that must act.
/// Fails when the engine rejects a move of a bot.
Future<void> record(
  Recording recording, {
  required int seed,
  required List<String> botIds,
  int targetPoints = 1000,
}) async {
  final bots = [
    for (var seat = 0; seat < seatCount; seat++)
      createBot(
        BotSpec(
          botId: botIds[seat],
          level: botLevels[botIds[seat]]!,
          seed: seed * 4 + seat,
        ),
      ),
  ];
  var state = newGame(MatchSetup(seed: seed, targetPoints: targetPoints));
  var callRound = -1;
  final callAsked = <int>{};

  Future<Move?> ask(int seat, {required bool mustAct}) async {
    final request = BotRequest(
      view: viewFor(state, seat),
      mustAct: mustAct,
      budget: budget,
    );
    final move = await bots[seat].chooseMove(request);
    if (bots[seat] is HeuristicBot) {
      recording.asked.add((request: request, move: move));
    }
    return move;
  }

  var steps = 0;
  while (state.phase != Phase.matchEnd) {
    expect(++steps, lessThan(200000), reason: 'seed $seed does not end');
    final actors = seatsToAct(state);
    var seat = -1;
    Move? move;
    // The call request of the exchange, one time for each seat.
    if (state.phase == Phase.exchange &&
        state.exchanges.every((cards) => cards == null)) {
      if (callRound != state.roundIndex) {
        callRound = state.roundIndex;
        callAsked.clear();
      }
      for (var s = 0; s < seatCount && move == null; s++) {
        if (state.calls[s] != TichuCall.none || !callAsked.add(s)) continue;
        move = await ask(s, mustAct: false);
        seat = s;
        if (move != null) {
          expect(move, const CallTichu(), reason: 'call request, seed $seed');
        }
      }
    }
    // The optional moves: a Tichu call or a bomb out of turn.
    for (var s = 0; s < seatCount && move == null; s++) {
      if (actors.contains(s) || legalMoves(state, s).isEmpty) continue;
      move = await ask(s, mustAct: false);
      seat = s;
    }
    if (move == null) {
      seat = actors.first;
      move = await ask(seat, mustAct: true);
      expect(move, isNotNull, reason: 'seat $seat must act, seed $seed');
    }
    final result = apply(state, seat, move!);
    if (result is! Accepted) fail('seed $seed, seat $seat, $move: $result');
    state = result.state;
  }
  recording.matches++;
  if (state.winningTeam != null) recording.finished++;
}

/// The situation of a request, by the names of the I/O matrix of the story.
String situationOf(BotRequest request) {
  final view = request.view;
  switch (view.phase) {
    case Phase.grandTichu:
      return 'grandTichu';
    case Phase.exchange:
      return request.mustAct ? 'exchange' : 'callRequest';
    case Phase.dragonGift:
      return request.mustAct ? 'dragonGift' : 'optional in dragonGift';
    case Phase.roundEnd:
      return 'nextRound';
    case Phase.matchEnd:
      return 'matchEnd';
    case Phase.playing:
      break;
  }
  if (!request.mustAct) {
    final moves = legalMovesInView(view);
    final call = moves.contains(const CallTichu());
    final bomb = moves.any((move) => move is PlayCards);
    return bomb ? 'optional bomb' : (call ? 'optional call' : 'optional');
  }
  final wish = view.wish != null ? ', open wish' : '';
  if (view.trick.isEmpty) return 'lead$wish';
  return 'answer to ${view.trick.last.combination.type.name}$wish';
}

/// A view for seat 0 with [hand], by default in the phase `playing` with
/// seat 0 at turn. The other seats hold [others] cards each: the lowest
/// cards that are free. The bot cannot see them.
SeatView viewOf(
  String hand, {
  Phase phase = Phase.playing,
  List<(int, String)> trick = const [],
  List<int> others = const [5, 5, 5],
  List<TichuCall> calls = noCalls,
  int? turn = 0,
  int? wish,
  List<int> finishOrder = const [],
  List<bool> ready = const [false, false, false, false],
}) {
  final cards = parseCards(hand);
  final used = {...cards, for (final (_, play) in trick) ...parseCards(play)};
  final free = [
    for (final card in fullDeck())
      if (!used.contains(card)) card,
  ];
  var next = 0;
  final hands = [
    cards,
    for (final count in others) [for (var i = 0; i < count; i++) free[next++]],
  ];
  final plays = <TrickPlay>[];
  for (final (seat, play) in trick) {
    final combination = classify(parseCards(play))!;
    plays.add(
      TrickPlay(
        seat,
        combination.playedOn(plays.isEmpty ? null : plays.last.combination),
      ),
    );
  }
  final state = GameState(
    setup: const MatchSetup(seed: 0),
    phase: phase,
    hands: hands,
    calls: calls,
    turn: turn,
    trick: plays,
    wish: wish,
    finishOrder: finishOrder,
    readyForNextRound: ready,
  );
  return viewFor(state, 0);
}

const List<TichuCall> noCalls = [
  TichuCall.none,
  TichuCall.none,
  TichuCall.none,
  TichuCall.none,
];

/// The calls of a round in which only [seat] has made [call].
List<TichuCall> callOf(int seat, TichuCall call) => [
  for (var s = 0; s < seatCount; s++) s == seat ? call : TichuCall.none,
];

/// The answer of a heuristic bot to a request with [view]. Fails when the
/// answer is not a legal move.
Move? choose(SeatView view, {bool mustAct = true}) {
  final move = HeuristicBot(heuristicSpec(1))
      .choose(BotRequest(view: view, mustAct: mustAct, budget: budget));
  if (move != null) expect(legalMovesInView(view), contains(move));
  return move;
}

PlayCards play(String cards, {int? wish}) =>
    PlayCards(parseCards(cards), wish: wish);

void main() {
  group('E02-REQ-04 heuristic bot', () {
    final recording = Recording();

    setUpAll(() async {
      const h = HeuristicBot.id;
      const r = RandomBot.id;
      // 4 heuristic bots, and heuristic against random in both seatings.
      for (var seed = 1; seed <= 20; seed++) {
        await record(recording, seed: seed, botIds: [h, h, h, h]);
      }
      for (var seed = 1; seed <= 40; seed++) {
        await record(recording, seed: seed, botIds: [h, r, h, r]);
        await record(recording, seed: seed, botIds: [r, h, r, h]);
      }
    });

    test('the matches of the recording reach their end', () {
      expect(recording.matches, 100);
      expect(recording.finished, 100);
      expect(recording.asked.length, greaterThan(30000));
    });

    test('every answer is a move of legalMovesInView; "no move" comes only '
        'when the seat need not act', () {
      for (final (:request, :move) in recording.asked) {
        if (move == null) {
          expect(request.mustAct, isFalse);
          continue;
        }
        if (move is ExchangeCards) {
          // The list of the engine holds 2,184 exchange moves: the next
          // test reads it. The engine accepts 3 different cards of the hand.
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

    test('the exchange cards are moves of legalMovesInView', () {
      final exchanges = [
        for (final asked in recording.asked)
          if (asked.move is ExchangeCards) asked,
      ];
      expect(exchanges.length, greaterThan(500));
      // Every 7th one against the full list of the engine.
      for (var i = 0; i < exchanges.length; i += 7) {
        expect(
          legalMovesInView(exchanges[i].request.view),
          contains(exchanges[i].move),
        );
      }
    });

    test('the call request of the exchange gets a call or no move', () {
      var calls = 0;
      var requests = 0;
      for (final (:request, :move) in recording.asked) {
        if (situationOf(request) != 'callRequest') continue;
        requests++;
        expect(move, anyOf(isNull, const CallTichu()));
        if (move != null) calls++;
      }
      expect(requests, greaterThan(500));
      // The bot calls rarely before the exchange, and it does call.
      expect(calls, inInclusiveRange(1, requests ~/ 10));
    });

    test('the recording holds a request in each phase and situation', () {
      final counts = <String, int>{};
      final answers = <String, int>{};
      for (final (:request, :move) in recording.asked) {
        final situation = situationOf(request);
        counts[situation] = (counts[situation] ?? 0) + 1;
        if (move != null) answers[situation] = (answers[situation] ?? 0) + 1;
      }
      printOnFailure('requests: $counts');
      printOnFailure('answers with a move: $answers');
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
        'answer to fourOfAKind',
        'answer to straightFlush',
        'dragonGift',
        'optional call',
        'optional bomb',
        'nextRound',
      ]) {
        expect(counts[situation] ?? 0, greaterThan(0), reason: situation);
      }
      // The bot also makes each kind of optional move.
      expect(answers['optional call'] ?? 0, greaterThan(0));
      expect(answers['optional bomb'] ?? 0, greaterThan(0));
    });

    test('AD-3: 2 heuristic bots with the same seed give the same answers '
        'to the same requests', () async {
      final first = createBot(heuristicSpec(42));
      final second = createBot(heuristicSpec(42));
      for (var i = 0; i < recording.asked.length; i += 3) {
        final request = recording.asked[i].request;
        final answer = await first.chooseMove(request);
        expect(await second.chooseMove(request), answer);
        // The answer does not depend on the requests before it.
        expect(answer, recording.asked[i].move);
      }
    });
  });

  group('the rules of the heuristic bot', () {
    test('createBot builds the bot from its specification', () {
      final bot = createBot(heuristicSpec(7));
      expect(bot, isA<HeuristicBot>());
      expect(bot.spec, heuristicSpec(7));
      expect(bot.spec.information, InformationAccess.seatView);
      expect(botLevels, {'random': 0, 'heuristic': 1});
    });

    test('Grand Tichu: it calls with the Dragon, the Phoenix and an Ace, and '
        'not with a common hand', () {
      const others = [8, 8, 8];
      expect(
        choose(
          viewOf(
            'Dra Phx Aj 2j 3s 4p 6r 7j',
            phase: Phase.grandTichu,
            others: others,
            turn: null,
          ),
        ),
        const GrandTichuDecision(true),
      );
      expect(
        choose(
          viewOf(
            'Dra Kj Qs 2j 3s 4p 6r 7j',
            phase: Phase.grandTichu,
            others: others,
            turn: null,
          ),
        ),
        const GrandTichuDecision(false),
      );
    });

    group('Tichu', () {
      const strong = 'Dra Phx Aj As Ap Kj Ks Qj Qs Qp Js 9j 9s 9p';
      const common = 'Aj Ks Qp 9j 8s 8p 7r 6j 5s 4p 3r 3j 2s Mah';
      const others = [14, 14, 14];

      test('the call request before the exchange: a call with a strong '
          'hand, no move with a common one', () {
        expect(
          choose(
            viewOf(strong, phase: Phase.exchange, others: others, turn: null),
            mustAct: false,
          ),
          const CallTichu(),
        );
        expect(
          choose(
            viewOf(common, phase: Phase.exchange, others: others, turn: null),
            mustAct: false,
          ),
          isNull,
        );
      });

      test('a call before its first card, at turn and not at turn', () {
        expect(choose(viewOf(strong, others: others)), const CallTichu());
        expect(
          choose(viewOf(strong, others: others, turn: 1), mustAct: false),
          const CallTichu(),
        );
        expect(choose(viewOf(common, others: others)), isA<PlayCards>());
        expect(
          choose(viewOf(common, others: others, turn: 1), mustAct: false),
          isNull,
        );
      });

      test('no call when the partner has called', () {
        final calls = callOf(2, TichuCall.grandTichu);
        expect(
          choose(
            viewOf(
              strong,
              phase: Phase.exchange,
              others: others,
              turn: null,
              calls: calls,
            ),
            mustAct: false,
          ),
          isNull,
        );
        expect(
          choose(
            viewOf(strong, others: others, turn: 1, calls: calls),
            mustAct: false,
          ),
          isNull,
        );
      });
    });

    group('exchange', () {
      const hand = '2j 2s 2p 2r 3j 5s 6p 8j 9s Jp Qj Kr Ar Dra';
      const others = [14, 14, 14];

      test('the weakest cards go to the opponents; a bomb stays whole', () {
        final move = choose(
          viewOf(hand, phase: Phase.exchange, others: others, turn: null),
        ) as ExchangeCards;
        // The order of an exchange: next seat, partner, previous seat.
        expect({move.cards[0], move.cards[2]}, parseCards('3j 5s').toSet());
        expect(move.cards[1].rank, isNot(2));
        expect(move.cards, isNot(contains(Card.dragon)));
      });

      test('a partner that has called gets the best card, and the Dog '
          'stays', () {
        final move = choose(
          viewOf(
            'Dog 3j 4s 5s 6p 8j 9s Jp Qj Kr Ar As Phx Dra',
            phase: Phase.exchange,
            others: others,
            turn: null,
            calls: callOf(2, TichuCall.grandTichu),
          ),
        ) as ExchangeCards;
        expect(move.cards[1], Card.dragon);
        expect(move.cards, isNot(contains(Card.dog)));
        expect(move.cards, isNot(contains(Card.phoenix)));
      });

      test('a hand of bombs gives 3 different cards', () {
        final move = choose(
          viewOf(
            '2j 3j 4j 5j 6j 7j 8j 9j Tj Ks Kp Kr Kj Dra',
            phase: Phase.exchange,
            others: others,
            turn: null,
          ),
        ) as ExchangeCards;
        expect(move.cards.toSet(), hasLength(3));
      });

      test('a hand of bombs still gives the Dragon to a partner that has '
          'called, not to an opponent', () {
        // No loose card is left for the opponents: they get cards of the
        // straight flush, the partner (in the middle) gets the Dragon.
        final move = choose(
          viewOf(
            '2j 3j 4j 5j 6j 7j 8j 9j Tj Ks Kp Kr Kj Dra',
            phase: Phase.exchange,
            others: others,
            turn: null,
            calls: callOf(2, TichuCall.tichu),
          ),
        ) as ExchangeCards;
        expect(move.cards[1], Card.dragon);
        expect({move.cards[0], move.cards[2]}, parseCards('2j 3j').toSet());

        // One loose card: it goes to an opponent, the Dragon to the partner.
        final one = choose(
          viewOf(
            '4s 3j 4j 5j 6j 7j 8j 9j Tj Ks Kp Kr Kj Dra',
            phase: Phase.exchange,
            others: others,
            turn: null,
            calls: callOf(2, TichuCall.tichu),
          ),
        ) as ExchangeCards;
        expect(one.cards[1], Card.dragon);
        expect({one.cards[0], one.cards[2]}, contains(parseCards('4s').single));
      });
    });

    group('lead', () {
      test('a hand of one combination goes out', () {
        expect(choose(viewOf('Kj Ks')), play('Kj Ks'));
        expect(choose(viewOf('Aj As Ap Kj Ks')), play('Aj As Ap Kj Ks'));
        expect(choose(viewOf('7j Phx')), play('7j Phx'));
      });

      test('the low cards come first, the high cards stay', () {
        expect(choose(viewOf('3j 7s 9p Qj Ar Dra')), play('3j'));
        // A low pair before a high single.
        expect(choose(viewOf('4j 4s Ar Dra Kj')), play('4j 4s'));
      });

      test('with one losing combination left the winners come first', () {
        // The Dragon wins its trick, and the 3 is the last card.
        expect(choose(viewOf('3j Dra')), play('Dra'));
      });

      test('the Mah Jong comes early, with a wish for a rank that the bot '
          'does not hold', () {
        expect(choose(viewOf('Mah 3j 7s 9p Qj Kr')), play('Mah', wish: 14));
        expect(choose(viewOf('Mah 3j 7s 9p Kr Ar')), play('Mah', wish: 12));
      });

      test('the Dog goes to a partner that plays, and stays when the '
          'partner has finished', () {
        expect(
          choose(viewOf('Dog 3j 7s Qj', calls: callOf(2, TichuCall.tichu))),
          play('Dog'),
        );
        expect(choose(viewOf('Dog 3j 7s Qj')), play('Dog'));
        expect(
          choose(viewOf('Dog 3j 7s Qj', others: [5, 0, 5], finishOrder: [2])),
          play('3j'),
        );
      });

      test('no low single when an opponent holds one card', () {
        expect(
          choose(viewOf('3j 7s 9p 9r Qj', others: [1, 5, 5])),
          play('9p 9r'),
        );
        expect(choose(viewOf('3j 7s Qj', others: [5, 5, 1])), play('Qj'));
      });
    });

    group('answer', () {
      test('the lowest play that wins', () {
        expect(
          choose(viewOf('3j 7s 9p Qj Ar', trick: [(3, '8j')])),
          play('9p'),
        );
        expect(
          choose(viewOf('3j 7s 9p Qj Ar', trick: [(1, '5j')])),
          play('7s'),
        );
        expect(
          choose(viewOf('3j 7s 7p Qj Qs Ar', trick: [(1, '5j 5s')])),
          play('7s 7p'),
        );
      });

      test('a pass when no play wins', () {
        expect(choose(viewOf('3j 7s 9p', trick: [(1, 'Aj')])), const Pass());
        expect(
          choose(viewOf('3j 7s 9p Qj Ar', trick: [(1, '5j 5s')])),
          const Pass(),
        );
      });

      test('a pass when the partner holds the trick, except to finish', () {
        expect(choose(viewOf('3j 7s 9p Ar', trick: [(2, 'Kj')])), const Pass());
        expect(choose(viewOf('Ar', trick: [(2, 'Kj')])), play('Ar'));
      });

      test('it finishes when it can', () {
        expect(choose(viewOf('Qj', trick: [(1, '9j')])), play('Qj'));
        expect(
          choose(viewOf('6j 7s 8p 9j Tr', trick: [(3, '2j 3s 4p 5j 6r')])),
          play('6j 7s 8p 9j Tr'),
        );
      });

      test('it does not finish before a partner that has called', () {
        final calls = callOf(2, TichuCall.tichu);
        expect(
          choose(viewOf('Ar', trick: [(1, 'Kj')], calls: calls)),
          const Pass(),
        );
        expect(
          choose(viewOf('Ar', trick: [(2, 'Kj')], calls: calls)),
          const Pass(),
        );
        // A lead must be a play: one card of the pair.
        expect(choose(viewOf('Kj Ks', calls: calls)), play('Kj'));
      });

      test('a high card when an opponent is about to finish', () {
        // The pair of Kings stays whole on a common trick.
        expect(choose(viewOf('Kj Ks 5r', trick: [(1, 'Qj')])), const Pass());
        expect(
          choose(viewOf('Kj Ks 5r', trick: [(1, 'Qj')], others: [1, 5, 5])),
          play('Kj'),
        );
      });

      test('an open wish is fulfilled when the engine demands it', () {
        expect(
          choose(viewOf('3j 9p Qj', trick: [(1, '5j')], wish: 9)),
          play('9p'),
        );
        final lead = choose(viewOf('3j 9p 9s Qj', wish: 9)) as PlayCards;
        expect(lead.cards.any((card) => card.rank == 9), isTrue);
        // The wished card cannot beat the trick: the wish does not bind.
        expect(
          choose(viewOf('3j 9p Qj', trick: [(1, 'Tj')], wish: 9)),
          play('Qj'),
        );
      });

      test('an open wish does not make the bot finish before a partner whose '
          'call is open', () {
        final calls = callOf(2, TichuCall.tichu);
        // One 9 fulfils the wish; the pair would end the hand.
        expect(choose(viewOf('9p 9s', wish: 9, calls: calls)), play('9p'));
        // Without the call the hand goes out.
        expect(choose(viewOf('9p 9s', wish: 9)), play('9p 9s'));
        // The only play that fulfils the wish ends the hand: the wish binds.
        expect(
          choose(viewOf('9p', trick: [(1, '5j')], wish: 9, calls: calls)),
          play('9p'),
        );
      });
    });

    group('bomb', () {
      const hand = '7j 7s 7p 7r 3j 4s';
      final bomb = play('7j 7s 7p 7r');

      test('out of turn against an opponent that is about to finish', () {
        expect(
          choose(
            viewOf(hand, turn: 1, trick: [(3, 'Aj')], others: [5, 5, 1]),
            mustAct: false,
          ),
          bomb,
        );
      });

      test('on a trick with many points', () {
        expect(
          choose(
            viewOf(hand, turn: 1, trick: [(1, 'Kj'), (3, 'Dra')]),
            mustAct: false,
          ),
          bomb,
        );
        expect(choose(viewOf(hand, trick: [(1, 'Kj'), (3, 'Dra')])), bomb);
      });

      test('on a Tichu of an opponent', () {
        expect(
          choose(
            viewOf(
              hand,
              turn: 1,
              trick: [(3, 'Aj')],
              calls: callOf(3, TichuCall.tichu),
            ),
            mustAct: false,
          ),
          bomb,
        );
      });

      test('not on a common trick, and not on a trick of the partner', () {
        expect(
          choose(viewOf(hand, turn: 1, trick: [(3, 'Aj')]), mustAct: false),
          isNull,
        );
        expect(
          choose(
            viewOf(hand, turn: 3, trick: [(1, 'Kj'), (2, 'Dra')]),
            mustAct: false,
          ),
          isNull,
        );
        expect(choose(viewOf(hand, trick: [(3, 'Aj')])), const Pass());
      });

      test('a play does not take a card of a bomb', () {
        expect(choose(viewOf(hand, trick: [(3, '5j')])), const Pass());
        expect(choose(viewOf('7j 7s 7p 7r 3j 4s 9p')), play('3j'));
      });
    });

    test('Dragon trick: to the opponent with more cards', () {
      SeatView gift(List<int> others) => viewOf(
        '3j 4s',
        phase: Phase.dragonGift,
        trick: [(0, 'Dra')],
        others: others,
      );
      expect(choose(gift([2, 5, 6])), const GiveDragonTrick(3));
      expect(choose(gift([6, 5, 2])), const GiveDragonTrick(1));
      expect(choose(gift([4, 5, 4])), const GiveDragonTrick(1));
    });

    test('"next round": ready one time', () {
      expect(
        choose(viewOf('', phase: Phase.roundEnd, turn: null)),
        const StartNextRound(),
      );
      expect(
        choose(
          viewOf(
            '',
            phase: Phase.roundEnd,
            turn: null,
            ready: [true, false, false, false],
          ),
          mustAct: false,
        ),
        isNull,
      );
    });

    test('no move for a seat that need not act and has nothing to do', () {
      expect(
        choose(viewOf('3j 7s Qj', turn: 1, trick: [(3, 'Aj')]), mustAct: false),
        isNull,
      );
      expect(
        choose(viewOf('', phase: Phase.matchEnd, turn: null), mustAct: false),
        isNull,
      );
    });

    test('a seat that must act and has no move is a bug of the caller', () {
      expect(
        () => choose(viewOf('', phase: Phase.matchEnd, turn: null)),
        throwsStateError,
      );
    });
  });
}

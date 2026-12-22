import 'package:test/test.dart';
import 'package:tichu_engine/tichu_engine.dart';

import 'helpers.dart';

const _noCalls = [
  TichuCall.none,
  TichuCall.none,
  TichuCall.none,
  TichuCall.none,
];

void main() {
  group('E01-REQ-01 deal', () {
    test('seed 1: 8 cards per seat, then 14; 56 distinct cards', () {
      final start = newGame(const MatchSetup(seed: 1));
      expect(start.phase, Phase.grandTichu);
      expect(start.roundIndex, 0);
      expect(start.totals, [0, 0]);
      expect(start.setup.targetPoints, 1000);
      for (final hand in start.hands) {
        expect(hand, hasLength(8));
      }
      expect(allCards(start).toSet(), hasLength(32));
      expect(seatsToAct(start), [0, 1, 2, 3]);

      final dealt = dealAll(start);
      expect(dealt.phase, Phase.exchange);
      for (var seat = 0; seat < 4; seat++) {
        expect(dealt.hands[seat], hasLength(14));
        // The first 8 cards stay.
        expect(dealt.hands[seat], containsAll(start.hands[seat]));
      }
      expect(allCards(dealt).toSet(), fullDeck().toSet());
      expect(allCards(dealt), hasLength(56));
    });

    test('the deal follows from the seed alone', () {
      final a = dealAll(newGame(const MatchSetup(seed: 1)));
      final b = dealAll(newGame(const MatchSetup(seed: 1)));
      final c = dealAll(newGame(const MatchSetup(seed: 2)));
      expect(a, b);
      expect(a.hands, isNot(c.hands));
    });

    // Pins the deal of seed 1, so a change of the generator or of the deal
    // cannot pass unseen.
    test('golden deal of seed 1', () {
      final dealt = dealAll(newGame(const MatchSetup(seed: 1)));
      expect([for (final hand in dealt.hands) hand.join(' ')], _goldenDeal);
    });
  });

  group('E01-REQ-02 Grand Tichu', () {
    test('each seat answers once, in any order', () {
      var state = newGame(const MatchSetup(seed: 1));
      expect(legalMoves(state, 2), [
        const GrandTichuDecision(false),
        const GrandTichuDecision(true),
      ]);
      state = accept(state, 2, const GrandTichuDecision(true));
      expect(state.calls[2], TichuCall.grandTichu);
      expect(state.phase, Phase.grandTichu);
      expect(state.hands[2], hasLength(8));
      expect(seatsToAct(state), [0, 1, 3]);
      expect(legalMoves(state, 2), isEmpty);
      expect(
        reject(state, 2, const GrandTichuDecision(false)),
        RejectReason.alreadyDecided,
      );
      state = accept(state, 0, const GrandTichuDecision(false));
      state = accept(state, 3, const GrandTichuDecision(false));
      state = accept(state, 1, const GrandTichuDecision(false));
      expect(state.phase, Phase.exchange);
      expect(state.calls, [
        TichuCall.none,
        TichuCall.none,
        TichuCall.grandTichu,
        TichuCall.none,
      ]);
    });

    test('a call after 14 cards is rejected', () {
      final state = dealAll(newGame(const MatchSetup(seed: 1)));
      expect(
        reject(state, 1, const GrandTichuDecision(true)),
        RejectReason.wrongPhase,
      );
      expect(
        reject(exchangeAll(state), 1, const GrandTichuDecision(true)),
        RejectReason.wrongPhase,
      );
    });

    test('other moves wait for the answers', () {
      final state = newGame(const MatchSetup(seed: 1));
      expect(reject(state, 0, const CallTichu()), RejectReason.wrongPhase);
      expect(reject(state, 0, const Pass()), RejectReason.wrongPhase);
      expect(
        reject(state, 0, PlayCards([state.hands[0][0]])),
        RejectReason.wrongPhase,
      );
      expect(
        reject(state, 0, ExchangeCards(state.hands[0].sublist(0, 3))),
        RejectReason.wrongPhase,
      );
      expect(
        reject(state, 0, const GiveDragonTrick(1)),
        RejectReason.wrongPhase,
      );
    });
  });

  group('E01-REQ-03 exchange', () {
    test('each named card is in the hand of its target seat', () {
      var state = dealAll(newGame(const MatchSetup(seed: 1)));
      final before = state;
      final given = <List<Card>>[
        for (var seat = 0; seat < 4; seat++)
          [
            before.hands[seat][seat],
            before.hands[seat][5],
            before.hands[seat][13],
          ],
      ];
      for (final seat in [3, 0, 2, 1]) {
        expect(seatsToAct(state), contains(seat));
        state = accept(state, seat, ExchangeCards(given[seat]));
        if (state.phase == Phase.exchange) {
          // No card moves before every seat has chosen.
          expect(state.hands, before.hands);
          expect(seatsToAct(state), isNot(contains(seat)));
        }
      }
      expect(state.phase, Phase.playing);
      for (var seat = 0; seat < 4; seat++) {
        expect(state.hands[seat], hasLength(14));
        expect(state.hands[(seat + 1) % 4], contains(given[seat][0]));
        expect(state.hands[(seat + 2) % 4], contains(given[seat][1]));
        expect(state.hands[(seat + 3) % 4], contains(given[seat][2]));
        for (final card in given[seat]) {
          expect(state.hands[seat], isNot(contains(card)));
        }
      }
      expect(allCards(state).toSet(), hasLength(56));
    });

    test('2 equal cards are rejected', () {
      final state = dealAll(newGame(const MatchSetup(seed: 1)));
      final hand = state.hands[0];
      expect(
        reject(state, 0, ExchangeCards([hand[0], hand[0], hand[1]])),
        RejectReason.invalidExchange,
      );
      expect(
        reject(state, 0, ExchangeCards([hand[0], hand[1], hand[0]])),
        RejectReason.invalidExchange,
      );
      expect(
        reject(state, 0, ExchangeCards([hand[0], hand[1]])),
        RejectReason.invalidExchange,
      );
      expect(
        reject(state, 0, ExchangeCards(hand.sublist(0, 4))),
        RejectReason.invalidExchange,
      );
    });

    test('a card of another seat and a second exchange are rejected', () {
      var state = dealAll(newGame(const MatchSetup(seed: 1)));
      final hand = state.hands[0];
      expect(
        reject(state, 0, ExchangeCards([hand[0], hand[1], state.hands[1][0]])),
        RejectReason.cardNotInHand,
      );
      state = accept(state, 0, ExchangeCards(hand.sublist(0, 3)));
      expect(
        reject(state, 0, ExchangeCards(hand.sublist(3, 6))),
        RejectReason.alreadyExchanged,
      );
      expect(reject(state, 1, const Pass()), RejectReason.wrongPhase);
    });

    test('the legal exchanges are the 14 * 13 * 12 ordered choices', () {
      final state = dealAll(newGame(const MatchSetup(seed: 1)));
      final moves = legalMoves(state, 0);
      expect(moves.whereType<ExchangeCards>(), hasLength(2184));
      expect(moves.toSet(), hasLength(2185)); // and the Tichu call
    });
  });

  group('E01-REQ-04 Tichu', () {
    test('a call after the first card of the seat is rejected', () {
      var state = playing(
        hands: [
          '2j 3j 4j 5j 6j 7j 8j 9j Tj Jj Qj Kj Aj 2s',
          '3s 4s 5s 6s 7s 8s 9s Ts Js Qs Ks As 2p 3p',
          '4p 5p 6p 7p 8p 9p Tp Jp Qp Kp Ap 2r 3r 4r',
          '5r 6r 7r 8r 9r Tr Jr Qr Kr Ar Mah Dog Phx Dra',
        ],
      );
      expect(legalMoves(state, 0), contains(const CallTichu()));
      state = accept(state, 0, play('2s'));
      expect(reject(state, 0, const CallTichu()), RejectReason.tichuTooLate);
      expect(legalMoves(state, 0), isNot(contains(const CallTichu())));
      // The other seats have played no card and may still call, also when
      // they are not at turn.
      state = accept(state, 3, const CallTichu());
      expect(state.calls[3], TichuCall.tichu);
      expect(state.turn, 1);
      state = accept(state, 1, const CallTichu());
      state = accept(state, 1, play('3s'));
      expect(
        reject(state, 1, const CallTichu()),
        RejectReason.tichuAlreadyCalled,
      );
    });

    test('a call is legal before and after the exchange', () {
      var state = dealAll(newGame(const MatchSetup(seed: 1)));
      state = accept(state, 0, const CallTichu());
      expect(state.calls[0], TichuCall.tichu);
      expect(
        reject(state, 0, const CallTichu()),
        RejectReason.tichuAlreadyCalled,
      );
      state = exchangeAll(state);
      expect(state.phase, Phase.playing);
      state = accept(state, 1, const CallTichu());
      expect(state.calls, [
        TichuCall.tichu,
        TichuCall.tichu,
        TichuCall.none,
        TichuCall.none,
      ]);
    });

    // Official FAQ: no Tichu call at a moment when some players have passed
    // their cards and others have not.
    test('no call while some seats have given their cards and some not', () {
      var state = dealAll(newGame(const MatchSetup(seed: 1)));
      expect(legalMoves(state, 3), contains(const CallTichu()));
      state = accept(state, 0, fallbackMove(state, 0));
      for (var seat = 0; seat < seatCount; seat++) {
        expect(
          reject(state, seat, const CallTichu()),
          RejectReason.tichuDuringExchange,
        );
        expect(legalMoves(state, seat), isNot(contains(const CallTichu())));
        expect(
          legalMovesInView(viewFor(state, seat)),
          isNot(contains(const CallTichu())),
        );
      }
      for (var seat = 1; seat < seatCount; seat++) {
        state = accept(state, seat, fallbackMove(state, seat));
      }
      expect(state.phase, Phase.playing);
      expect(legalMoves(state, 3), contains(const CallTichu()));
      expect(accept(state, 3, const CallTichu()).calls[3], TichuCall.tichu);
    });

    test('a seat that called Grand Tichu cannot call Tichu', () {
      var state = newGame(const MatchSetup(seed: 1));
      state = accept(state, 0, const GrandTichuDecision(true));
      for (final seat in [1, 2, 3]) {
        state = accept(state, seat, const GrandTichuDecision(false));
      }
      expect(
        reject(state, 0, const CallTichu()),
        RejectReason.tichuAlreadyCalled,
      );
      expect(legalMoves(state, 0), isNot(contains(const CallTichu())));
    });

    test('a call is legal while a Dragon trick waits for its gift', () {
      var state = playing(
        hands: [
          'Dra 2j',
          '3s 4s 5s 6s 7s 8s 9s Ts Js Qs Ks As 2p 3p',
          '4p',
          '5r',
        ],
      );
      state = accept(state, 0, play('Dra'));
      for (final seat in [1, 2, 3]) {
        state = accept(state, seat, const Pass());
      }
      expect(state.phase, Phase.dragonGift);
      expect(legalMoves(state, 1), [const CallTichu()]);
      state = accept(state, 1, const CallTichu());
      expect(state.calls[1], TichuCall.tichu);
      expect(state.phase, Phase.dragonGift);
    });
  });

  group('E01-REQ-05 first lead', () {
    test('the Mah Jong moves to seat 2 in the exchange: seat 2 leads', () {
      var state = dealAll(newGame(const MatchSetup(seed: 1)));
      final holder = state.hands.indexWhere(
        (hand) => hand.contains(Card.mahJong),
      );
      // Put the Mah Jong in seat 0, whatever the seed deals.
      if (holder != 0) {
        final hands = [...state.hands];
        hands[0] = state.hands[holder];
        hands[holder] = state.hands[0];
        state = state.copyWith(hands: hands);
      }
      for (var seat = 0; seat < 4; seat++) {
        final others = [
          for (final card in state.hands[seat])
            if (card != Card.mahJong) card,
        ];
        state = accept(
          state,
          seat,
          seat == 0
              ? ExchangeCards([others[0], Card.mahJong, others[1]])
              : ExchangeCards(others.sublist(0, 3)),
        );
      }
      expect(state.phase, Phase.playing);
      expect(state.hands[2], contains(Card.mahJong));
      expect(state.turn, 2);
      expect(seatsToAct(state), [2]);
      expect(state.trick, isEmpty);
    });

    test('with no exchange of the Mah Jong its holder leads', () {
      final state = exchangeAll(dealAll(newGame(const MatchSetup(seed: 5))));
      expect(state.hands[state.turn!], contains(Card.mahJong));
    });
  });

  group('E01-REQ-07 tricks', () {
    test('play goes round, a seat that passed may play again', () {
      var state = playing(hands: ['2j 9j', '3j Kj', '4j 5j', '6j 7j Aj']);
      expect(reject(state, 0, const Pass()), RejectReason.cannotPassOnLead);
      expect(legalMoves(state, 0), isNot(contains(const Pass())));
      state = accept(state, 0, play('2j'));
      expect(state.turn, 1);
      state = accept(state, 1, const Pass());
      expect(state.passes, [1]);
      state = accept(state, 2, play('4j'));
      expect(state.passes, isEmpty);
      state = accept(state, 3, play('6j'));
      state = accept(state, 0, play('9j')); // seat 0 finishes
      expect(state.finishOrder, [0]);
      state = accept(state, 1, play('Kj')); // passed before, plays now
      state = accept(state, 2, const Pass());
      state = accept(state, 3, const Pass());
      // Play skips seat 0. Every seat with cards has passed: seat 1 wins.
      expect(state.trick, isEmpty);
      expect(state.won[1], unorderedEquals(cs('2j 4j 6j 9j Kj')));
      expect(state.turn, 1);
    });

    test('the next seat leads when the winner has finished', () {
      var state = playing(hands: ['Aj', '3j 4j', '5j 6j', '7j 8j']);
      state = accept(state, 0, play('Aj'));
      expect(state.finishOrder, [0]);
      for (final seat in [1, 2, 3]) {
        expect(state.turn, seat);
        state = accept(state, seat, const Pass());
      }
      expect(state.won[0], cs('Aj'));
      expect(state.turn, 1);
      expect(state.trick, isEmpty);
    });

    test('a move of a seat that is not at turn is rejected', () {
      final state = playing(
        hands: ['2j 9j', '3j Kj', '4j 5j', '6j 7j'],
        turn: 1,
        trick: [TrickPlay(0, combo('2s'))],
      );
      expect(reject(state, 2, play('4j')), RejectReason.notYourTurn);
      expect(reject(state, 2, const Pass()), RejectReason.notYourTurn);
      expect(reject(state, 1, play('4j')), RejectReason.cardNotInHand);
      expect(reject(state, 4, const Pass()), RejectReason.invalidSeat);
      expect(reject(state, -1, const Pass()), RejectReason.invalidSeat);
      expect(legalMoves(state, 4), isEmpty);
      expect(
        reject(playing(hands: ['2j', '3j', '4j', '5j']), 1, play('3j')),
        RejectReason.notYourTurn,
      );
    });
  });

  group('E01-REQ-08 bombs', () {
    test('a bomb out of turn is accepted; the next seat is at turn', () {
      var state = playing(
        hands: ['2j 9j', '3j Kj', '4j 5j', '8j 8s 8p 8r 7j'],
        turn: 1,
        trick: [TrickPlay(0, combo('Aj'))],
      );
      expect(seatsToAct(state), [1]);
      expect(legalMoves(state, 3), [play('8j 8s 8p 8r')]);
      expect(reject(state, 3, play('7j')), RejectReason.notYourTurn);
      expect(reject(state, 3, play('8j 8s')), RejectReason.notYourTurn);
      state = accept(state, 3, play('8j 8s 8p 8r'));
      expect(state.turn, 0);
      expect(state.trick.last.seat, 3);
      // Seats 0, 1 and 2 pass: the bomb wins the trick.
      for (final seat in [0, 1, 2]) {
        state = accept(state, seat, const Pass());
      }
      expect(state.won[3], unorderedEquals(cs('Aj 8j 8s 8p 8r')));
      expect(state.turn, 3);
    });

    test('no bomb out of turn while no trick is open', () {
      final state = playing(hands: ['2j', '8j 8s 8p 8r 7j', '4j', '5j']);
      expect(reject(state, 1, play('8j 8s 8p 8r')), RejectReason.notYourTurn);
      expect(legalMoves(state, 1), isEmpty);
    });

    test('a seat may lead a bomb', () {
      final state = playing(hands: ['8j 8s 8p 8r 7j', '2j', '4j', '5j']);
      final next = accept(state, 0, play('8j 8s 8p 8r'));
      expect(next.trick.single.combination.isBomb, isTrue);
    });

    test('a higher bomb beats a bomb, a lower bomb is too low', () {
      var state = playing(
        hands: ['2j 3s', '9j 9s 9p 9r 2s', '4j 5j', '8j 8s 8p 8r 7j'],
        turn: 1,
        trick: [TrickPlay(0, combo('Aj'))],
      );
      state = accept(state, 1, play('9j 9s 9p 9r'));
      expect(state.turn, 2);
      expect(reject(state, 3, play('8j 8s 8p 8r')), RejectReason.tooLow);
      expect(legalMoves(state, 3), isEmpty);

      var other = playing(
        hands: ['2j 3s', '9j 9s 9p 9r 2s', '4j 5j', '8j 8s 8p 8r 7j'],
        turn: 1,
        trick: [TrickPlay(0, combo('Aj'))],
      );
      other = accept(other, 3, play('8j 8s 8p 8r'));
      // Seat 1 is not at turn and bombs the bomb.
      expect(other.turn, 0);
      other = accept(other, 1, play('9j 9s 9p 9r'));
      expect(other.turn, 2);
    });

    test('a straight flush beats four of a kind', () {
      var state = playing(
        hands: ['2j 3s', '9j 9s 9p 9r 2s', '3r 4r 5r 6r 7r 8r', 'Ks'],
        turn: 1,
        trick: [TrickPlay(0, combo('Aj'))],
      );
      state = accept(state, 1, play('9j 9s 9p 9r'));
      expect(legalMoves(state, 2), [
        const Pass(),
        play('3r 4r 5r 6r 7r'),
        play('3r 4r 5r 6r 7r 8r'),
        play('4r 5r 6r 7r 8r'),
      ]);
      accept(state, 2, play('3r 4r 5r 6r 7r'));
    });

    test('a seat may bomb a trick that it is winning', () {
      var state = playing(
        hands: ['8j 8s 8p 8r 7j', '2j', '4j', '5j'],
        turn: 1,
        trick: [TrickPlay(0, combo('Aj'))],
      );
      state = accept(state, 0, play('8j 8s 8p 8r'));
      expect(state.turn, 1);
      expect(state.trick, hasLength(2));
    });

    test('a bomb beats the Dragon and keeps the trick', () {
      var state = playing(hands: ['Dra 2j', '3j', '8j 8s 8p 8r 7j', '5j']);
      state = accept(state, 0, play('Dra'));
      state = accept(state, 1, const Pass());
      state = accept(state, 2, play('8j 8s 8p 8r'));
      for (final seat in [3, 0, 1]) {
        state = accept(state, seat, const Pass());
      }
      expect(state.phase, Phase.playing);
      expect(state.won[2], contains(Card.dragon));
      expect(state.turn, 2);
    });

    test('a bomb as the last cards of a seat', () {
      var state = playing(
        hands: ['2j 9j', '3j Kj', '4j 5j', '8j 8s 8p 8r'],
        turn: 1,
        trick: [TrickPlay(0, combo('Aj'))],
      );
      state = accept(state, 3, play('8j 8s 8p 8r'));
      expect(state.finishOrder, [3]);
      for (final seat in [0, 1, 2]) {
        state = accept(state, seat, const Pass());
      }
      // The winner has finished: the next seat with cards leads.
      expect(state.won[3], hasLength(5));
      expect(state.turn, 0);
    });
  });

  group('E01-REQ-09 wish', () {
    test('a play with the Mah Jong may carry a wish', () {
      final state = playing(hands: ['Mah 2j 3j 4j 5j 9s', '8j', '4s', '5s']);
      expect(accept(state, 0, play('Mah', wish: 8)).wish, 8);
      expect(accept(state, 0, play('Mah')).wish, isNull);
      expect(accept(state, 0, play('Mah 2j 3j 4j 5j', wish: 14)).wish, 14);
      expect(reject(state, 0, play('9s', wish: 8)), RejectReason.invalidWish);
      expect(reject(state, 0, play('Mah', wish: 1)), RejectReason.invalidWish);
      expect(reject(state, 0, play('Mah', wish: 15)), RejectReason.invalidWish);
      final moves = legalMoves(state, 0);
      expect(moves.where((m) => m is PlayCards && m.wish == 8), [
        play('Mah', wish: 8),
        play('Mah 2j 3j 4j 5j', wish: 8),
      ]);
    });

    test('a seat that can play the wished 8 must play it', () {
      final state = playing(
        hands: ['2j', '8j 9j Ts', '4s', '5s'],
        turn: 1,
        trick: [TrickPlay(0, combo('5j'))],
        wish: 8,
      );
      expect(reject(state, 1, const Pass()), RejectReason.mustFulfilWish);
      expect(reject(state, 1, play('9j')), RejectReason.mustFulfilWish);
      expect(legalMoves(state, 1), [play('8j')]);
      expect(fallbackMove(state, 1), play('8j'));
      final next = accept(state, 1, play('8j'));
      expect(next.wish, isNull);
    });

    test('with no playable 8 the pass is accepted', () {
      // The 8 does not beat the 9.
      final tooLow = playing(
        hands: ['2j', '8j Ts', '4s', '5s'],
        turn: 1,
        trick: [TrickPlay(0, combo('9j'))],
        wish: 8,
      );
      expect(accept(tooLow, 1, const Pass()).wish, 8);
      expect(accept(tooLow, 1, play('Ts')).wish, 8);
      // The trick is a pair and the seat holds one 8.
      final wrongType = playing(
        hands: ['2j', '8j Ts Tp', '4s', '5s'],
        turn: 1,
        trick: [TrickPlay(0, combo('5j 5s'))],
        wish: 8,
      );
      accept(wrongType, 1, const Pass());
      accept(wrongType, 1, play('Ts Tp'));
      // The seat holds no 8.
      final none = playing(
        hands: ['2j', '9j Ts', '4s', '5s'],
        turn: 1,
        trick: [TrickPlay(0, combo('5j'))],
        wish: 8,
      );
      expect(accept(none, 1, const Pass()).wish, 8);
      expect(accept(none, 1, play('9j')).wish, 8);
    });

    test('the wish holds in any combination with the wished card', () {
      final state = playing(
        hands: ['2j', '8j 8s 9j 9s Ts', '4s', '5s'],
        turn: 1,
        trick: [TrickPlay(0, combo('5j 5s'))],
        wish: 8,
      );
      expect(reject(state, 1, play('9j 9s')), RejectReason.mustFulfilWish);
      expect(accept(state, 1, play('8j 8s')).wish, isNull);
    });

    test('edge case 1: the only play with the wished card is a bomb', () {
      final state = playing(
        hands: ['2j', '8j 8s 8p 8r Aj', '4s', '5s'],
        turn: 1,
        trick: [TrickPlay(0, combo('Kj'))],
        wish: 8,
      );
      expect(reject(state, 1, const Pass()), RejectReason.mustFulfilWish);
      expect(reject(state, 1, play('Aj')), RejectReason.mustFulfilWish);
      expect(legalMoves(state, 1), [play('8j 8s 8p 8r')]);
      expect(accept(state, 1, play('8j 8s 8p 8r')).wish, isNull);
    });

    test('edge case 2: the wish does not bind a seat out of turn', () {
      final state = playing(
        hands: ['2j', '3j', '8j 9j 9s 9p 9r', '5s'],
        turn: 1,
        trick: [TrickPlay(0, combo('5j'))],
        wish: 8,
      );
      // Seat 2 holds an 8 and is not at turn: its bomb needs no 8.
      final next = accept(state, 2, play('9j 9s 9p 9r'));
      expect(next.wish, 8);
      // A bomb out of turn that holds the wished rank ends the wish.
      final other = playing(
        hands: ['2j', '3j', '8j 8s 8p 8r 9j', '5s'],
        turn: 1,
        trick: [TrickPlay(0, combo('5j'))],
        wish: 8,
      );
      expect(accept(other, 2, play('8j 8s 8p 8r')).wish, isNull);
    });

    test('edge case 3: a seat that leads must lead the wished rank', () {
      final state = playing(hands: ['8j 8s 9j Dog', '3j', '4s', '5s'], wish: 8);
      expect(reject(state, 0, play('9j')), RejectReason.mustFulfilWish);
      // Edge case 4: the Dog cannot be played while the wish forces a card.
      expect(reject(state, 0, play('Dog')), RejectReason.mustFulfilWish);
      expect(
        legalMoves(state, 0),
        unorderedEquals([play('8j'), play('8s'), play('8j 8s')]),
      );
      accept(state, 0, play('8j 8s'));
      expect(fallbackMove(state, 0), play('8j'));
    });

    test('the Phoenix cannot fulfil a wish', () {
      final state = playing(
        hands: ['2j', 'Phx 9j', '4s', '5s'],
        turn: 1,
        trick: [TrickPlay(0, combo('5j'))],
        wish: 8,
      );
      expect(accept(state, 1, const Pass()).wish, 8);
      expect(accept(state, 1, play('Phx')).wish, 8);
      // A pair of the 8 and the Phoenix holds a real 8 and fulfils it.
      final pair = playing(
        hands: ['2j', 'Phx 8j', '4s', '5s'],
        turn: 1,
        trick: [TrickPlay(0, combo('5j 5s'))],
        wish: 8,
      );
      expect(reject(pair, 1, const Pass()), RejectReason.mustFulfilWish);
      expect(accept(pair, 1, play('8j Phx')).wish, isNull);
    });

    test('the wish stays open until a card of the rank is played', () {
      var state = playing(hands: ['Mah 2j', '3j 4j', '8s 5j', '9s 6j']);
      state = accept(state, 0, play('Mah', wish: 8));
      state = accept(state, 1, play('3j'));
      expect(state.wish, 8);
      expect(reject(state, 2, const Pass()), RejectReason.mustFulfilWish);
      state = accept(state, 2, play('8s'));
      expect(state.wish, isNull);
      accept(state, 3, const Pass());
    });
  });

  group('E01-REQ-10 Dog', () {
    test('the partner leads after the Dog', () {
      final state = playing(hands: ['Dog 2j', '3j', '4j', '5j']);
      final next = accept(state, 0, play('Dog'));
      expect(next.turn, 2);
      expect(next.trick, isEmpty);
      expect(next.passes, isEmpty);
      expect(next.phase, Phase.playing);
      expect(next.won[0], [Card.dog]);
      // No trick is open, so no seat can bomb the Dog.
      expect(reject(next, 3, play('5j')), RejectReason.notYourTurn);
    });

    test('the next seat with cards leads when the partner has finished', () {
      final state = playing(
        hands: ['Dog 2j', '3j', '', '5j'],
        finishOrder: [2],
      );
      expect(accept(state, 0, play('Dog')).turn, 3);
      // Seat 3 has finished too: the lead comes back to seat 0, which still
      // holds a card.
      final two = playing(hands: ['Dog 2j', '3j', '', ''], finishOrder: [2, 3]);
      expect(accept(two, 0, play('Dog')).turn, 0);
    });

    test('the Dog as the last card of a seat', () {
      final state = playing(hands: ['Dog', '3j', '4j', '5j']);
      final next = accept(state, 0, play('Dog'));
      expect(next.finishOrder, [0]);
      expect(next.turn, 2);
    });

    test('the Dog on a trick is rejected', () {
      final state = playing(
        hands: ['2j', 'Dog 3j', '4j', '5j'],
        turn: 1,
        trick: [TrickPlay(0, combo('Mah'))],
      );
      expect(reject(state, 1, play('Dog')), RejectReason.dogOnlyAsLead);
      expect(legalMoves(state, 1), [const Pass(), play('3j')]);
    });

    test('the Dog in a combination is rejected', () {
      final state = playing(hands: ['Dog Phx 2j', '3j', '4j', '5j']);
      expect(
        reject(state, 0, play('Dog Phx')),
        RejectReason.invalidCombination,
      );
    });
  });

  group('E01-REQ-12 Dragon trick', () {
    GameState dragonWins() {
      var state = playing(hands: ['Dra 2j', '3j', '4j', '5j']);
      state = accept(state, 0, play('Dra'));
      for (final seat in [1, 2, 3]) {
        state = accept(state, seat, const Pass());
      }
      return state;
    }

    test('the winner names a seat of the other team', () {
      final state = dragonWins();
      expect(state.phase, Phase.dragonGift);
      expect(state.turn, 0);
      expect(seatsToAct(state), [0]);
      expect(legalMoves(state, 0), [
        const GiveDragonTrick(1),
        const GiveDragonTrick(3),
      ]);
      expect(
        reject(state, 0, const GiveDragonTrick(2)),
        RejectReason.invalidGiftTarget,
      );
      expect(
        reject(state, 0, const GiveDragonTrick(0)),
        RejectReason.invalidGiftTarget,
      );
      expect(
        reject(state, 0, const GiveDragonTrick(4)),
        RejectReason.invalidGiftTarget,
      );
      expect(
        reject(state, 1, const GiveDragonTrick(0)),
        RejectReason.notYourTurn,
      );
      expect(reject(state, 0, play('2j')), RejectReason.wrongPhase);
      expect(reject(state, 1, const Pass()), RejectReason.wrongPhase);
      expect(fallbackMove(state, 0), const GiveDragonTrick(1));

      final next = accept(state, 0, const GiveDragonTrick(3));
      expect(next.won[3], [Card.dragon]);
      expect(next.won[0], isEmpty);
      expect(next.trick, isEmpty);
      expect(next.phase, Phase.playing);
      expect(next.turn, 0);
    });

    test('the whole trick goes to the named seat', () {
      var state = playing(hands: ['Dra 2j', '3j 6j', '4j', 'Kj 5j']);
      state = accept(state, 0, play('2j'));
      state = accept(state, 1, play('3j'));
      state = accept(state, 2, const Pass());
      state = accept(state, 3, play('Kj'));
      state = accept(state, 0, play('Dra')); // seat 0 finishes
      for (final seat in [1, 2, 3]) {
        state = accept(state, seat, const Pass());
      }
      expect(state.phase, Phase.dragonGift);
      state = accept(state, 0, const GiveDragonTrick(1));
      expect(state.won[1], unorderedEquals(cs('2j 3j Kj Dra')));
      // The winner has finished: the next seat with cards leads.
      expect(state.turn, 1);
    });

    test('a gift in another phase is rejected', () {
      final state = playing(hands: ['Dra 2j', '3j', '4j', '5j']);
      expect(
        reject(state, 0, const GiveDragonTrick(1)),
        RejectReason.wrongPhase,
      );
    });
  });

  group('E01-REQ-13 round end', () {
    test('the round ends when the third seat finishes', () {
      var state = playing(
        hands: ['', '', '4j', '5j 6j'],
        turn: 2,
        finishOrder: [0, 1],
        won: ['Kj', 'Ks', '', ''],
      );
      state = accept(state, 2, play('4j'));
      expect(state.phase, Phase.roundEnd);
      expect(state.finishOrder, [0, 1, 2]);
      expect(state.result, isNotNull);
      expect(state.result!.doubleVictory, isFalse);
      expect(state.turn, isNull);
      // The open trick goes to the seat that played last in it.
      expect(state.won[2], cs('4j'));
      expect(state.trick, isEmpty);
      // Ticket 1.2: after the score each seat can only start the next round.
      expect(seatsToAct(state), [0, 1, 2, 3]);
      for (var seat = 0; seat < 4; seat++) {
        expect(legalMoves(state, seat), [const StartNextRound()]);
      }
      expect(reject(state, 3, play('5j')), RejectReason.wrongPhase);
      expect(reject(state, 3, const Pass()), RejectReason.wrongPhase);
      expect(reject(state, 3, const CallTichu()), RejectReason.wrongPhase);
      expect(fallbackMove(state, 3), const StartNextRound());
    });

    test('the round ends when a team finishes first and second', () {
      var state = playing(
        hands: ['', '3j 4j', '5j', '6j 7j'],
        turn: 1,
        finishOrder: [0],
      );
      state = accept(state, 1, play('3j'));
      expect(state.phase, Phase.playing);
      state = accept(state, 2, play('5j'));
      expect(state.phase, Phase.roundEnd);
      expect(state.finishOrder, [0, 2]);
      expect(state.result!.doubleVictory, isTrue);
      expect(state.trick, isEmpty);
    });

    test('first and second of different teams: the round goes on', () {
      var state = playing(
        hands: ['', '3j', '5j 8j', '6j 7j'],
        turn: 1,
        finishOrder: [0],
      );
      state = accept(state, 1, play('3j'));
      expect(state.phase, Phase.playing);
      expect(state.finishOrder, [0, 1]);
      expect(state.turn, 2);
    });

    test('edge case 6: a last trick with the Dragon is given away first', () {
      var state = playing(
        hands: ['', '', 'Dra', '5j 6j'],
        turn: 2,
        finishOrder: [0, 1],
      );
      state = accept(state, 2, play('Dra'));
      expect(state.phase, Phase.dragonGift);
      expect(state.turn, 2);
      expect(state.result, isNull);
      expect(
        reject(state, 2, const GiveDragonTrick(0)),
        RejectReason.invalidGiftTarget,
      );
      state = accept(state, 2, const GiveDragonTrick(1));
      expect(state.phase, Phase.roundEnd);
      expect(state.won[1], [Card.dragon]);
      // Seat 1 keeps the 25 points of the Dragon. The 5 points in the hand of
      // the last seat go to the other team.
      expect(state.result!.cardPoints, [5, 25]);
    });

    test('a double victory with the Dragon needs no gift', () {
      var state = playing(
        hands: ['', '3j 4j', 'Dra', '6j 7j'],
        turn: 2,
        finishOrder: [0],
        trick: [TrickPlay(1, combo('Aj'))],
      );
      state = accept(state, 2, play('Dra'));
      expect(state.phase, Phase.roundEnd);
      expect(state.result!.doubleVictory, isTrue);
      expect(state.result!.cardPoints, [200, 0]);
    });
  });

  group('E01-REQ-14 score', () {
    // All 56 cards are in the position, so the card points sum to 100.
    //
    // Won tricks before the last trick:
    //   seat 0: Dragon 25 + King 10                    = 35
    //   seat 1: 3 Tens 30 + Five 5 (+ cards of 0)      = 35
    //   seat 2: Phoenix -25 + King 10                  = -15
    //   seat 3: 2 Fives 10 + Ten 10                    = 20
    // Last trick: 3j, 4j, Kr. Seat 2 wins it: -15 + 10 = -5.
    // Seat 3 is last with Ks and 5s in its hand        = 15.
    //
    // Seat 0 finishes first. Team 0 gets: seat 0 35, seat 2 -5, the won
    // tricks of seat 3 20 (to the first seat) and the hand of seat 3 15
    // (to the other team) = 65. Team 1 gets: seat 1 35.
    GameState normalEnd(List<TichuCall> calls) {
      const used = '3j 4j Kr Ks 5s Dra Kj Tj Ts Tp 5r Phx Kp 5j 5p Tr';
      final rest = fullDeck().where((card) => !cs(used).contains(card));
      expect(pointsOf(rest), 0);
      var state = playing(
        hands: ['3j', '4j', 'Kr', 'Ks 5s'],
        won: ['Dra Kj', 'Tj Ts Tp 5r ${rest.join(' ')}', 'Phx Kp', '5j 5p Tr'],
        calls: calls,
      );
      expect(allCards(state).toSet(), hasLength(56));
      state = accept(state, 0, play('3j'));
      state = accept(state, 1, play('4j'));
      state = accept(state, 2, play('Kr'));
      expect(state.phase, Phase.roundEnd);
      expect(state.finishOrder, [0, 1, 2]);
      return state;
    }

    test('normal end: the card points sum to 100', () {
      final state = normalEnd(_noCalls);
      final result = state.result!;
      expect(result.doubleVictory, isFalse);
      expect(result.cardPoints, [65, 35]);
      expect(result.cardPoints[0] + result.cardPoints[1], 100);
      expect(result.callPoints, [0, 0]);
      expect(result.score, [65, 35]);
      expect(state.totals, [65, 35]);
    });

    test('normal end with a Tichu that succeeds', () {
      final state = normalEnd(const [
        TichuCall.tichu,
        TichuCall.none,
        TichuCall.none,
        TichuCall.none,
      ]);
      expect(state.result!.cardPoints, [65, 35]);
      expect(state.result!.callPoints, [100, 0]);
      expect(state.totals, [165, 35]);
    });

    test('failed Grand Tichu: minus 200', () {
      final state = normalEnd(const [
        TichuCall.none,
        TichuCall.none,
        TichuCall.none,
        TichuCall.grandTichu,
      ]);
      expect(state.result!.cardPoints, [65, 35]);
      expect(state.result!.callPoints, [0, -200]);
      expect(state.result!.score, [65, -165]);
      expect(state.totals, [65, -165]);
    });

    test('calls of both seats of a team add up', () {
      final state = normalEnd(const [
        TichuCall.grandTichu, // seat 0 finishes first: +200
        TichuCall.tichu, // -100
        TichuCall.tichu, // partner of the first seat, not first: -100
        TichuCall.grandTichu, // -200
      ]);
      expect(state.result!.callPoints, [100, -300]);
      expect(state.result!.score, [165, -265]);
    });

    test('the score is added to the totals of the match', () {
      var state = playing(
        hands: ['', '', '4j', 'Kj 6j'],
        turn: 2,
        finishOrder: [0, 1],
        won: ['Ks', 'Tj', '5j', 'Kp'],
      ).copyWith(totals: const [300, -50]);
      state = accept(state, 2, play('4j'));
      // Team 0: Ks 10 + 5j 5 + Kp 10 (tricks of the last seat, to seat 0)
      // + Kj 10 (hand of the last seat). Team 1: Tj 10.
      expect(state.result!.cardPoints, [35, 10]);
      expect(state.totals, [335, -40]);
    });

    test('double victory: 200 to 0, and no card points count', () {
      var state = playing(
        hands: ['3j', '5j Kj', '4j', '6j'],
        won: ['', 'Dra Ks Kp', '', 'Tj'],
      );
      state = accept(state, 0, play('3j'));
      state = accept(state, 1, const Pass());
      state = accept(state, 2, play('4j'));
      expect(state.phase, Phase.roundEnd);
      expect(state.result!.doubleVictory, isTrue);
      expect(state.result!.cardPoints, [200, 0]);
      expect(state.result!.score, [200, 0]);
      expect(state.totals, [200, 0]);
    });

    test('double victory: the calls count in addition', () {
      var state = playing(
        hands: ['3j', '5j Kj', '4j', '6j'],
        calls: const [
          TichuCall.tichu, // first: +100
          TichuCall.grandTichu, // -200
          TichuCall.tichu, // second, not first: -100
          TichuCall.none,
        ],
      );
      state = accept(state, 0, play('3j'));
      state = accept(state, 1, const Pass());
      state = accept(state, 2, play('4j'));
      expect(state.result!.cardPoints, [200, 0]);
      expect(state.result!.callPoints, [0, -200]);
      expect(state.totals, [200, -200]);
    });
  });

  group('fallback move', () {
    test('declines Grand Tichu', () {
      final state = newGame(const MatchSetup(seed: 1));
      expect(fallbackMove(state, 0), const GrandTichuDecision(false));
    });

    test('gives the 3 weakest cards', () {
      final state = GameState(
        setup: const MatchSetup(seed: 0),
        phase: Phase.exchange,
        hands: [
          cs('Dra Phx Aj Kj Qj Jj Tj 9j 8j 7j 3s 2j Mah Dog'),
          cs('2s 3j 4j 5j 6j 7s 8s 9s Ts Js Qs Ks As 2p'),
          cs('3p 4p 5p 6p 7p 8p 9p Tp Jp Qp Kp Ap 2r 3r'),
          cs('4r 5r 6r 7r 8r 9r Tr Jr Qr Kr Ar 4s 5s 6s'),
        ],
      );
      expect(fallbackMove(state, 0), ExchangeCards(cs('Dog Mah 2j')));
      expect(fallbackMove(state, 1), ExchangeCards(cs('2s 2p 3j')));
      final next = accept(state, 0, fallbackMove(state, 0));
      expect(() => fallbackMove(next, 0), throwsArgumentError);
    });

    test('passes when a pass is legal', () {
      final state = playing(
        hands: ['2j', '9j Ts', '4s', '5s'],
        turn: 1,
        trick: [TrickPlay(0, combo('5j'))],
      );
      expect(fallbackMove(state, 1), const Pass());
      expect(() => fallbackMove(state, 2), throwsArgumentError);
    });

    test('leads the play with the fewest cards and the lowest rank', () {
      final state = playing(hands: ['9j 9s 3p 3r Mah', '2j', '4s', '5s']);
      expect(fallbackMove(state, 0), play('Mah'));
      final noMahJong = playing(hands: ['9j 9s 3r 3p', '2j', '4s', '5s']);
      expect(fallbackMove(noMahJong, 0), play('3p'));
    });
  });

  test('apply never changes the state that it gets', () {
    var state = newGame(const MatchSetup(seed: 3));
    final states = <GameState>[state];
    final texts = <String>[state.toString()];
    while (state.phase != Phase.roundEnd) {
      final seat = seatsToAct(state).first;
      state = accept(state, seat, fallbackMove(state, seat));
      states.add(state);
      texts.add(state.toString());
    }
    for (var i = 0; i < states.length; i++) {
      expect(states[i].toString(), texts[i]);
    }
    // The lists of a state from the engine cannot be changed.
    expect(() => state.hands[0].add(Card.dog), throwsUnsupportedError);
    expect(() => state.hands.add([]), throwsUnsupportedError);
    expect(() => state.won[0].add(Card.dog), throwsUnsupportedError);
    expect(() => state.totals[0] = 1, throwsUnsupportedError);
    expect(() => state.finishOrder.add(1), throwsUnsupportedError);
    expect(() => state.calls[0] = TichuCall.tichu, throwsUnsupportedError);
    expect(() => state.result!.cardPoints[0] = 1, throwsUnsupportedError);
  });
}

const _goldenDeal = [
  '2s 2r 3j 3r 5j 5s 7p 8j 9p Tj Jr Qp Qr As',
  '3s 3p 4j 4s 6j 6r 7s 9j 9s Tp Tr Jj Kr Dog',
  '2p 5p 5r 6s 7j 8s 8p Ts Qs Ks Kp Aj Mah Phx',
  '2j 4p 4r 6p 7r 8r 9r Js Jp Qj Kj Ap Ar Dra',
];

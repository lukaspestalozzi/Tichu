import 'package:test/test.dart';
import 'package:tichu_engine/tichu_engine.dart';

import 'helpers.dart';

void main() {
  // The property test over 1,000 random rounds is in
  // `random_rounds_test.dart`.
  group('E01-REQ-41 finished tricks', () {
    test('a trick: the plays in order and the seat that took it', () {
      var state = playing(hands: ['2j 9j', '3j Kj', '4j 5j', '6j 7j Aj']);
      expect(state.tricks, isEmpty);
      state = accept(state, 0, play('2j'));
      state = accept(state, 1, const Pass());
      state = accept(state, 2, play('4j'));
      state = accept(state, 3, play('6j'));
      state = accept(state, 0, play('9j'));
      state = accept(state, 1, play('Kj'));
      state = accept(state, 2, const Pass());
      // The trick is open: no finished trick yet.
      expect(state.tricks, isEmpty);
      state = accept(state, 3, const Pass());
      expect(state.trick, isEmpty);
      expect(state.tricks, [
        FinishedTrick(
          plays: [
            TrickPlay(0, combo('2j')),
            TrickPlay(2, combo('4j')),
            TrickPlay(3, combo('6j')),
            TrickPlay(0, combo('9j')),
            TrickPlay(1, combo('Kj')),
          ],
          takenBy: 1,
        ),
      ]);
      final trick = state.tricks.single;
      expect(trick.wonBy, 1);
      expect(trick.cards, cs('2j 4j 6j 9j Kj'));
      expect(trick.cards, state.won[1]);
    });

    test('a second trick is added after the first', () {
      var state = playing(hands: ['2j 9j', '3j Kj', '4j 5j', '6j 7j']);
      state = accept(state, 0, play('9j'));
      state = accept(state, 1, play('Kj'));
      state = accept(state, 2, const Pass());
      state = accept(state, 3, const Pass());
      state = accept(state, 0, const Pass());
      expect(state.tricks, hasLength(1));
      final first = state.tricks.single;
      state = accept(state, 1, play('3j')); // seat 1 finishes
      state = accept(state, 2, play('4j'));
      state = accept(state, 3, play('7j'));
      state = accept(state, 0, const Pass());
      state = accept(state, 2, const Pass());
      expect(state.tricks, hasLength(2));
      expect(state.tricks.first, first);
      expect(state.tricks.last.plays.map((play) => play.seat), [1, 2, 3]);
      expect(state.tricks.last.takenBy, 3);
      expect(state.tricks.last.wonBy, 3);
      expect(state.won[1], first.cards);
      expect(state.won[3], state.tricks.last.cards);
    });

    test('a led Dog is a finished trick of one play', () {
      final state = playing(hands: ['Dog 2j', '3j', '4j', '5j']);
      final next = accept(state, 0, play('Dog'));
      expect(next.trick, isEmpty);
      expect(next.tricks, [
        FinishedTrick(plays: [TrickPlay(0, combo('Dog'))], takenBy: 0),
      ]);
      expect(next.tricks.single.wonBy, 0);
      expect(next.tricks.single.cards, [Card.dog]);
      expect(next.won[0], [Card.dog]);
    });

    test('a Dragon trick names the seat that won it and the seat that got '
        'it', () {
      var state = playing(hands: ['Dra 2j', '3j 6j', '4j', 'Kj 5j']);
      state = accept(state, 0, play('2j'));
      state = accept(state, 1, play('3j'));
      state = accept(state, 2, const Pass());
      state = accept(state, 3, play('Kj'));
      state = accept(state, 0, play('Dra'));
      for (final seat in [1, 2, 3]) {
        state = accept(state, seat, const Pass());
      }
      // The trick waits for its gift: it is not finished yet.
      expect(state.phase, Phase.dragonGift);
      expect(state.tricks, isEmpty);
      expect(state.trick, hasLength(4));
      state = accept(state, 0, const GiveDragonTrick(1));
      final trick = state.tricks.single;
      expect(trick.wonBy, 0);
      expect(trick.takenBy, 1);
      expect(trick.plays.map((play) => play.seat), [0, 1, 3, 0]);
      expect(trick.cards, cs('2j 3j Kj Dra'));
      expect(state.won[1], trick.cards);
      expect(state.won[0], isEmpty);
    });

    test('the play that ends a round is the last play of the last trick', () {
      var state = playing(
        hands: ['', '', '4j', '5j 6j'],
        turn: 2,
        finishOrder: [0, 1],
        won: ['Kj', 'Ks', '', ''],
      );
      state = accept(state, 2, play('4j'));
      expect(state.phase, Phase.roundEnd);
      expect(state.tricks.single.plays, [TrickPlay(2, combo('4j'))]);
      expect(state.tricks.single.takenBy, 2);

      // A double victory with the Dragon: no gift, the winner takes it.
      var double = playing(
        hands: ['', '3j 4j', 'Dra', '6j 7j'],
        turn: 2,
        finishOrder: [0],
        trick: [TrickPlay(1, combo('Aj'))],
      );
      double = accept(double, 2, play('Dra'));
      expect(double.phase, Phase.roundEnd);
      expect(double.tricks.single.plays.map((play) => play.seat), [1, 2]);
      expect(double.tricks.single.takenBy, 2);
      expect(double.tricks.single.wonBy, 2);

      // A last trick with the Dragon goes to the named seat.
      var gift = playing(
        hands: ['', '', 'Dra', '5j 6j'],
        turn: 2,
        finishOrder: [0, 1],
      );
      gift = accept(gift, 2, play('Dra'));
      expect(gift.tricks, isEmpty);
      gift = accept(gift, 2, const GiveDragonTrick(1));
      expect(gift.phase, Phase.roundEnd);
      expect(gift.tricks.single.wonBy, 2);
      expect(gift.tricks.single.takenBy, 1);
    });

    test('a Phoenix single keeps the rank that it had in the trick', () {
      var state = playing(hands: ['Kj 2j', 'Phx 3j', '4j 5j', '6j 7j']);
      state = accept(state, 0, play('Kj'));
      state = accept(state, 1, play('Phx'));
      for (final seat in [2, 3, 0]) {
        state = accept(state, seat, const Pass());
      }
      final plays = state.tricks.single.plays;
      expect(plays.last.combination.isPhoenixSingle, isTrue);
      // King 13: the Phoenix counts as 13.5.
      expect(plays.last.combination.rank2, 27);
    });

    test('every seat view holds the finished tricks, also of a bot seat '
        '(INV-2), and no other hand card', () {
      var state = exchangeAll(dealAll(newGame(const MatchSetup(seed: 4))));
      while (state.tricks.length < 3) {
        final seat = seatsToAct(state).single;
        final plays = legalMoves(state, seat).whereType<PlayCards>().toList();
        state = accept(
          state,
          seat,
          plays.isEmpty ? fallbackMove(state, seat) : plays.first,
        );
      }
      for (var seat = 0; seat < seatCount; seat++) {
        final view = viewFor(state, seat);
        expect(view.tricks, state.tricks);
        final shown = {for (final trick in view.tricks) ...trick.cards};
        for (var other = 0; other < seatCount; other++) {
          expect(
            shown.intersection(state.hands[other].toSet()),
            isEmpty,
            reason: 'view of seat $seat, hand of seat $other',
          );
        }
      }
      // The list is part of the value of a view.
      final without = viewFor(state.copyWith(tricks: const []), 0);
      expect(without, isNot(viewFor(state, 0)));
    });

    test('the list and its tricks cannot be changed', () {
      var state = playing(hands: ['Dog 2j', '3j', '4j', '5j']);
      state = accept(state, 0, play('Dog'));
      expect(
        () => state.tricks.add(state.tricks.first),
        throwsUnsupportedError,
      );
      expect(() => state.tricks.first.plays.clear(), throwsUnsupportedError);
    });

    test('a finished trick is a value', () {
      final a = FinishedTrick(plays: [TrickPlay(0, combo('Kj'))], takenBy: 0);
      final b = FinishedTrick(plays: [TrickPlay(0, combo('Kj'))], takenBy: 0);
      expect(a, b);
      expect(a.hashCode, b.hashCode);
      expect(
        a,
        isNot(FinishedTrick(plays: [TrickPlay(0, combo('Kj'))], takenBy: 1)),
      );
      expect(
        a,
        isNot(FinishedTrick(plays: [TrickPlay(1, combo('Kj'))], takenBy: 0)),
      );
      expect('$a', contains('taken by seat 0'));
      // Two game states that differ in their finished tricks only.
      final state = playing(hands: ['2j', '3j', '4j', '5j']);
      final withTrick = state.copyWith(tricks: [a]);
      expect(withTrick, isNot(state));
      expect(withTrick, state.copyWith(tricks: [b]));
      expect(withTrick.hashCode, state.copyWith(tricks: [b]).hashCode);
      expect(withTrick.copyWith().tricks, [a]);
      expect('$withTrick', contains('tricks: [FinishedTrick('));
    });
  });
}

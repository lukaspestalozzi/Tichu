import 'package:test/test.dart';
import 'package:tichu_engine/tichu_engine.dart';

import 'helpers.dart';

void main() {
  group('E01-REQ-06 combinations', () {
    // Cards, type, rank, and the rank of the Phoenix where the set holds it.
    final valid = <(String, CombinationType, num, int?)>[
      ('7j', CombinationType.single, 7, null),
      ('Mah', CombinationType.single, 1, null),
      ('Dra', CombinationType.single, 15, null),
      ('Phx', CombinationType.single, 1.5, null),
      ('Dog', CombinationType.dog, 0, null),
      ('9j 9s', CombinationType.pair, 9, null),
      ('9j Phx', CombinationType.pair, 9, 9),
      ('Aj Phx', CombinationType.pair, 14, 14),
      ('4j 4s 4p', CombinationType.triple, 4, null),
      ('4j 4s Phx', CombinationType.triple, 4, 4),
      ('4j 4s 4p Kj Ks', CombinationType.fullHouse, 4, null),
      ('4j 4s Kp Kj Ks', CombinationType.fullHouse, 13, null),
      ('4j 4s 4p Kj Phx', CombinationType.fullHouse, 4, 13),
      ('4j Kp Kj Ks Phx', CombinationType.fullHouse, 13, 4),
      ('2j 3s 4p 5j 6s', CombinationType.straight, 6, null),
      ('Mah 2j 3s 4p 5j', CombinationType.straight, 5, null),
      ('Tj Js Qp Kj As', CombinationType.straight, 14, null),
      (
        'Mah 2j 3s 4p 5j 6j 7j 8j 9j Tj Jj Qj Kj Aj',
        CombinationType.straight,
        14,
        null,
      ),
      ('2j 3s Phx 5j 6s', CombinationType.straight, 6, 4),
      ('2j 3s 4p 5j Phx', CombinationType.straight, 6, 6),
      ('Mah 2j 3s 4p Phx', CombinationType.straight, 5, 5),
      ('Mah Phx 3s 4p 5j', CombinationType.straight, 5, 2),
      ('Js Qp Kj As Phx', CombinationType.straight, 14, 10),
      ('2j 3j 4j 5j Phx', CombinationType.straight, 6, 6),
      ('5j 5s 6j 6s', CombinationType.pairSequence, 6, null),
      ('5j 5s 6j 6s 7p 7r', CombinationType.pairSequence, 7, null),
      ('5j 5s 6j Phx', CombinationType.pairSequence, 6, 6),
      ('5j Phx 6j 6s 7p 7r', CombinationType.pairSequence, 7, 5),
      ('Kj Ks Aj Phx', CombinationType.pairSequence, 14, 14),
      ('8j 8s 8p 8r', CombinationType.fourOfAKind, 8, null),
      ('2j 3j 4j 5j 6j', CombinationType.straightFlush, 6, null),
      ('9r Tr Jr Qr Kr Ar', CombinationType.straightFlush, 14, null),
    ];

    for (final (text, type, rank, phoenixRank) in valid) {
      test('$text is a ${type.name} of rank $rank', () {
        final combination = classify(cs(text));
        expect(combination, isNotNull);
        expect(combination!.type, type);
        expect(combination.rank2, rank * 2);
        expect(combination.phoenixRank, phoenixRank);
        expect(combination.length, cs(text).length);
        expect(combination.needsPhoenixAs, isFalse);
        expect(
          combination.isBomb,
          type == CombinationType.fourOfAKind ||
              type == CombinationType.straightFlush,
        );
      });

      test('$text is accepted as a lead', () {
        final state = playing(hands: ['$text Ts Tp', '2r', '3r', '4r']);
        final next = accept(state, 0, play(text));
        if (type == CombinationType.dog) {
          expect(next.trick, isEmpty);
          expect(next.won[0], cs(text));
        } else {
          expect(next.trick.single.combination, classify(cs(text)));
          expect(next.trick.single.seat, 0);
        }
        expect(next.hands[0], cs('Ts Tp'));
        expect(legalMoves(state, 0), contains(play(text)));
      });
    }

    // Official FAQ: the player names the value of a Phoenix in an ambiguous
    // position. With no value named, the higher reading counts.
    test('a full house of two pairs and the Phoenix has two readings', () {
      const text = '4j 4s Kj Ks Phx';
      final high = classify(cs(text))!;
      expect(high.type, CombinationType.fullHouse);
      expect(high.rank2, 26);
      expect(high.phoenixRank, 13);
      expect(high.needsPhoenixAs, isFalse);
      expect(high.phoenixAs, isNull);
      final low = classify(cs(text), phoenixAs: 4)!;
      expect(low.type, CombinationType.fullHouse);
      expect(low.rank2, 8);
      expect(low.phoenixRank, 4);
      expect(low.needsPhoenixAs, isTrue);
      expect(low.phoenixAs, 4);
      // The higher reading has one form only: no phoenixAs.
      expect(classify(cs(text), phoenixAs: 13), isNull);
      expect(classify(cs(text), phoenixAs: 5), isNull);

      final state = playing(hands: ['$text Aj', '2r', '3r', '4r']);
      expect(accept(state, 0, play(text)).trick.single.combination, high);
      expect(
        accept(state, 0, play(text, phoenixAs: 4)).trick.single.combination,
        low,
      );
      expect(
        reject(state, 0, play(text, phoenixAs: 13)),
        RejectReason.invalidCombination,
      );
    });

    test('a straight with the Phoenix at an end has two readings', () {
      const text = '5j 6s 7p 8j Phx';
      final high = classify(cs(text))!;
      expect(high.type, CombinationType.straight);
      expect(high.rank2, 18);
      expect(high.phoenixRank, 9);
      expect(high.needsPhoenixAs, isFalse);
      final low = classify(cs(text), phoenixAs: 4)!;
      expect(low.type, CombinationType.straight);
      expect(low.rank2, 16);
      expect(low.phoenixRank, 4);
      expect(low.needsPhoenixAs, isTrue);
      expect(low.length, 5);
      expect(classify(cs(text), phoenixAs: 9), isNull);
      expect(classify(cs(text), phoenixAs: 3), isNull);

      final state = playing(hands: ['$text Aj', '2r', '3r', '4r']);
      expect(accept(state, 0, play(text)).trick.single.combination, high);
      expect(
        accept(state, 0, play(text, phoenixAs: 4)).trick.single.combination,
        low,
      );
      expect(legalMoves(state, 0), contains(play(text, phoenixAs: 4)));
    });

    test('the lower reading of a straight beats a lower straight only', () {
      final state = playing(
        hands: ['4j 5s 6p 7j 8s Aj', '5j 6s 7p 8j Phx Ks', '3r', '4r'],
      );
      final onEight = accept(state, 0, play('4j 5s 6p 7j 8s'));
      // 4 to 8 with the Phoenix as the 4 does not beat 4 to 8.
      expect(
        reject(onEight, 1, play('5j 6s 7p 8j Phx', phoenixAs: 4)),
        RejectReason.tooLow,
      );
      accept(onEight, 1, play('5j 6s 7p 8j Phx'));
    });

    test('a straight with one place for the Phoenix has one reading', () {
      // Under the 2 is no rank for the Phoenix; the Mah Jong is no rank
      // for it either.
      expect(classify(cs('2j 3s 4p 5j Phx'), phoenixAs: 1), isNull);
      expect(classify(cs('Mah 2j 3s 4p Phx'), phoenixAs: 0), isNull);
      // Over the Ace is no rank: the Phoenix is the bottom card, and that
      // reading needs no phoenixAs.
      expect(classify(cs('Js Qp Kj As Phx'))!.phoenixRank, 10);
      expect(classify(cs('Js Qp Kj As Phx'), phoenixAs: 10), isNull);
      // A gap is the one place.
      expect(classify(cs('2j 3s Phx 5j 6s'), phoenixAs: 4), isNull);
    });

    test('phoenixAs is rejected where the cards have one reading', () {
      expect(classify(cs('9j Phx'), phoenixAs: 9), isNull);
      expect(classify(cs('2j 3s 4p 5j Phx'), phoenixAs: 6), isNull);
      expect(classify(cs('4j 4s 4p Kj Phx'), phoenixAs: 13), isNull);
      expect(classify(cs('5j 5s 6j Phx'), phoenixAs: 6), isNull);
      expect(classify(cs('9j 9s'), phoenixAs: 9), isNull);
      expect(classify(cs('Phx'), phoenixAs: 9), isNull);
    });

    test('four of a kind and the Phoenix form no full house', () {
      expect(classify(cs('3j 3s 3p 3r Phx')), isNull);
      expect(classify(cs('3j 3s 3p 3r Phx'), phoenixAs: 3), isNull);
    });

    final invalid = <String>[
      '',
      '7j 8j',
      '7j 7j',
      'Mah Phx',
      'Dog Phx',
      'Dra Phx',
      'Dog Dra',
      'Mah Mah',
      '7j 7s 8p',
      '7j 7s 7p 8j',
      '7j 7s 8p 8j 9j',
      '7j 7s 9p 9j', // pairs that are not neighbours
      '7j 7s 7p 8j 8s 8p', // two triples
      '2j 3s 4p 5j', // straight of 4
      '2j 3s 4p 5j 7s', // gap
      '2j 3s 5j 6s Phx 8j', // two gaps
      'Jj Qs Kp Aj 2s', // round the corner
      'Qj Ks Ap Mah 2s',
      '2j 3s 4p 5j 6s Dog',
      'Tj Js Qp Ks Dra',
      'Tj Js Qp Ks As Dra',
      'Mah 2j 2s 3j 3s', // no pair sequence from the Mah Jong
      'Mah Mah 2j 2s',
      '2j 3s 4p 5j 6s 7j 8j 9j Tj Jj Qj Kj Aj Phx', // Phoenix as 1 or 15
      '7j 7s 7p 7r 8j', // four and one
      '7j 7s 7p 7r Phx', // no five of a kind
      '7j 7s 7p Phx', // E01-REQ-11: the Phoenix makes no bomb
      '5j 5s 6j 6s 7p',
      '5j Phx 6j 7s 7p 7r',
    ];

    for (final text in invalid) {
      test('"$text" is no combination', () {
        expect(classify(cs(text)), isNull);
        if (text.isEmpty) return;
        // A hand holds each card once, also when the play names it twice.
        final hand = {...cs(text), ...cs('Ts Tp')}.join(' ');
        final state = playing(hands: [hand, '2r', '3r', '4r']);
        expect(reject(state, 0, play(text)), RejectReason.invalidCombination);
        expect(legalMoves(state, 0), isNot(contains(play(text))));
      });
    }

    test('a straight flush needs one suit and no Phoenix', () {
      expect(combo('2j 3j 4j 5j 6s').type, CombinationType.straight);
      expect(combo('Mah 2j 3j 4j 5j').type, CombinationType.straight);
      expect(combo('2j 3j 4j 5j Phx').isBomb, isFalse);
    });

    test('the order of the cards does not matter', () {
      expect(classify(cs('6s 2j 5j Phx 3s')), classify(cs('2j 3s Phx 5j 6s')));
      expect(play('6s 2j 5j'), play('2j 5j 6s'));
    });
  });

  group('E01-REQ-07 beats', () {
    test('same type and length: the higher rank wins', () {
      expect(beats(combo('Tj Ts'), combo('9j 9s')), isTrue);
      expect(beats(combo('9j 9s'), combo('Tj Ts')), isFalse);
      expect(beats(combo('9j 9s'), combo('9p 9r')), isFalse);
      expect(beats(combo('3j 3s 3p'), combo('2j 2s 2p')), isTrue);
      expect(beats(combo('3j 4s 5p 6j 7s'), combo('2j 3s 4p 5j 6s')), isTrue);
      expect(beats(combo('6j 6s 7j 7s'), combo('5j 5s 6p 6r')), isTrue);
      // A full house goes by its triple.
      expect(beats(combo('3j 3s 3p Aj As'), combo('2j 2s 2p Kj Ks')), isTrue);
      expect(beats(combo('2j 2s 2p Aj As'), combo('3j 3s 3p 4j 4s')), isFalse);
    });

    test('another type or length never wins without a bomb', () {
      expect(beats(combo('Aj As'), combo('2j')), isFalse);
      expect(beats(combo('Aj'), combo('2j 2s')), isFalse);
      expect(
        beats(combo('3j 4s 5p 6j 7s 8s'), combo('2j 3s 4p 5j 6s')),
        isFalse,
      );
      expect(beats(combo('6j 6s 7j 7s 8j 8s'), combo('5j 5s 6p 6r')), isFalse);
      expect(beats(combo('Aj As Ap'), combo('2j 2s')), isFalse);
    });

    test('singles: Mah Jong, suit cards, Dragon', () {
      expect(beats(combo('2j'), combo('Mah')), isTrue);
      expect(beats(combo('Mah'), combo('2j')), isFalse);
      expect(beats(combo('Dra'), combo('Aj')), isTrue);
      expect(beats(combo('Aj'), combo('Dra')), isFalse);
    });

    test('bombs', () {
      final four = combo('8j 8s 8p 8r');
      final higherFour = combo('9j 9s 9p 9r');
      final flush5 = combo('2j 3j 4j 5j 6j');
      final higherFlush5 = combo('3s 4s 5s 6s 7s');
      final flush6 = combo('2r 3r 4r 5r 6r 7r');
      expect(beats(four, combo('Dra')), isTrue);
      expect(beats(four, combo('Aj As Ap Kj Ks')), isTrue);
      expect(beats(four, combo('2s 3j 4j 5j 6j 7j 8j 9j')), isTrue);
      expect(beats(higherFour, four), isTrue);
      expect(beats(four, higherFour), isFalse);
      expect(beats(flush5, higherFour), isTrue);
      expect(beats(higherFour, flush5), isFalse);
      expect(beats(higherFlush5, flush5), isTrue);
      expect(beats(flush5, higherFlush5), isFalse);
      expect(beats(flush6, higherFlush5), isTrue);
      expect(beats(higherFlush5, flush6), isFalse);
      expect(beats(combo('Aj As Ap Kj Ks'), four), isFalse);
      expect(beats(combo('Dra'), four), isFalse);
    });

    test('the Dog beats nothing and nothing beats the Dog', () {
      expect(beats(combo('Dog'), combo('Mah')), isFalse);
      expect(beats(combo('Aj'), combo('Dog')), isFalse);
      expect(beats(combo('Dra'), combo('Dog')), isFalse);
      expect(beats(combo('8j 8s 8p 8r'), combo('Dog')), isFalse);
    });

    test('a pair of 9 on a pair of 10 is too low', () {
      final state = playing(
        hands: ['2r', '9j 9s 3r', '3j', '4j'],
        turn: 1,
        trick: [TrickPlay(0, combo('Tj Ts'))],
      );
      expect(reject(state, 1, play('9j 9s')), RejectReason.tooLow);
    });

    test('a straight of 6 on a straight of 5 has the wrong type', () {
      final state = playing(
        hands: ['2r', '3j 4s 5p 6j 7s 8s 9s', '3r', '4j'],
        turn: 1,
        trick: [TrickPlay(0, combo('2j 3s 4p 5j 6s'))],
      );
      expect(
        reject(state, 1, play('3j 4s 5p 6j 7s 8s')),
        RejectReason.wrongType,
      );
      expect(reject(state, 1, play('9s')), RejectReason.wrongType);
      final next = accept(state, 1, play('3j 4s 5p 6j 7s'));
      expect(next.trick.last.combination.rank2, 14);
    });

    test('a lower bomb on a bomb is too low', () {
      final state = playing(
        hands: ['2r', '8j 8s 8p 8r 3r', '3j', '4j'],
        turn: 1,
        trick: [TrickPlay(0, combo('9j 9s 9p 9r'))],
      );
      expect(reject(state, 1, play('8j 8s 8p 8r')), RejectReason.tooLow);
      expect(reject(state, 1, play('3r')), RejectReason.wrongType);
    });
  });

  group('E01-REQ-11 Phoenix', () {
    test('on an Ace the Phoenix has the rank 14.5', () {
      final state = playing(
        hands: ['2r', 'Phx 3r', 'Dra 3j', '4j'],
        turn: 1,
        trick: [TrickPlay(0, combo('Aj'))],
      );
      final next = accept(state, 1, play('Phx'));
      expect(next.trick.last.combination.rank2, 29);
      expect(next.trick.last.combination.type, CombinationType.single);
      // Only the Dragon beats it.
      expect(legalMoves(next, 2), [const Pass(), play('Dra')]);
    });

    test('on a lower single the Phoenix is half a rank above it', () {
      final state = playing(
        hands: ['2r', 'Phx 3r', '8j 9j', '4j'],
        turn: 1,
        trick: [TrickPlay(0, combo('8s'))],
      );
      final next = accept(state, 1, play('Phx'));
      expect(next.trick.last.combination.rank2, 17);
      expect(reject(next, 2, play('8j')), RejectReason.tooLow);
      accept(next, 2, play('9j'));
    });

    test('a led Phoenix has the rank 1.5', () {
      final state = playing(hands: ['Phx 3r', 'Mah 2j', '3j', '4j']);
      final next = accept(state, 0, play('Phx'));
      expect(next.trick.single.combination.rank2, 3);
      expect(reject(next, 1, play('Mah')), RejectReason.tooLow);
      accept(next, 1, play('2j'));
    });

    test('on the Mah Jong the Phoenix has the rank 1.5', () {
      final state = playing(
        hands: ['2r', 'Phx 3r', '3j', '4j'],
        turn: 1,
        trick: [TrickPlay(0, combo('Mah'))],
      );
      expect(accept(state, 1, play('Phx')).trick.last.combination.rank2, 3);
    });

    test('the Phoenix on the Dragon is too low', () {
      final state = playing(
        hands: ['2r', 'Phx 3r', '3j', '4j'],
        turn: 1,
        trick: [TrickPlay(0, combo('Dra'))],
      );
      expect(beats(combo('Phx'), combo('Dra')), isFalse);
      expect(reject(state, 1, play('Phx')), RejectReason.tooLow);
      expect(legalMoves(state, 1), [const Pass()]);
    });

    test('the Phoenix in a bomb is no combination', () {
      final state = playing(hands: ['7j 7s 7p Phx 2r', '3r', '3j', '4j']);
      expect(
        reject(state, 0, play('7j 7s 7p Phx')),
        RejectReason.invalidCombination,
      );
      expect(classify(cs('2j 3j 4j 5j Phx'))!.isBomb, isFalse);
    });

    test('a pair with the Phoenix beats a lower pair', () {
      expect(beats(combo('9j Phx'), combo('8j 8s')), isTrue);
      expect(beats(combo('8p Phx'), combo('8j 8s')), isFalse);
    });

    test('the Phoenix scores minus 25', () {
      expect(Card.phoenix.points, -25);
    });
  });

  group('combinationsIn', () {
    test('lists plays by card identity', () {
      final found = combinationsIn(cs('7j 7s 3j 4j 5j 6j'));
      final straights = found
          .where((c) => c.type == CombinationType.straight)
          .toList();
      expect(straights, [combo('3j 4j 5j 6j 7s')]);
      final flushes = found
          .where((c) => c.type == CombinationType.straightFlush)
          .toList();
      expect(flushes, [combo('3j 4j 5j 6j 7j')]);
      expect(found.where((c) => c.type == CombinationType.pair), [
        combo('7j 7s'),
      ]);
      expect(found.where((c) => c.type == CombinationType.single).length, 6);
    });

    test('lists both readings of two pairs and the Phoenix', () {
      final found = combinationsIn(cs('4j 4s Kj Ks Phx'));
      final fullHouses = found
          .where((c) => c.type == CombinationType.fullHouse)
          .toSet();
      expect(fullHouses, {
        combo('4j 4s Kj Ks Phx', phoenixAs: 4),
        combo('4j 4s Kj Ks Phx'),
      });
    });

    test('rejects a hand that holds a card twice', () {
      expect(() => combinationsIn(cs('7j 7j')), throwsArgumentError);
    });

    // The reference: classify every subset of the hand, with every reading
    // of the Phoenix. combinationsIn must give exactly these combinations,
    // each one once.
    test('agrees with classify on every subset of random hands', () {
      final rng = Rng(2026);
      for (var round = 0; round < 60; round++) {
        final deck = fullDeck();
        rng.shuffle(deck);
        // Half of the hands come from a small part of the deck, so that
        // straights, pair sequences and bombs are common.
        final List<Card> hand;
        if (round.isEven) {
          hand = deck.sublist(0, 14);
        } else {
          final low = rng.nextInt(7) * 4;
          final dense = [
            ...fullDeck().sublist(low, low + 28),
            Card.phoenix,
            Card.mahJong,
          ];
          rng.shuffle(dense);
          hand = dense.sublist(0, 14);
        }
        final expected = <Combination>{};
        for (var mask = 1; mask < 1 << hand.length; mask++) {
          final subset = [
            for (var i = 0; i < hand.length; i++)
              if (mask & (1 << i) != 0) hand[i],
          ];
          final plain = classify(subset);
          if (plain != null) expected.add(plain);
          if (subset.contains(Card.phoenix)) {
            for (var rank = 2; rank <= Card.aceRank; rank++) {
              final reading = classify(subset, phoenixAs: rank);
              if (reading != null) expected.add(reading);
            }
          }
        }
        final found = combinationsIn(hand);
        expect(found.toSet(), expected, reason: 'hand $hand');
        expect(found.length, expected.length, reason: 'duplicates in $hand');
      }
    });
  });
}

import 'package:test/test.dart';
import 'package:tichu_engine/tichu_engine.dart';

void main() {
  test('the deck holds 56 distinct cards with 100 points', () {
    final deck = fullDeck();
    expect(deck, hasLength(56));
    expect(deck.toSet(), hasLength(56));
    expect(deck.where((card) => card.isSuited), hasLength(52));
    expect(deck.fold<int>(0, (sum, card) => sum + card.points), 100);
  });

  test('card ids follow (rank - 2) * 4 + suit', () {
    expect(Card.suited(2, Suit.jade).id, 0);
    expect(Card.suited(2, Suit.star).id, 3);
    expect(Card.suited(14, Suit.star).id, 51);
    expect(Card.mahJong.id, 52);
    expect(Card.dog.id, 53);
    expect(Card.phoenix.id, 54);
    expect(Card.dragon.id, 55);
    for (final card in fullDeck().where((card) => card.isSuited)) {
      expect(Card.suited(card.rank, card.suit!), card);
    }
  });

  test('ranks and points of the special cards', () {
    expect(Card.mahJong.rank, 1);
    expect(Card.dragon.rank, 15);
    expect(Card.dragon.points, 25);
    expect(Card.phoenix.points, -25);
    expect(Card.dog.points, 0);
    expect(Card.mahJong.points, 0);
    expect(Card.mahJong.suit, isNull);
  });

  test('points of the suit cards', () {
    for (final suit in Suit.values) {
      expect(Card.suited(5, suit).points, 5);
      expect(Card.suited(10, suit).points, 10);
      expect(Card.suited(Card.kingRank, suit).points, 10);
      expect(Card.suited(Card.aceRank, suit).points, 0);
      expect(Card.suited(7, suit).points, 0);
    }
  });

  test('parse reads what toString writes', () {
    for (final card in fullDeck()) {
      expect(Card.parse(card.toString()), card);
    }
    expect(Card.parse('Kj'), Card.suited(13, Suit.jade));
    expect(Card.parse('Tr'), Card.suited(10, Suit.star));
    expect(Card.parse('2s'), Card.suited(2, Suit.sword));
    expect(Card.parse('Ap'), Card.suited(14, Suit.pagoda));
    expect(parseCards('Mah Dog  Phx Dra'), [
      Card.mahJong,
      Card.dog,
      Card.phoenix,
      Card.dragon,
    ]);
    expect(parseCards(''), isEmpty);
    expect(() => Card.parse('1j'), throwsFormatException);
    expect(() => Card.parse('Kx'), throwsFormatException);
    expect(() => Card.parse('dog'), throwsFormatException);
  });

  test('strength orders Dog, Mah Jong, suit cards, Phoenix, Dragon', () {
    final cards = parseCards('Dra 2j Phx Mah Aj Dog')
      ..sort((a, b) => a.strength - b.strength);
    expect(cards, parseCards('Dog Mah 2j Aj Phx Dra'));
  });
}

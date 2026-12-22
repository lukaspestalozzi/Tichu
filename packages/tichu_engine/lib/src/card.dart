import 'json.dart';

/// The four suits of the suit cards.
enum Suit { jade, sword, pagoda, star }

/// One of the 56 cards.
///
/// The id is `(rank - 2) * 4 + suit` for the 52 suit cards (0 to 51),
/// 52 for the Mah Jong, 53 for the Dog, 54 for the Phoenix and 55 for the
/// Dragon.
final class Card implements Comparable<Card> {
  /// The card with the given [id] (0 to 55).
  const Card(this.id) : assert(id >= 0 && id < count);

  /// The suit card with the given [rank] (2 to 14) and [suit].
  factory Card.suited(int rank, Suit suit) {
    if (rank < 2 || rank > aceRank) {
      throw ArgumentError.value(rank, 'rank', 'must be 2 to 14');
    }
    return Card((rank - 2) * 4 + suit.index);
  }

  /// Reads the text form that [toString] writes.
  ///
  /// A suit card is a rank character (`2` to `9`, `T`, `J`, `Q`, `K`, `A`)
  /// and a suit character (`j` jade, `s` sword, `p` pagoda, `r` star).
  /// The special cards are `Mah`, `Dog`, `Phx` and `Dra`.
  factory Card.parse(String text) {
    final special = _specialNames.indexOf(text);
    if (special >= 0) return Card(52 + special);
    if (text.length == 2) {
      final rank = _rankChars.indexOf(text[0]);
      final suit = _suitChars.indexOf(text[1]);
      if (rank >= 0 && suit >= 0) return Card(rank * 4 + suit);
    }
    throw FormatException('Not a card', text);
  }

  /// Reads the JSON form that [toJson] writes: the id of the card.
  ///
  /// Throws a [FormatException] when [json] is not a whole number from 0
  /// to 55.
  factory Card.fromJson(Object? json) => cardFromJson(json, 'card');

  /// Number of cards in the deck.
  static const int count = 56;

  /// Rank of the Jack, Queen, King and Ace.
  static const int jackRank = 11, queenRank = 12, kingRank = 13, aceRank = 14;

  static const Card mahJong = Card(52);
  static const Card dog = Card(53);
  static const Card phoenix = Card(54);
  static const Card dragon = Card(55);

  static const String _rankChars = '23456789TJQKA';
  static const String _suitChars = 'jspr';
  static const List<String> _specialNames = ['Mah', 'Dog', 'Phx', 'Dra'];

  final int id;

  /// True for the 52 suit cards.
  bool get isSuited => id < 52;

  /// The suit of a suit card, null for a special card.
  Suit? get suit => isSuited ? Suit.values[id % 4] : null;

  /// The rank: 2 to 14 for a suit card, 1 for the Mah Jong and 15 for the
  /// Dragon. The Dog and the Phoenix have no rank of their own and give 0.
  int get rank {
    if (isSuited) return id ~/ 4 + 2;
    if (id == mahJong.id) return 1;
    if (id == dragon.id) return 15;
    return 0;
  }

  /// The card points: King 10, Ten 10, Five 5, Dragon 25, Phoenix minus 25.
  int get points {
    if (isSuited) {
      return switch (id ~/ 4 + 2) {
        5 => 5,
        10 || kingRank => 10,
        _ => 0,
      };
    }
    if (id == dragon.id) return 25;
    if (id == phoenix.id) return -25;
    return 0;
  }

  /// A sort key from the weakest card to the strongest: Dog 0, Mah Jong 1,
  /// suit cards 2 to 14, Phoenix 15, Dragon 16.
  int get strength {
    if (isSuited) return id ~/ 4 + 2;
    return switch (id) {
      53 => 0,
      52 => 1,
      54 => 15,
      _ => 16,
    };
  }

  /// The JSON form of the card: its [id].
  int toJson() => id;

  /// Orders cards by [id].
  @override
  int compareTo(Card other) => id - other.id;

  @override
  bool operator ==(Object other) => other is Card && other.id == id;

  @override
  int get hashCode => id;

  @override
  String toString() => isSuited
      ? '${_rankChars[id ~/ 4]}${_suitChars[id % 4]}'
      : _specialNames[id - 52];
}

/// The 56 cards in the order of their ids.
List<Card> fullDeck() => List<Card>.generate(Card.count, Card.new);

/// Reads cards that are separated by spaces, for example `'Kj Ks Phx'`.
List<Card> parseCards(String text) => [
  for (final part in text.split(' '))
    if (part.isNotEmpty) Card.parse(part),
];

import 'card.dart';
import 'util.dart';

/// The types of card sets that a seat may play.
///
/// The Dog is a type of its own: it has no rank, it beats nothing and
/// nothing beats it.
enum CombinationType {
  single,
  dog,
  pair,
  triple,
  fullHouse,
  straight,
  pairSequence,
  fourOfAKind,
  straightFlush,
}

/// A valid set of cards with its type and rank.
final class Combination {
  Combination._(
    this.type,
    List<Card> sortedCards,
    this.rank2, {
    this.phoenixRank,
    this.needsPhoenixAs = false,
  }) : cards = List<Card>.unmodifiable(sortedCards);

  final CombinationType type;

  /// The cards, ordered by id.
  final List<Card> cards;

  /// Twice the rank of the combination, so the Phoenix single (half a rank
  /// above the card under it) stays an integer.
  ///
  /// Single: the rank of the card (Mah Jong 1, Dragon 15, a led Phoenix 1.5).
  /// Pair, triple, four of a kind: the rank. Full house: the rank of the
  /// triple. Straight, pair sequence, straight flush: the highest rank.
  /// Dog: 0.
  final int rank2;

  /// The rank that the Phoenix stands for in a pair, triple, full house,
  /// straight or pair sequence. Null with no Phoenix and for a single.
  final int? phoenixRank;

  /// True for the lower reading of a card set with two readings. A play of
  /// this combination must name the rank of the Phoenix; see [classify].
  final bool needsPhoenixAs;

  /// Number of cards.
  int get length => cards.length;

  bool get isBomb =>
      type == CombinationType.fourOfAKind ||
      type == CombinationType.straightFlush;

  /// The `phoenixAs` value of the play that puts this combination on the
  /// table: [phoenixRank] when [needsPhoenixAs], else null.
  int? get phoenixAs => needsPhoenixAs ? phoenixRank : null;

  bool get isPhoenixSingle => length == 1 && cards[0] == Card.phoenix;

  bool get isDragon => length == 1 && cards[0] == Card.dragon;

  /// True when a suit card of [rank] is among the cards. The Phoenix does
  /// not count, whatever rank it stands for.
  bool containsRank(int rank) {
    for (final card in cards) {
      if (card.isSuited && card.rank == rank) return true;
    }
    return false;
  }

  /// This combination as it lies on [top] (null for a lead).
  ///
  /// Only the Phoenix single changes: its rank is half a rank above the
  /// single under it. A led Phoenix keeps the rank 1.5.
  Combination playedOn(Combination? top) {
    if (!isPhoenixSingle || top == null) return this;
    if (top.type != CombinationType.single || top.isDragon) return this;
    return Combination._(type, cards, top.rank2 + 1);
  }

  @override
  bool operator ==(Object other) =>
      other is Combination &&
      other.type == type &&
      other.rank2 == rank2 &&
      other.phoenixRank == phoenixRank &&
      listEquals(other.cards, cards);

  @override
  int get hashCode => Object.hash(type, rank2, phoenixRank, listHash(cards));

  @override
  String toString() {
    final rank = rank2.isEven ? '${rank2 ~/ 2}' : '${rank2 / 2}';
    final phoenix = phoenixRank == null ? '' : ', Phoenix as $phoenixRank';
    return '${type.name}(${cards.join(' ')}, rank $rank$phoenix)';
  }
}

/// Names the combination that [cards] form, or returns null when the cards
/// form none.
///
/// Two card sets have two readings (official FAQ: the player names the value
/// of a Phoenix in an ambiguous position, and the higher reading counts when
/// the player names none):
///
/// - The full house of two pairs and the Phoenix. The triple is the higher
///   pair, or the lower pair with [phoenixAs] set to its rank.
/// - The straight with no gap, a top card below the Ace and a bottom card
///   above the 2. The Phoenix is the top card, or the bottom card with
///   [phoenixAs] set to that rank.
///
/// So each reading has one form: no [phoenixAs] for the higher reading, and
/// for every card set with one reading. Any other [phoenixAs] gives null.
///
/// A Phoenix single gets the rank 1.5 of a lead; see [Combination.playedOn].
Combination? classify(Iterable<Card> cards, {int? phoenixAs}) {
  final sorted = cards.toList()..sort();
  for (var i = 1; i < sorted.length; i++) {
    if (sorted[i] == sorted[i - 1]) return null;
  }
  final combination = _classifySorted(sorted, phoenixAs);
  if (combination == null) return null;
  if (phoenixAs != null && !combination.needsPhoenixAs) return null;
  return combination;
}

Combination? _classifySorted(List<Card> cards, int? phoenixAs) {
  final n = cards.length;
  if (n == 0) return null;
  if (n == 1) {
    final card = cards[0];
    if (card == Card.dog) return Combination._(CombinationType.dog, cards, 0);
    if (card == Card.phoenix) {
      return Combination._(CombinationType.single, cards, 3);
    }
    return Combination._(CombinationType.single, cards, card.rank * 2);
  }

  // Ranks of the cards that are not the Phoenix, ascending. Mah Jong is 1.
  final ranks = <int>[];
  var hasPhoenix = false;
  for (final card in cards) {
    if (card == Card.dog || card == Card.dragon) return null;
    if (card == Card.phoenix) {
      hasPhoenix = true;
    } else {
      ranks.add(card.rank);
    }
  }
  ranks.sort();
  final low = ranks.first;
  final high = ranks.last;
  final hasMahJong = low == 1;

  if (low == high && !hasMahJong) {
    if (n == 2) {
      return Combination._(
        CombinationType.pair,
        cards,
        low * 2,
        phoenixRank: hasPhoenix ? low : null,
      );
    }
    if (n == 3) {
      return Combination._(
        CombinationType.triple,
        cards,
        low * 2,
        phoenixRank: hasPhoenix ? low : null,
      );
    }
    if (n == 4 && !hasPhoenix) {
      return Combination._(CombinationType.fourOfAKind, cards, low * 2);
    }
    return null;
  }

  if (n == 5 && !hasMahJong) {
    final fullHouse = _fullHouse(cards, ranks, hasPhoenix, phoenixAs);
    if (fullHouse != null) return fullHouse;
  }
  if (n >= 5) {
    final straight = _straight(cards, ranks, hasPhoenix, phoenixAs);
    if (straight != null) return straight;
  }
  if (n >= 4 && n.isEven && !hasMahJong) {
    return _pairSequence(cards, ranks, hasPhoenix);
  }
  return null;
}

Combination? _fullHouse(
  List<Card> cards,
  List<int> ranks,
  bool hasPhoenix,
  int? phoenixAs,
) {
  final low = ranks.first;
  final high = ranks.last;
  var lowCount = 0;
  for (final rank in ranks) {
    if (rank == low) {
      lowCount++;
    } else if (rank != high) {
      return null;
    }
  }
  final highCount = ranks.length - lowCount;
  if (!hasPhoenix) {
    if (lowCount == 3 && highCount == 2) {
      return Combination._(CombinationType.fullHouse, cards, low * 2);
    }
    if (lowCount == 2 && highCount == 3) {
      return Combination._(CombinationType.fullHouse, cards, high * 2);
    }
    return null;
  }
  if (lowCount == 3 && highCount == 1) {
    return Combination._(
      CombinationType.fullHouse,
      cards,
      low * 2,
      phoenixRank: high,
    );
  }
  if (lowCount == 1 && highCount == 3) {
    return Combination._(
      CombinationType.fullHouse,
      cards,
      high * 2,
      phoenixRank: low,
    );
  }
  if (lowCount == 2 && highCount == 2) {
    final triple = phoenixAs == low ? low : high;
    return Combination._(
      CombinationType.fullHouse,
      cards,
      triple * 2,
      phoenixRank: triple,
      needsPhoenixAs: triple == low,
    );
  }
  return null;
}

Combination? _straight(
  List<Card> cards,
  List<int> ranks,
  bool hasPhoenix,
  int? phoenixAs,
) {
  for (var i = 1; i < ranks.length; i++) {
    if (ranks[i] == ranks[i - 1]) return null;
  }
  final n = cards.length;
  final low = ranks.first;
  final high = ranks.last;
  final span = high - low + 1;
  if (!hasPhoenix) {
    if (span != n) return null;
    var flush = cards.first.isSuited;
    for (var i = 1; flush && i < n; i++) {
      flush = cards[i].suit == cards[0].suit;
    }
    return Combination._(
      flush ? CombinationType.straightFlush : CombinationType.straight,
      cards,
      high * 2,
    );
  }
  if (span == n) {
    // One gap: the Phoenix fills it.
    var gap = low + 1;
    for (var i = 1; i < ranks.length; i++) {
      if (ranks[i] != ranks[i - 1] + 1) gap = ranks[i - 1] + 1;
    }
    return Combination._(
      CombinationType.straight,
      cards,
      high * 2,
      phoenixRank: gap,
    );
  }
  if (span != n - 1) return null;
  // No gap: the Phoenix is the top card or the bottom card. It cannot be
  // above the Ace or below the 2.
  final hasTop = high < Card.aceRank;
  final hasBottom = low - 1 >= 2;
  if (hasTop && !(hasBottom && phoenixAs == low - 1)) {
    return Combination._(
      CombinationType.straight,
      cards,
      (high + 1) * 2,
      phoenixRank: high + 1,
    );
  }
  if (!hasBottom) return null;
  return Combination._(
    CombinationType.straight,
    cards,
    high * 2,
    phoenixRank: low - 1,
    needsPhoenixAs: hasTop,
  );
}

Combination? _pairSequence(List<Card> cards, List<int> ranks, bool hasPhoenix) {
  final low = ranks.first;
  final high = ranks.last;
  if ((high - low + 1) * 2 != cards.length) return null;
  final counts = List<int>.filled(high - low + 1, 0);
  for (final rank in ranks) {
    counts[rank - low]++;
  }
  int? single;
  for (var i = 0; i < counts.length; i++) {
    if (counts[i] == 2) continue;
    if (counts[i] != 1 || !hasPhoenix || single != null) return null;
    single = low + i;
  }
  if (hasPhoenix && single == null) return null;
  return Combination._(
    CombinationType.pairSequence,
    cards,
    high * 2,
    phoenixRank: single,
  );
}

/// True when [candidate] may be played on [top].
///
/// - A combination beats one of the same type and the same number of cards
///   with a lower rank.
/// - A bomb beats every combination that is not a bomb. A straight flush
///   beats every four of a kind. A longer straight flush beats a shorter
///   one.
/// - The Phoenix single beats every single except the Dragon.
/// - Nothing is played on the Dog, and the Dog is played on nothing.
bool beats(Combination candidate, Combination top) {
  if (candidate.type == CombinationType.dog ||
      top.type == CombinationType.dog) {
    return false;
  }
  if (candidate.isBomb) {
    if (!top.isBomb) return true;
    if (candidate.type != top.type) {
      return candidate.type == CombinationType.straightFlush;
    }
    if (candidate.length != top.length) return candidate.length > top.length;
    return candidate.rank2 > top.rank2;
  }
  if (candidate.type != top.type || candidate.length != top.length) {
    return false;
  }
  if (candidate.isPhoenixSingle) return !top.isDragon;
  return candidate.rank2 > top.rank2;
}

/// Lists every combination that the cards of [hand] can form.
///
/// The list goes by card identity: two 7s in a hand give two straights
/// through the 7. The full house of two pairs and the Phoenix appears twice,
/// once for each reading.
List<Combination> combinationsIn(Iterable<Card> hand) {
  final out = <Combination>[];
  // Cards by rank. Index 1 holds the Mah Jong, 2 to 14 the suit cards.
  final byRank = List<List<Card>>.generate(15, (_) => <Card>[]);
  var hasPhoenix = false;
  for (final card in hand) {
    if (card == Card.phoenix) {
      hasPhoenix = true;
    } else if (card == Card.dog) {
      out.add(Combination._(CombinationType.dog, [card], 0));
    } else if (card == Card.dragon) {
      out.add(Combination._(CombinationType.single, [card], card.rank * 2));
    } else if (byRank[card.rank].contains(card)) {
      throw ArgumentError.value(hand, 'hand', 'holds $card twice');
    } else {
      byRank[card.rank].add(card);
    }
  }
  const phoenix = Card.phoenix;

  void add(
    CombinationType type,
    List<Card> cards,
    int rank, {
    int? phoenixRank,
    bool needsPhoenixAs = false,
  }) {
    out.add(
      Combination._(
        type,
        cards..sort(),
        rank * 2,
        phoenixRank: phoenixRank,
        needsPhoenixAs: needsPhoenixAs,
      ),
    );
  }

  // Singles, pairs, triples and four of a kind.
  final pairs = List<List<List<Card>>>.generate(15, (_) => []);
  final triples = List<List<List<Card>>>.generate(15, (_) => []);
  for (var rank = 1; rank <= Card.aceRank; rank++) {
    final group = byRank[rank];
    for (final card in group) {
      add(CombinationType.single, [card], rank);
    }
    if (rank == 1) continue;
    for (var i = 0; i < group.length; i++) {
      if (hasPhoenix) {
        add(CombinationType.pair, [group[i], phoenix], rank, phoenixRank: rank);
      }
      for (var j = i + 1; j < group.length; j++) {
        final pair = [group[i], group[j]];
        pairs[rank].add(pair);
        add(CombinationType.pair, [...pair], rank);
        if (hasPhoenix) {
          add(
            CombinationType.triple,
            [...pair, phoenix],
            rank,
            phoenixRank: rank,
          );
        }
        for (var k = j + 1; k < group.length; k++) {
          final triple = [group[i], group[j], group[k]];
          triples[rank].add(triple);
          add(CombinationType.triple, [...triple], rank);
        }
      }
    }
    if (group.length == 4) add(CombinationType.fourOfAKind, [...group], rank);
  }
  if (hasPhoenix) {
    out.add(Combination._(CombinationType.single, [phoenix], 3));
  }

  // Full houses. [a] is the rank of the triple, [b] the rank of the pair.
  for (var a = 2; a <= Card.aceRank; a++) {
    for (var b = 2; b <= Card.aceRank; b++) {
      if (a == b) continue;
      for (final triple in triples[a]) {
        for (final pair in pairs[b]) {
          add(CombinationType.fullHouse, [...triple, ...pair], a);
        }
        if (hasPhoenix) {
          for (final card in byRank[b]) {
            add(
              CombinationType.fullHouse,
              [...triple, card, phoenix],
              a,
              phoenixRank: b,
            );
          }
        }
      }
      if (hasPhoenix) {
        for (final first in pairs[a]) {
          for (final second in pairs[b]) {
            add(
              CombinationType.fullHouse,
              [...first, ...second, phoenix],
              a,
              phoenixRank: a,
              needsPhoenixAs: a < b,
            );
          }
        }
      }
    }
  }

  // Straights and straight flushes over the ranks [low] to [high].
  for (var low = 1; low + 4 <= Card.aceRank; low++) {
    var missing = 0; // ranks of the window with no card
    var missingRank = 0;
    for (var high = low; high <= Card.aceRank; high++) {
      if (byRank[high].isEmpty) {
        missing++;
        missingRank = high;
      }
      if (missing > (hasPhoenix ? 1 : 0)) break;
      if (high - low < 4) continue;
      if (missing == 0) {
        _product(byRank, low, high, 0, (cards) {
          var flush = cards.first.isSuited;
          for (var i = 1; flush && i < cards.length; i++) {
            flush = cards[i].suit == cards[0].suit;
          }
          add(
            flush ? CombinationType.straightFlush : CombinationType.straight,
            cards,
            high,
          );
        });
      }
      if (!hasPhoenix) continue;
      // The Phoenix stands for one rank of the window. As the bottom card
      // below a top card under the Ace it is the lower reading of its card
      // set; the window one rank higher lists the higher reading.
      for (var rank = low; rank <= high; rank++) {
        if (rank < 2) continue;
        if (missing == 1 && rank != missingRank) continue;
        _product(byRank, low, high, rank, (cards) {
          add(
            CombinationType.straight,
            cards..add(phoenix),
            high,
            phoenixRank: rank,
            needsPhoenixAs: rank == low && high != Card.aceRank,
          );
        });
      }
    }
  }

  // Pair sequences over the ranks [low] to [high].
  for (var low = 2; low < Card.aceRank; low++) {
    var short = 0; // ranks of the window with one card only
    var shortRank = 0;
    for (var high = low; high <= Card.aceRank; high++) {
      if (byRank[high].isEmpty) break;
      if (byRank[high].length == 1) {
        short++;
        shortRank = high;
      }
      if (short > (hasPhoenix ? 1 : 0)) break;
      if (high == low) continue;
      if (short == 0) {
        _pairProduct(byRank, pairs, low, high, 0, (cards) {
          add(CombinationType.pairSequence, cards, high);
        });
      }
      if (!hasPhoenix) continue;
      for (var rank = low; rank <= high; rank++) {
        if (short == 1 && rank != shortRank) continue;
        _pairProduct(byRank, pairs, low, high, rank, (cards) {
          add(
            CombinationType.pairSequence,
            cards..add(phoenix),
            high,
            phoenixRank: rank,
          );
        });
      }
    }
  }
  return out;
}

/// Calls [emit] with each choice of one card for every rank from [low] to
/// [high], except the rank [skip].
void _product(
  List<List<Card>> byRank,
  int low,
  int high,
  int skip,
  void Function(List<Card> cards) emit,
) {
  final chosen = <Card>[];
  void step(int rank) {
    if (rank > high) {
      emit([...chosen]);
      return;
    }
    if (rank == skip) {
      step(rank + 1);
      return;
    }
    for (final card in byRank[rank]) {
      chosen.add(card);
      step(rank + 1);
      chosen.removeLast();
    }
  }

  step(low);
}

/// Calls [emit] with each choice of one pair for every rank from [low] to
/// [high]. The rank [single] gives one card instead of a pair.
void _pairProduct(
  List<List<Card>> byRank,
  List<List<List<Card>>> pairs,
  int low,
  int high,
  int single,
  void Function(List<Card> cards) emit,
) {
  final chosen = <Card>[];
  void step(int rank) {
    if (rank > high) {
      emit([...chosen]);
      return;
    }
    if (rank == single) {
      for (final card in byRank[rank]) {
        chosen.add(card);
        step(rank + 1);
        chosen.removeLast();
      }
      return;
    }
    for (final pair in pairs[rank]) {
      chosen.addAll(pair);
      step(rank + 1);
      chosen.length -= 2;
    }
  }

  step(low);
}

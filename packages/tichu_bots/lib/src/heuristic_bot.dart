import 'package:tichu_engine/tichu_engine.dart';

import 'bot.dart';
import 'heuristic_params.dart';

/// A bot that plays with hand-written rules: level 1 of the bot ladder
/// (E02-REQ-04).
///
/// The bot reads the seat view of its request and nothing else (INV-2). It
/// uses no random numbers and no clock and keeps nothing between two
/// requests: its answer is a function of the seat view alone. So two bots
/// give the same answers to the same requests (AD-3), and a caller can ask
/// one bot for the seats of many matches.
///
/// The rules, in short:
///
/// - The bot splits its hand into combinations and gives each one a chance
///   to win a trick, from the cards that it has not seen yet. A hand is as
///   good as its combinations that win, less its combinations that lose.
/// - Grand Tichu and Tichu: it calls with a hand that is good by that
///   measure, and not when its partner has called.
/// - Exchange: the two cards that the hand misses least go to the
///   opponents, a high card goes to the partner. A bomb stays whole.
/// - Lead: the Dog first, then the combinations that lose, the lowest
///   first. When at most one of them is left, the combinations that win
///   come first. The Mah Jong comes with a wish for a rank that the bot does
///   not hold.
/// - Answer: the play that leaves the best hand, which is most often the
///   lowest play that wins. It passes when its partner holds the trick,
///   except to finish.
/// - Bomb: on a trick with many points and against an opponent that is
///   about to finish or that has called.
/// - Dragon trick: to the opponent with more cards.
final class HeuristicBot implements Bot, RoundPlayer {
  /// The bot of [spec]. [params] are the numbers of its rules: with none
  /// the bot plays with the default values.
  HeuristicBot(this.spec, {this.params = const HeuristicParams()})
    : _numbers = _Numbers(params);

  /// The bot id of this bot in a [BotSpec].
  static const String id = 'heuristic';

  /// The place of this bot on the ladder of bot levels.
  static const int level = 1;

  @override
  final BotSpec spec;

  /// The numbers of the rules of this bot.
  final HeuristicParams params;

  final _Numbers _numbers;

  @override
  Future<Move?> chooseMove(BotRequest request) async => choose(request);

  /// The answer of [chooseMove] with no future, for a caller that plays
  /// many moves in a row.
  ///
  /// With [mayCall] false the bot calls no Tichu: the answer is its move
  /// without the call. A bot that decides its calls in another way asks so.
  @override
  Move? choose(BotRequest request, {bool mayCall = true}) {
    final move = _choose(request.view, request.mustAct, mayCall);
    if (move == null && request.mustAct) {
      throw StateError('seat ${request.view.seat} must act with no move');
    }
    return move;
  }

  Move? _choose(SeatView view, bool mustAct, bool mayCall) {
    final seat = view.seat;
    switch (view.phase) {
      case Phase.grandTichu:
        if (view.grandTichuDecided[seat]) return null;
        return GrandTichuDecision(wantsGrandTichu(view.hand, params));
      case Phase.exchange:
        if (!mustAct) {
          // The call request: a call or no move, and never exchange cards.
          return mayCall &&
                  _mayCall(view) &&
                  _Thinker(view, _numbers).wantsTichu(early: true)
              ? const CallTichu()
              : null;
        }
        if (view.exchanged[seat]) return null;
        return _Thinker(view, _numbers).exchange();
      case Phase.playing:
        if (view.hand.isEmpty) return null;
        final thinker = _Thinker(view, _numbers);
        if (mayCall && _mayCall(view) && thinker.wantsTichu(early: false)) {
          return const CallTichu();
        }
        if (view.turn != seat) return thinker.bombOutOfTurn();
        return thinker.atTurn();
      case Phase.dragonGift:
        if (view.turn != seat) return null;
        return GiveDragonTrick(_giftTarget(view));
      case Phase.roundEnd:
        return view.readyForNextRound[seat] ? null : const StartNextRound();
      case Phase.matchEnd:
        return null;
    }
  }

  /// The cost of [hand] as the hand of a seat before the first play of a
  /// round, when the seat has seen no card but its own: the lower, the
  /// sooner the hand is played out. The bot calls Tichu on a hand that
  /// costs [HeuristicParams.tichuLimit] or less.
  double costOfFreshHand(List<Card> hand) => _Thinker(
    SeatView(
      seat: 0,
      targetPoints: 1000,
      roundIndex: 0,
      totals: const [0, 0],
      rounds: const [],
      phase: Phase.playing,
      hand: hand,
      cardCounts: const [14, 14, 14, 14],
      grandTichuDecided: const [true, true, true, true],
      calls: const [
        TichuCall.none,
        TichuCall.none,
        TichuCall.none,
        TichuCall.none,
      ],
      exchanged: const [true, true, true, true],
      given: null,
      received: null,
      turn: 0,
      seatsToAct: const [0],
      trick: const [],
      passes: const [],
      won: const [[], [], [], []],
      tricks: const [],
      wish: null,
      finishOrder: const [],
      result: null,
      readyForNextRound: const [false, false, false, false],
    ),
    _numbers,
  )._handCost;

  /// True when the engine accepts a Tichu call of the seat of [view].
  static bool _mayCall(SeatView view) =>
      view.calls[view.seat] == TichuCall.none &&
      view.hand.length == 14 &&
      (view.phase != Phase.exchange || !view.exchanged.contains(true));

  /// Grand Tichu: the first 8 cards are worth
  /// [HeuristicParams.grandTichuLimit] points or more. The Dragon, the
  /// Phoenix, the Aces, the Kings and a bomb count. [params] are the numbers
  /// of the rule: the default values with none.
  static bool wantsGrandTichu(
    List<Card> hand, [
    HeuristicParams params = const HeuristicParams(),
  ]) {
    var score = 0.0;
    final perRank = List<int>.filled(16, 0);
    for (final card in hand) {
      if (card == Card.dragon) {
        score += params.grandDragon;
      } else if (card == Card.phoenix) {
        score += params.grandPhoenix;
      } else if (card.isSuited) {
        if (++perRank[card.rank] == 4) score += params.grandBomb;
        if (card.rank == Card.aceRank) {
          score += params.grandAce;
        } else if (card.rank == Card.kingRank) {
          score += params.grandKing;
        }
      }
    }
    return score >= params.grandTichuLimit;
  }

  /// The opponent that gets a Dragon trick: the one with more cards, which
  /// is more likely the last seat of the round. The last seat gives its
  /// tricks to the seat that finished first.
  static int _giftTarget(SeatView view) {
    final next = nextSeat(view.seat);
    final previous = (view.seat + 3) % seatCount;
    final counts = view.cardCounts;
    if (counts[previous] > counts[next]) return previous;
    if (counts[next] > counts[previous]) return next;
    // Equal: not to a seat that has called.
    if (view.calls[next] != TichuCall.none &&
        view.calls[previous] == TichuCall.none) {
      return previous;
    }
    return next;
  }
}

// ---------------------------------------------------------------------------
// The numbers of the rules

/// What the rules of a [HeuristicBot] think of the hand of one seat view:
/// the numbers on which the bot bases its plays. The move network reads
/// them beside the cards.
final class HandJudge {
  /// The judge of the hand of [view] with the numbers of [bot].
  HandJudge(HeuristicBot bot, SeatView view)
    : _thinker = _Thinker(view, bot._numbers);

  final _Thinker _thinker;

  /// The cost of the hand: the lower, the sooner it is played out.
  double get handCost => _thinker._handCost;

  /// The cost of the hand after the play of [cards].
  double costAfter(List<Card> cards) => _thinker._costAfterAny(cards);

  /// The chance that [combination] wins the trick when it lies on [top].
  double strengthOf(Combination combination, Combination? top) =>
      _thinker._strengthOf(combination, top);
}

/// The numbers of the rules of one bot: its [HeuristicParams] and the
/// lists that follow from them.
final class _Numbers {
  _Numbers(this.params)
    : singleOdds = _powers(params.singleOdds, 60),
      pairOdds = [1, 1, params.pairOdds2, params.pairOdds3, params.pairOdds4],
      tripleOdds = [1, 1, 1, params.tripleOdds3, params.tripleOdds4];

  final HeuristicParams params;

  /// The chance that no opponent beats a single card, for each card that is
  /// higher and not seen yet: `singleOdds[n]` is
  /// [HeuristicParams.singleOdds] to the power of n.
  final List<double> singleOdds;

  /// The chance that no opponent holds a higher pair of a rank, by the
  /// number of cards of that rank that are not seen yet.
  final List<double> pairOdds;

  /// The same for a triple.
  final List<double> tripleOdds;

  static List<double> _powers(double base, int count) {
    final powers = List<double>.filled(count, 1);
    for (var i = 1; i < count; i++) {
      powers[i] = powers[i - 1] * base;
    }
    return powers;
  }

  double straightStrength(int length, int high) => switch (length) {
    5 => params.straight5 + params.straight5Rank * (high - 5),
    6 => params.straight6 + params.straight6Rank * (high - 6),
    _ => params.longStraight,
  };

  double pairSequenceStrength(int pairs, int high) => pairs == 2
      ? params.pairSequence2 + params.pairSequence2Rank * (high - 3)
      : params.longPairSequence;
}

// ---------------------------------------------------------------------------
// The hand

/// The kinds of card groups that the bot splits its hand into.
enum _Kind {
  single,
  dog,
  phoenix,
  dragon,
  pair,
  triple,
  fullHouse,
  straight,
  pairSequence,
  bomb,
}

/// One combination of the plan of a hand, by rank and not by card.
final class _Group {
  const _Group(
    this.kind,
    this.strength, {
    this.high = 0,
    this.low = 0,
    this.other = 0,
    this.withPhoenix = false,
    this.cards,
  });

  final _Kind kind;

  /// The chance that the group wins a trick.
  final double strength;

  /// The rank of a single, a pair or a triple, the rank of the triple of a
  /// full house, the highest rank of a straight or a pair sequence.
  final int high;

  /// The lowest rank of a straight or a pair sequence.
  final int low;

  /// The rank of the pair of a full house.
  final int other;

  /// True for a pair of one card and the Phoenix.
  final bool withPhoenix;

  /// The cards of a bomb.
  final List<Card>? cards;

  bool get isSingleCard =>
      kind == _Kind.single ||
      kind == _Kind.dog ||
      kind == _Kind.phoenix ||
      kind == _Kind.dragon;
}

/// A hand by rank, with its bombs set apart: the bot does not break a bomb
/// for another play. The one exception is the lead of a hand that is one
/// bomb while the call of the partner is open.
final class _Shape {
  _Shape(List<Card> hand) {
    // Bombs are rare: look for them only when the hand can hold one.
    final perRank = List<int>.filled(15, 0);
    final perSuit = List<int>.filled(Suit.values.length, 0);
    var possible = false;
    for (final card in hand) {
      if (!card.isSuited) continue;
      if (++perRank[card.rank] == 4) possible = true;
      if (++perSuit[card.id % 4] >= 5) possible = true;
    }
    // True at [Card.id] for each card of a bomb. Null with no bomb.
    List<bool>? inBomb;
    if (possible) {
      final marks = inBomb = List<bool>.filled(52, false);
      // Straight flushes first: they are the stronger bombs.
      final suitRanks = List<int>.filled(Suit.values.length, 0);
      for (final card in hand) {
        if (card.isSuited) suitRanks[card.id % 4] |= 1 << card.rank;
      }
      for (var suit = 0; suit < suitRanks.length; suit++) {
        var rank = 2;
        while (rank <= Card.aceRank) {
          if (suitRanks[suit] & (1 << rank) == 0) {
            rank++;
            continue;
          }
          final low = rank;
          while (rank <= Card.aceRank && suitRanks[suit] & (1 << rank) != 0) {
            rank++;
          }
          if (rank - low < 5) continue;
          final bomb = [
            for (var r = low; r < rank; r++) Card((r - 2) * 4 + suit),
          ];
          for (final card in bomb) {
            marks[card.id] = true;
            perRank[card.rank]--;
          }
          bombs.add(bomb);
        }
      }
      for (var rank = 2; rank <= Card.aceRank; rank++) {
        if (perRank[rank] != 4) continue;
        final bomb = [
          for (var suit = 0; suit < 4; suit++) Card((rank - 2) * 4 + suit),
        ];
        for (final card in bomb) {
          marks[card.id] = true;
        }
        bombs.add(bomb);
      }
    }
    for (final card in hand) {
      if (card.isSuited) {
        if (inBomb != null && inBomb[card.id]) continue;
        byRank[card.rank].add(card);
        counts[card.rank]++;
      } else if (card == Card.mahJong) {
        byRank[1].add(card);
        counts[1]++;
      } else if (card == Card.dog) {
        dog = true;
      } else if (card == Card.phoenix) {
        phoenix = true;
      } else {
        dragon = true;
      }
    }
  }

  /// The cards of each rank that are in no bomb. Index 1 holds the Mah
  /// Jong, 2 to 14 the suit cards.
  final List<List<Card>> byRank = List.generate(15, (_) => <Card>[]);

  /// The length of each list of [byRank]. Index 15 stays 0.
  final List<int> counts = List<int>.filled(16, 0);

  /// The bombs, each with its cards ordered by id.
  final List<List<Card>> bombs = [];

  bool dog = false;
  bool phoenix = false;
  bool dragon = false;
}

/// A play that the bot can make on the open trick.
final class _Option {
  const _Option(this.cards, this.combination);

  final List<Card> cards;
  final Combination combination;
}

/// The reading of one seat view: what the bot works out for one request.
final class _Thinker {
  _Thinker(this.view, this.numbers)
    : seat = view.seat,
      shape = _Shape(view.hand),
      _p = numbers.params {
    // The cards that every seat saw: the finished tricks and the open one.
    final gone = List<int>.filled(15, 0);
    var dragonGone = false;
    var phoenixGone = false;
    void see(List<Card> cards) {
      for (final card in cards) {
        if (card.isSuited) {
          gone[card.rank]++;
        } else if (card == Card.dragon) {
          dragonGone = true;
        } else if (card == Card.phoenix) {
          phoenixGone = true;
        }
      }
    }

    for (final trick in view.tricks) {
      for (final play in trick.plays) {
        see(play.combination.cards);
      }
    }
    for (final play in view.trick) {
      see(play.combination.cards);
    }
    var holdsDragon = false;
    var holdsPhoenix = false;
    for (final card in view.hand) {
      if (card.isSuited) {
        gone[card.rank]++;
      } else if (card == Card.dragon) {
        holdsDragon = true;
      } else if (card == Card.phoenix) {
        holdsPhoenix = true;
      }
    }
    final dragonOut = !dragonGone && !holdsDragon;
    final phoenixOut = !phoenixGone && !holdsPhoenix;
    _phoenixStrength = dragonOut ? _p.phoenixUnderDragon : _p.phoenixStrength;

    // The chances of a single, a pair and a triple of each rank, from the
    // cards of the higher ranks that are in the hands of the other seats.
    var higher = (dragonOut ? 1 : 0) + (phoenixOut ? 1 : 0);
    var pair = phoenixOut ? _p.phoenixPairOdds : 1.0;
    var triple = 1.0;
    final singleOdds = numbers.singleOdds;
    final pairOdds = numbers.pairOdds;
    final tripleOdds = numbers.tripleOdds;
    for (var rank = Card.aceRank; rank >= 2; rank--) {
      _single[rank] = singleOdds[higher];
      _pair[rank] = pair;
      _triple[rank] = triple;
      final out = 4 - gone[rank];
      higher += out;
      pair *= pairOdds[out];
      triple *= tripleOdds[out];
    }
  }

  final SeatView view;
  final _Numbers numbers;
  final int seat;
  final _Shape shape;

  /// The parameters of [numbers].
  final HeuristicParams _p;

  /// The chance to win a trick with a single, a pair and a triple of each
  /// rank. A single of rank 0 or 1 never wins.
  final List<double> _single = List<double>.filled(16, 0);
  final List<double> _pair = List<double>.filled(16, 0);
  final List<double> _triple = List<double>.filled(16, 0);
  late final double _phoenixStrength;

  // Scratch lists of the cost function.
  final List<int> _work = List<int>.filled(16, 0);
  final List<int> _rest = List<int>.filled(16, 0);
  final List<int> _pairRanks = List<int>.filled(8, 0);
  final List<int> _tripleRanks = List<int>.filled(8, 0);
  final List<int> _singleRanks = List<int>.filled(16, 0);

  int get _partner => partnerOf(seat);

  /// True when the partner has called and no seat has finished: the bot
  /// must not finish before its partner.
  bool get _partnerCallLive =>
      view.calls[_partner] != TichuCall.none && view.finishOrder.isEmpty;

  /// The fewest cards in the hand of an opponent that still plays, or 14.
  int get _fewestOpponentCards {
    var fewest = 14;
    for (final opponent in [nextSeat(seat), (seat + 3) % seatCount]) {
      final count = view.cardCounts[opponent];
      if (count > 0 && count < fewest) fewest = count;
    }
    return fewest;
  }

  double _fullHouseStrength(int rank) =>
      _triple[rank] + (1 - _triple[rank]) * _p.fullHousePair;

  // -------------------------------------------------------------------------
  // The cost of a hand

  /// The cost of the hand of [shape] with its bombs.
  double get _handCost =>
      _cost(shape.counts, shape.phoenix, shape.dragon, shape.dog) -
      _p.bombValue * shape.bombs.length;

  /// The cost of a hand with [counts] cards of each rank and the named
  /// special cards, with no bombs: the lower, the better. With [groups] the
  /// function also lists the combinations that it split the hand into.
  double _cost(
    List<int> counts,
    bool phoenix,
    bool dragon,
    bool dog, [
    List<_Group>? groups,
  ]) {
    final work = _work;
    for (var rank = 0; rank < 16; rank++) {
      work[rank] = counts[rank];
    }
    var total = 0.0;
    if (dragon) {
      total += _p.groupCost - 2;
      groups?.add(const _Group(_Kind.dragon, 1, high: 15));
    }
    if (dog) {
      total += _p.dogCost;
      groups?.add(const _Group(_Kind.dog, 0));
    }

    // Straights: each run of 5 or more ranks, without the pairs and triples
    // at its ends. A straight stays when the hand is better with it.
    double? sets;
    var rank = 1;
    while (rank <= Card.aceRank) {
      if (work[rank] == 0) {
        rank++;
        continue;
      }
      var low = rank;
      while (rank <= Card.aceRank && work[rank] > 0) {
        rank++;
      }
      var high = rank - 1;
      if (high - low < 4) continue;
      while (high - low > 4) {
        if (work[low] >= 2) {
          low++;
        } else if (work[high] >= 2) {
          high--;
        } else {
          break;
        }
      }
      sets ??= _sets(work, phoenix, null);
      for (var r = low; r <= high; r++) {
        work[r]--;
      }
      final strength = numbers.straightStrength(high - low + 1, high);
      final straight = _p.groupCost - 2 * strength;
      final without = _sets(work, phoenix, null);
      if (straight + without < sets) {
        total += straight;
        sets = without;
        groups?.add(_Group(_Kind.straight, strength, high: high, low: low));
      } else {
        for (var r = low; r <= high; r++) {
          work[r]++;
        }
      }
    }
    if (sets == null || groups != null) sets = _sets(work, phoenix, groups);
    return total + sets;
  }

  /// The cost of the cards of [work] as singles, pairs, triples, full
  /// houses and pair sequences, with the Phoenix.
  double _sets(List<int> work, bool phoenix, List<_Group>? groups) {
    var sum = 0.0;
    if (work[1] > 0) {
      sum += _p.groupCost;
      groups?.add(const _Group(_Kind.single, 0, high: 1));
    }
    var pairs = 0;
    var triples = 0;
    var singles = 0;
    var runStart = 0;
    // Rank 15 holds no card and ends an open run of pairs.
    for (var rank = 2; rank <= 15; rank++) {
      final count = work[rank];
      if (count == 2) {
        if (runStart == 0) runStart = rank;
        continue;
      }
      if (runStart != 0) {
        final length = rank - runStart;
        if (length >= 2) {
          final strength = numbers.pairSequenceStrength(length, rank - 1);
          sum += _p.groupCost - 2 * strength;
          groups?.add(
            _Group(_Kind.pairSequence, strength, high: rank - 1, low: runStart),
          );
        } else {
          _pairRanks[pairs++] = runStart;
        }
        runStart = 0;
      }
      if (count == 1) {
        _singleRanks[singles++] = rank;
      } else if (count >= 3) {
        _tripleRanks[triples++] = rank;
      }
    }

    // A triple takes the lowest pair that wins little: a full house.
    var pair = 0;
    for (var i = 0; i < triples; i++) {
      final rank = _tripleRanks[i];
      if (pair < pairs && _pair[_pairRanks[pair]] < _p.fullHousePairLimit) {
        final strength = _fullHouseStrength(rank);
        sum += _p.groupCost - 2 * strength;
        groups?.add(
          _Group(
            _Kind.fullHouse,
            strength,
            high: rank,
            other: _pairRanks[pair],
          ),
        );
        pair++;
      } else {
        sum += _p.groupCost - 2 * _triple[rank];
        groups?.add(_Group(_Kind.triple, _triple[rank], high: rank));
      }
    }
    for (; pair < pairs; pair++) {
      final rank = _pairRanks[pair];
      sum += _p.groupCost - 2 * _pair[rank];
      groups?.add(_Group(_Kind.pair, _pair[rank], high: rank));
    }

    // The Phoenix is a single, or the second card of the pair that helps
    // the hand most.
    var phoenixRank = 0;
    if (phoenix) {
      final alone = _p.groupCost - 2 * _phoenixStrength;
      var best = 0.0;
      for (var i = 0; i < singles; i++) {
        final rank = _singleRanks[i];
        // The pair in place of the two singles.
        final gain = 2 * (_single[rank] - _pair[rank]) - alone;
        if (gain < best) {
          best = gain;
          phoenixRank = rank;
        }
      }
      sum += alone + best;
      if (phoenixRank == 0) {
        groups?.add(_Group(_Kind.phoenix, _phoenixStrength));
      }
    }
    for (var i = 0; i < singles; i++) {
      final rank = _singleRanks[i];
      sum += _p.groupCost - 2 * _single[rank];
      if (rank == phoenixRank) {
        groups?.add(
          _Group(_Kind.pair, _pair[rank], high: rank, withPhoenix: true),
        );
      } else {
        groups?.add(_Group(_Kind.single, _single[rank], high: rank));
      }
    }
    return sum;
  }

  /// The cards of [group] in the hand.
  List<Card> _cardsOf(_Group group) {
    final byRank = shape.byRank;
    return switch (group.kind) {
      _Kind.single => [byRank[group.high][0]],
      _Kind.dog => const [Card.dog],
      _Kind.phoenix => const [Card.phoenix],
      _Kind.dragon => const [Card.dragon],
      _Kind.pair =>
        group.withPhoenix
            ? [byRank[group.high][0], Card.phoenix]
            : byRank[group.high].sublist(0, 2),
      _Kind.triple => byRank[group.high].sublist(0, 3),
      _Kind.fullHouse => [
        ...byRank[group.high].sublist(0, 3),
        ...byRank[group.other].sublist(0, 2),
      ],
      _Kind.straight => [
        for (var rank = group.low; rank <= group.high; rank++) byRank[rank][0],
      ],
      _Kind.pairSequence => [
        for (var rank = group.low; rank <= group.high; rank++) ...[
          byRank[rank][0],
          byRank[rank][1],
        ],
      ],
      _Kind.bomb => group.cards!,
    };
  }

  /// The cost of the hand after the play of [cards], which are in no bomb.
  double _costAfter(List<Card> cards) {
    final rest = _rest;
    final counts = shape.counts;
    for (var rank = 0; rank < 16; rank++) {
      rest[rank] = counts[rank];
    }
    var phoenix = shape.phoenix;
    var dragon = shape.dragon;
    var dog = shape.dog;
    for (final card in cards) {
      if (card.isSuited) {
        rest[card.rank]--;
      } else if (card == Card.mahJong) {
        rest[1]--;
      } else if (card == Card.phoenix) {
        phoenix = false;
      } else if (card == Card.dragon) {
        dragon = false;
      } else {
        dog = false;
      }
    }
    return _cost(rest, phoenix, dragon, dog) -
        _p.bombValue * shape.bombs.length;
  }

  /// The cost of the hand after the play of any [cards] of it.
  double _costAfterAny(List<Card> cards) {
    final rest = [
      for (final card in view.hand)
        if (!cards.contains(card)) card,
    ];
    final after = _Shape(rest);
    return _cost(after.counts, after.phoenix, after.dragon, after.dog) -
        _p.bombValue * after.bombs.length;
  }

  /// The chance that [combination] wins the trick when it lies on [top].
  double _strengthOf(Combination combination, Combination? top) {
    final rank = combination.rank2 ~/ 2;
    return switch (combination.type) {
      CombinationType.single =>
        combination.isDragon
            ? 1
            : _single[combination.playedOn(top).rank2 ~/ 2],
      CombinationType.dog => 0,
      CombinationType.pair => _pair[rank],
      CombinationType.triple => _triple[rank],
      CombinationType.fullHouse => _fullHouseStrength(rank),
      CombinationType.straight => numbers.straightStrength(
        combination.length,
        rank,
      ),
      CombinationType.pairSequence => numbers.pairSequenceStrength(
        combination.length ~/ 2,
        rank,
      ),
      CombinationType.fourOfAKind || CombinationType.straightFlush => 1,
    };
  }

  // -------------------------------------------------------------------------
  // Tichu and the exchange

  /// True when the hand is good enough for a Tichu call. [early] is the
  /// call request before the exchange.
  bool wantsTichu({required bool early}) {
    if (view.calls[_partner] != TichuCall.none) return false;
    if (view.finishOrder.isNotEmpty) return false;
    var opponentCalled = false;
    for (var other = 0; other < seatCount; other++) {
      if (other == seat) continue;
      // A seat that has played many cards is ahead.
      if (view.cardCounts[other] < _p.tichuFewestCards) return false;
      if (other != _partner && view.calls[other] != TichuCall.none) {
        opponentCalled = true;
      }
    }
    final limit = early
        ? _p.earlyTichuLimit
        : opponentCalled
        ? _p.contestedTichuLimit
        : _p.tichuLimit;
    return _handCost <= limit;
  }

  /// The exchange cards: the two cards that the hand misses least for the
  /// opponents, and a card for the partner.
  Move exchange() {
    final counts = [...shape.counts];
    var dog = shape.dog;
    final partnerCalled = view.calls[_partner] != TichuCall.none;
    final called = view.calls[seat] != TichuCall.none;
    final given = <Card>[];

    // The card whose loss leaves the best hand. A high card also helps the
    // seat that gets it, so each rank adds a little to the cost.
    Card? weakest({required bool withDog}) {
      Card? best;
      var bestCost = double.infinity;
      if (dog && withDog) {
        bestCost = _cost(counts, shape.phoenix, shape.dragon, false);
        best = Card.dog;
      }
      for (var rank = 2; rank <= Card.aceRank; rank++) {
        if (counts[rank] == 0) continue;
        counts[rank]--;
        final cost =
            _cost(counts, shape.phoenix, shape.dragon, dog) +
            _p.exchangeRankCost * rank;
        counts[rank]++;
        if (cost < bestCost) {
          bestCost = cost;
          best = shape.byRank[rank][counts[rank] - 1];
        }
      }
      return best;
    }

    // Takes [card] out of the hand that the next choice sees.
    void give(Card? card) {
      if (card == null) return;
      given.add(card);
      if (card == Card.dog) {
        dog = false;
      } else if (card.isSuited && shape.byRank[card.rank].contains(card)) {
        counts[card.rank]--;
      }
    }

    // The Dog stays when the partner has called: it gives the partner the
    // lead.
    final forOpponents = <Card>[];
    for (var i = 0; i < 2; i++) {
      final card = weakest(withDog: !partnerCalled);
      if (card == null) break;
      forOpponents.add(card);
      give(card);
    }

    Card? forPartner;
    if (partnerCalled) {
      // The best card for a partner that has called.
      if (shape.dragon) {
        forPartner = Card.dragon;
      } else if (shape.phoenix) {
        forPartner = Card.phoenix;
      }
    } else if (called ||
        _cost(counts, shape.phoenix, shape.dragon, dog) -
                _p.bombValue * shape.bombs.length <=
            _p.tichuLimit + _p.exchangeKeepMargin) {
      // A hand that can win the round keeps its high cards.
      forPartner = weakest(withDog: false);
    }
    if (forPartner == null) {
      // The highest card that is alone in its rank, else the highest card.
      for (var rank = Card.aceRank; rank >= 2 && forPartner == null; rank--) {
        if (counts[rank] == 1) forPartner = shape.byRank[rank][0];
      }
      for (var rank = Card.aceRank; rank >= 2 && forPartner == null; rank--) {
        if (counts[rank] > 0) forPartner = shape.byRank[rank][counts[rank] - 1];
      }
    }
    give(forPartner);

    // A hand of bombs and special cards: any cards, the weakest first. The
    // opponents get theirs before the partner.
    if (given.length < 3) {
      final others =
          [
            for (final card in view.hand)
              if (!given.contains(card)) card,
          ]..sort(
            (a, b) => a.strength != b.strength
                ? a.strength - b.strength
                : a.id - b.id,
          );
      var next = 0;
      while (forOpponents.length < 2) {
        forOpponents.add(others[next++]);
      }
      forPartner ??= others[next];
    }
    // The order of an exchange: next seat, partner, previous seat.
    return ExchangeCards([forOpponents[0], forPartner!, forOpponents[1]]);
  }

  // -------------------------------------------------------------------------
  // Plays

  /// The move of the seat at turn.
  Move atTurn() {
    final top = view.trick.isEmpty ? null : view.trick.last.combination;
    final wish = view.wish;
    if (wish != null &&
        view.hand.any((card) => card.isSuited && card.rank == wish)) {
      final bound = _fulfilWish(top);
      if (bound != null) return bound;
    }
    return top == null ? _lead() : _answer(top);
  }

  /// The play when the open wish binds the seat, else null. The engine
  /// lists the plays that fulfil the wish.
  Move? _fulfilWish(Combination? top) {
    final moves = legalMovesInView(view);
    PlayCards? best;
    var bestScore = double.infinity;
    for (final move in moves) {
      // A pass is legal: the wish does not bind.
      if (move is Pass) return null;
      if (move is! PlayCards || move.wish != null || move.phoenixAs != null) {
        continue;
      }
      final combination = classify(move.cards);
      if (combination == null) continue;
      // The play that ends the hand comes first, or last while the call of
      // the partner is open.
      final score = move.cards.length == view.hand.length
          ? (_partnerCallLive ? double.maxFinite : double.negativeInfinity)
          : _costAfterAny(move.cards) - _strengthOf(combination, top);
      if (score < bestScore) {
        bestScore = score;
        best = move;
      }
    }
    return best ?? moves.firstWhere((move) => move is PlayCards);
  }

  /// A play of [cards]. The Mah Jong comes with a wish.
  Move _play(List<Card> cards) => PlayCards(
    cards,
    wish: cards.contains(Card.mahJong) ? _wishedRank() : null,
  );

  /// The wish: the highest rank that the bot does not hold, so that an
  /// opponent must give a high card for the Mah Jong. The lowest such rank
  /// when the partner has called: the partner keeps its high cards.
  int? _wishedRank() {
    final held = List<bool>.filled(15, false);
    for (final card in view.hand) {
      if (card.isSuited) held[card.rank] = true;
    }
    if (_partnerCallLive) {
      for (var rank = 2; rank <= Card.aceRank; rank++) {
        if (!held[rank]) return rank;
      }
    } else {
      for (var rank = Card.aceRank; rank >= 2; rank--) {
        if (!held[rank]) return rank;
      }
    }
    return null;
  }

  /// The lead of a trick.
  Move _lead() {
    final hand = view.hand;
    final protect = _partnerCallLive;
    // The whole hand in one play: the seat finishes.
    final whole = classify(hand);
    if (whole != null || hand.length == 1) {
      if (!protect || hand.length == 1) return PlayCards(hand);
      // The partner has called and must finish first: one card only, even
      // from a bomb. It is the one case in which the bot breaks a bomb.
      var lowest = hand.first;
      for (final card in hand) {
        if (card.strength < lowest.strength) lowest = card;
      }
      return _play([lowest]);
    }

    final groups = <_Group>[];
    _cost(shape.counts, shape.phoenix, shape.dragon, shape.dog, groups);
    for (final bomb in shape.bombs) {
      groups.add(_Group(_Kind.bomb, 1, cards: bomb));
    }
    // On a lead the Phoenix is the lowest single but one, and the Dog wins
    // nothing.
    double onLead(_Group group) =>
        group.kind == _Kind.phoenix ? 0 : group.strength;
    var losers = 0;
    for (final group in groups) {
      if (onLead(group) < _p.winner) losers++;
    }

    _Group? pick;
    if (losers <= 1 && losers < groups.length) {
      // The hand goes out when its winners hold: the winners first, the
      // surest first, a bomb last.
      var bestKey = double.negativeInfinity;
      for (final group in groups) {
        final strength = onLead(group);
        if (strength < _p.winner) continue;
        final key = group.kind == _Kind.bomb ? 0.0 : strength;
        if (key > bestKey) {
          bestKey = key;
          pick = group;
        }
      }
    } else {
      // The combinations that lose, the lowest first. The Dog first while
      // the partner plays: the lead stays in the team.
      final partnerPlays = view.cardCounts[_partner] > 0;
      final opponentAtOne = _fewestOpponentCards == 1;
      var bestKey = double.infinity;
      for (final group in groups) {
        final strength = onLead(group);
        if (strength >= _p.winner) continue;
        double key;
        if (group.kind == _Kind.dog) {
          key = partnerPlays ? -1 : 500;
        } else if (group.kind == _Kind.phoenix) {
          key = 400;
        } else if (opponentAtOne && group.isSingleCard) {
          // An opponent with one card left: no low single.
          key = 300 - group.high.toDouble();
        } else {
          key = strength * 10 + group.high * _p.leadRankWeight;
        }
        if (key < bestKey) {
          bestKey = key;
          pick = group;
        }
      }
    }
    return _play(_cardsOf(pick ?? groups.first));
  }

  /// The answer to the open trick with the top play [top].
  Move _answer(Combination top) {
    final owner = view.trick.last.seat;
    final handSize = view.hand.length;
    final protect = _partnerCallLive;
    final options = _optionsOn(top);

    if (owner == _partner) {
      // The partner holds the trick: a play only to finish.
      if (!protect) {
        for (final option in options) {
          if (option.cards.length == handSize) return PlayCards(option.cards);
        }
        for (final bomb in shape.bombs) {
          if (bomb.length == handSize && _beats(bomb, top)) {
            return PlayCards(bomb);
          }
        }
      }
      return const Pass();
    }

    // What the trick is worth: the lead, more when an opponent is about to
    // finish or has called, and the points on the table.
    var points = 0;
    for (final play in view.trick) {
      for (final card in play.combination.cards) {
        points += card.points;
      }
    }
    final fewest = _fewestOpponentCards;
    var worth = 1.0;
    if (fewest <= 3) worth += (4 - fewest) * _p.nearEndWorth;
    if (view.calls[owner] != TichuCall.none && view.finishOrder.isEmpty) {
      worth += _p.callWorth;
    }
    if (points > 0) worth += points * _p.pointWorth;

    _Option? best;
    var bestScore = _handCost + _p.passMargin + (worth - 1) * _p.passWorth;
    for (final option in options) {
      if (option.cards.length == handSize) {
        if (protect) continue;
        return PlayCards(option.cards);
      }
      final strength = _strengthOf(option.combination, top);
      var score = _costAfter(option.cards) - strength * worth;
      // The Dragon trick goes to an opponent with its points.
      if (option.combination.isDragon && points > 0) {
        score += points * _p.dragonPointCost;
      }
      if (score < bestScore) {
        bestScore = score;
        best = option;
      }
    }
    if (best != null) return _play(best.cards);
    return _bombOn(top, owner, points) ?? const Pass();
  }

  bool _beats(List<Card> cards, Combination top) {
    final combination = classify(cards);
    return combination != null && beats(combination, top);
  }

  /// The plays of the hand that beat [top], without the bombs and without
  /// the cards of a bomb.
  List<_Option> _optionsOn(Combination top) {
    final options = <_Option>[];
    final byRank = shape.byRank;
    final phoenix = shape.phoenix;
    void add(List<Card> cards) {
      final combination = classify(cards);
      if (combination != null && beats(combination, top)) {
        options.add(_Option(cards, combination));
      }
    }

    final topRank = top.rank2 ~/ 2;
    switch (top.type) {
      case CombinationType.single:
        if (top.isDragon) break;
        for (var rank = topRank + 1; rank <= Card.aceRank; rank++) {
          if (byRank[rank].isNotEmpty) add([byRank[rank][0]]);
        }
        if (phoenix) add(const [Card.phoenix]);
        if (shape.dragon) add(const [Card.dragon]);
      case CombinationType.pair:
        for (var rank = topRank + 1; rank <= Card.aceRank; rank++) {
          final cards = byRank[rank];
          if (cards.length >= 2) {
            add(cards.sublist(0, 2));
          } else if (cards.length == 1 && phoenix) {
            add([cards[0], Card.phoenix]);
          }
        }
      case CombinationType.triple:
        for (var rank = topRank + 1; rank <= Card.aceRank; rank++) {
          final cards = byRank[rank];
          if (cards.length >= 3) {
            add(cards.sublist(0, 3));
          } else if (cards.length == 2 && phoenix) {
            add([...cards, Card.phoenix]);
          }
        }
      case CombinationType.fullHouse:
        for (var rank = topRank + 1; rank <= Card.aceRank; rank++) {
          final cards = byRank[rank];
          final List<Card> triple;
          if (cards.length >= 3) {
            triple = cards.sublist(0, 3);
          } else if (cards.length == 2 && phoenix) {
            triple = [...cards, Card.phoenix];
          } else {
            continue;
          }
          final phoenixFree = phoenix && cards.length >= 3;
          for (var other = 2; other <= Card.aceRank; other++) {
            if (other == rank) continue;
            final pair = byRank[other];
            if (pair.length >= 2) {
              add([...triple, pair[0], pair[1]]);
            } else if (pair.length == 1 && phoenixFree) {
              add([...triple, pair[0], Card.phoenix]);
            }
          }
        }
      case CombinationType.straight:
        final length = top.length;
        for (var high = topRank + 1; high <= Card.aceRank; high++) {
          final low = high - length + 1;
          if (low < 1) continue;
          var missing = 0;
          var missingRank = 0;
          for (var rank = low; rank <= high; rank++) {
            if (byRank[rank].isEmpty) {
              missing++;
              missingRank = rank;
            }
          }
          if (missing == 0) {
            add([for (var rank = low; rank <= high; rank++) byRank[rank][0]]);
          } else if (missing == 1 && phoenix && missingRank >= 2) {
            add([
              for (var rank = low; rank <= high; rank++)
                if (rank != missingRank) byRank[rank][0],
              Card.phoenix,
            ]);
          }
        }
      case CombinationType.pairSequence:
        final pairs = top.length ~/ 2;
        for (var high = topRank + 1; high <= Card.aceRank; high++) {
          final low = high - pairs + 1;
          if (low < 2) continue;
          var short = 0;
          var empty = false;
          for (var rank = low; rank <= high; rank++) {
            final count = byRank[rank].length;
            if (count == 0) empty = true;
            if (count == 1) short++;
          }
          if (empty || short > (phoenix ? 1 : 0)) continue;
          add([
            for (var rank = low; rank <= high; rank++) ...[
              byRank[rank][0],
              if (byRank[rank].length >= 2) byRank[rank][1],
            ],
            if (short == 1) Card.phoenix,
          ]);
        }
      case CombinationType.dog ||
          CombinationType.fourOfAKind ||
          CombinationType.straightFlush:
        break;
    }
    return options;
  }

  // -------------------------------------------------------------------------
  // Bombs

  /// A bomb of a seat that is not at turn, or null.
  Move? bombOutOfTurn() {
    if (view.trick.isEmpty || shape.bombs.isEmpty) return null;
    final top = view.trick.last;
    var points = 0;
    for (final play in view.trick) {
      for (final card in play.combination.cards) {
        points += card.points;
      }
    }
    return _bombOn(top.combination, top.seat, points);
  }

  /// The lowest bomb that beats [top] of the seat [owner], when the trick
  /// is worth a bomb: it holds many points, or an opponent is about to
  /// finish or has called, or the bomb lets the bot finish.
  Move? _bombOn(Combination top, int owner, int points) {
    if (shape.bombs.isEmpty) return null;
    if (teamOf(owner) == teamOf(seat)) return null;
    Combination? lowest;
    for (final cards in shape.bombs) {
      final bomb = classify(cards);
      if (bomb == null || !beats(bomb, top)) continue;
      if (lowest == null || beats(lowest, bomb)) lowest = bomb;
    }
    if (lowest == null) return null;
    final rest = view.hand.length - lowest.length;
    if (rest == 0) {
      return _partnerCallLive ? null : PlayCards(lowest.cards);
    }
    final ownerCards = view.cardCounts[owner];
    final ownerCalled =
        view.calls[owner] != TichuCall.none && view.finishOrder.isEmpty;
    var wanted =
        points >= _p.bombPoints ||
        (ownerCards >= 1 && ownerCards <= _p.bombOwnerCards) ||
        (ownerCalled && ownerCards <= _p.bombCalledCards);
    if (!wanted && !_partnerCallLive) {
      // The bomb wins the trick, and the rest of the hand is one play.
      final others = [
        for (final card in view.hand)
          if (!lowest.cards.contains(card)) card,
      ];
      wanted = classify(others) != null;
    }
    return wanted ? PlayCards(lowest.cards) : null;
  }
}

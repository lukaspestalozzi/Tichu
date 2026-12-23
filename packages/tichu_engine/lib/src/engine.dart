import 'card.dart';
import 'combination.dart';
import 'game_state.dart';
import 'move.dart';
import 'rng.dart';
import 'seat_view.dart';

/// Starts a match: deals the first 8 cards of round 0 to each seat.
GameState newGame(MatchSetup setup) => GameState(
  setup: setup,
  phase: Phase.grandTichu,
  hands: _freeze2([
    for (final hand in _deal(setup.seed, 0)) hand.sublist(0, 8)..sort(),
  ]),
);

/// Applies [move] of [seat] to [state].
///
/// Returns [Accepted] with the next game state, or [Rejected] with a reason
/// code. [state] is never changed. A move is accepted exactly when
/// [legalMoves] lists it for the seat.
ApplyResult apply(GameState state, int seat, Move move) {
  if (seat < 0 || seat >= seatCount) {
    return const Rejected(RejectReason.invalidSeat);
  }
  return switch (move) {
    GrandTichuDecision() => _grandTichu(state, seat, move),
    CallTichu() => _callTichu(state, seat),
    ExchangeCards() => _exchange(state, seat, move),
    PlayCards() => _play(state, seat, move),
    Pass() => _pass(state, seat),
    GiveDragonTrick() => _giveDragonTrick(state, seat, move),
    StartNextRound() => _startNextRound(state, seat),
  };
}

/// The seats that must act before the match can go on: the seats with no
/// Grand Tichu answer, the seats with no exchange, the seat at turn, the
/// seat that gives the Dragon trick away, or the seats that are not ready
/// for the next round. Empty at the end of the match.
List<int> seatsToAct(GameState state) => switch (state.phase) {
  Phase.grandTichu => [
    for (var seat = 0; seat < seatCount; seat++)
      if (!state.grandTichuDecided[seat]) seat,
  ],
  Phase.exchange => [
    for (var seat = 0; seat < seatCount; seat++)
      if (state.exchanges[seat] == null) seat,
  ],
  Phase.playing || Phase.dragonGift => [state.turn!],
  Phase.roundEnd => [
    for (var seat = 0; seat < seatCount; seat++)
      if (!state.readyForNextRound[seat]) seat,
  ],
  Phase.matchEnd => const [],
};

/// Lists every move that [apply] accepts from [seat] in [state].
///
/// The list also holds the optional moves of a seat that need not act: a
/// Tichu call and a bomb out of turn. Plays go by card identity. A play that
/// holds the Mah Jong appears once with no wish and once for each wish.
/// At the end of a round the list holds `StartNextRound` for a seat that is
/// not ready. At the end of the match the list is empty.
List<Move> legalMoves(GameState state, int seat) {
  if (seat < 0 || seat >= seatCount) return const [];
  return _legalMoves(
    phase: state.phase,
    seat: seat,
    hand: state.hands[seat],
    grandTichuDecided: state.grandTichuDecided[seat],
    call: state.calls[seat],
    exchanged: state.exchanges[seat] != null,
    exchangeStarted: state.exchanges.any((cards) => cards != null),
    top: state.topPlay?.combination,
    turn: state.turn,
    wish: state.wish,
    ready: state.readyForNextRound[seat],
  );
}

/// Lists the legal moves of the seat of [view] from the view alone.
///
/// The list equals `legalMoves(state, view.seat)` for the game state that
/// the view was built from, move for move. A bot gets a seat view and no
/// game state, and lists its moves with this function.
List<Move> legalMovesInView(SeatView view) => _legalMoves(
  phase: view.phase,
  seat: view.seat,
  hand: view.hand,
  grandTichuDecided: view.grandTichuDecided[view.seat],
  call: view.calls[view.seat],
  exchanged: view.exchanged[view.seat],
  exchangeStarted: view.exchanged.contains(true),
  top: view.trick.isEmpty ? null : view.trick.last.combination,
  turn: view.turn,
  wish: view.wish,
  ready: view.readyForNextRound[view.seat],
);

/// The legal moves of [seat], from the facts that the seat itself may see.
List<Move> _legalMoves({
  required Phase phase,
  required int seat,
  required List<Card> hand,
  required bool grandTichuDecided,
  required TichuCall call,
  required bool exchanged,
  required bool exchangeStarted,
  required Combination? top,
  required int? turn,
  required int? wish,
  required bool ready,
}) {
  final mayCallTichu = call == TichuCall.none && hand.length == 14;
  final moves = <Move>[];
  switch (phase) {
    case Phase.grandTichu:
      if (!grandTichuDecided) {
        moves
          ..add(const GrandTichuDecision(false))
          ..add(const GrandTichuDecision(true));
      }
    case Phase.exchange:
      // No call while some seats have given their cards and some have not.
      if (mayCallTichu && !exchangeStarted) moves.add(const CallTichu());
      if (!exchanged) {
        for (final next in hand) {
          for (final partner in hand) {
            if (partner == next) continue;
            for (final previous in hand) {
              if (previous == next || previous == partner) continue;
              moves.add(ExchangeCards([next, partner, previous]));
            }
          }
        }
      }
    case Phase.playing:
      if (mayCallTichu) moves.add(const CallTichu());
      final options = _playOptionsFor(hand, top, seat == turn, wish);
      if (options.canPass) moves.add(const Pass());
      for (final combination in options.plays) {
        final phoenixAs = combination.phoenixAs;
        moves.add(PlayCards(combination.cards, phoenixAs: phoenixAs));
        if (combination.cards.contains(Card.mahJong)) {
          for (var wished = 2; wished <= Card.aceRank; wished++) {
            moves.add(
              PlayCards(combination.cards, phoenixAs: phoenixAs, wish: wished),
            );
          }
        }
      }
    case Phase.dragonGift:
      if (mayCallTichu) moves.add(const CallTichu());
      if (seat == turn) {
        moves
          ..add(GiveDragonTrick(nextSeat(seat)))
          ..add(GiveDragonTrick((seat + 3) % seatCount));
      }
    case Phase.roundEnd:
      if (!ready) moves.add(const StartNextRound());
    case Phase.matchEnd:
      break;
  }
  return moves;
}

/// The move that the table plays for a seat that gives no move in time.
///
/// - Grand Tichu: decline.
/// - Exchange: the 3 weakest cards (see [Card.strength]).
/// - At turn: a pass when a pass is legal, else the legal play with the
///   fewest cards and then the lowest rank, with no wish.
/// - Dragon trick: to the next seat in play order.
/// - End of a round: ready for the next round.
///
/// [seat] must be one of [seatsToAct]. [apply] accepts the returned move.
Move fallbackMove(GameState state, int seat) {
  if (!seatsToAct(state).contains(seat)) {
    throw ArgumentError.value(seat, 'seat', 'need not act');
  }
  switch (state.phase) {
    case Phase.grandTichu:
      return const GrandTichuDecision(false);
    case Phase.exchange:
      final hand = [...state.hands[seat]]..sort(_byStrength);
      return ExchangeCards(hand.sublist(0, 3));
    case Phase.playing:
      final options = _playOptions(state, seat);
      if (options.canPass) return const Pass();
      var best = options.plays.first;
      for (final play in options.plays) {
        if (_compareForFallback(play, best) < 0) best = play;
      }
      return PlayCards(best.cards, phoenixAs: best.phoenixAs);
    case Phase.dragonGift:
      return GiveDragonTrick(nextSeat(seat));
    case Phase.roundEnd:
      return const StartNextRound();
    case Phase.matchEnd:
      throw StateError('unreachable: no seat acts at the end of a match');
  }
}

// ---------------------------------------------------------------------------
// Deal

/// The 14 cards of each seat for one round, in the order of the deal. The
/// first 8 cards of a seat are the cards that it sees before "Grand Tichu?".
List<List<Card>> _deal(int seed, int roundIndex) {
  final deck = fullDeck();
  Rng.forRound(seed, roundIndex).shuffle(deck);
  return [
    for (var seat = 0; seat < seatCount; seat++)
      deck.sublist(seat * 14, seat * 14 + 14),
  ];
}

// ---------------------------------------------------------------------------
// Grand Tichu, Tichu and the exchange

ApplyResult _grandTichu(GameState state, int seat, GrandTichuDecision move) {
  if (state.phase != Phase.grandTichu) return _wrongPhase;
  if (state.grandTichuDecided[seat]) {
    return const Rejected(RejectReason.alreadyDecided);
  }
  final decided = _replace(state.grandTichuDecided, seat, true);
  final calls = move.call
      ? _replace(state.calls, seat, TichuCall.grandTichu)
      : state.calls;
  if (decided.contains(false)) {
    return Accepted(state.copyWith(grandTichuDecided: decided, calls: calls));
  }
  // Every seat has answered: each seat gets its 6 other cards.
  return Accepted(
    state.copyWith(
      grandTichuDecided: decided,
      calls: calls,
      phase: Phase.exchange,
      hands: _freeze2([
        for (final hand in _deal(state.setup.seed, state.roundIndex))
          hand..sort(),
      ]),
    ),
  );
}

ApplyResult _callTichu(GameState state, int seat) {
  if (state.phase != Phase.exchange &&
      state.phase != Phase.playing &&
      state.phase != Phase.dragonGift) {
    return _wrongPhase;
  }
  if (state.calls[seat] != TichuCall.none) {
    return const Rejected(RejectReason.tichuAlreadyCalled);
  }
  if (state.hands[seat].length != 14) {
    return const Rejected(RejectReason.tichuTooLate);
  }
  if (state.phase == Phase.exchange &&
      state.exchanges.any((cards) => cards != null)) {
    return const Rejected(RejectReason.tichuDuringExchange);
  }
  return Accepted(
    state.copyWith(calls: _replace(state.calls, seat, TichuCall.tichu)),
  );
}

ApplyResult _exchange(GameState state, int seat, ExchangeCards move) {
  if (state.phase != Phase.exchange) return _wrongPhase;
  if (state.exchanges[seat] != null) {
    return const Rejected(RejectReason.alreadyExchanged);
  }
  final cards = move.cards;
  if (cards.length != 3 ||
      cards[0] == cards[1] ||
      cards[0] == cards[2] ||
      cards[1] == cards[2]) {
    return const Rejected(RejectReason.invalidExchange);
  }
  final hand = state.hands[seat];
  if (!cards.every(hand.contains)) {
    return const Rejected(RejectReason.cardNotInHand);
  }
  final exchanges = _replace<List<Card>?>(state.exchanges, seat, cards);
  if (exchanges.contains(null)) {
    return Accepted(state.copyWith(exchanges: exchanges));
  }
  // Every seat has chosen: all cards change hands at once.
  final hands = [
    for (var s = 0; s < seatCount; s++)
      [
        for (final card in state.hands[s])
          if (!exchanges[s]!.contains(card)) card,
      ],
  ];
  for (var s = 0; s < seatCount; s++) {
    for (var i = 0; i < 3; i++) {
      hands[(s + 1 + i) % seatCount].add(exchanges[s]![i]);
    }
  }
  for (final hand in hands) {
    hand.sort();
  }
  return Accepted(
    state.copyWith(
      exchanges: exchanges,
      hands: _freeze2(hands),
      phase: Phase.playing,
      // The seat that holds the Mah Jong leads the first trick.
      turn: hands.indexWhere((hand) => hand.contains(Card.mahJong)),
    ),
  );
}

// ---------------------------------------------------------------------------
// Plays and passes

/// What [seat] may do with its cards in the phase `playing`.
({List<Combination> plays, bool canPass}) _playOptions(
  GameState state,
  int seat,
) => _playOptionsFor(
  state.hands[seat],
  state.topPlay?.combination,
  seat == state.turn,
  state.wish,
);

/// What a seat with the cards [hand] may do in the phase `playing`. [top] is
/// the top of the open trick and [wish] the open wish.
({List<Combination> plays, bool canPass}) _playOptionsFor(
  List<Card> hand,
  Combination? top,
  bool atTurn,
  int? wish,
) {
  const nothing = (plays: <Combination>[], canPass: false);
  if (hand.isEmpty) return nothing;
  if (!atTurn) {
    // Out of turn: a bomb on an open trick.
    if (top == null) return nothing;
    return (
      plays: [
        for (final bomb in _bombsIn(hand))
          if (beats(bomb, top)) bomb,
      ],
      canPass: false,
    );
  }
  final plays = top == null
      ? combinationsIn(hand)
      : [
          for (final combination in combinationsIn(hand))
            if (beats(combination, top)) combination,
        ];
  if (wish != null) {
    final fulfilling = [
      for (final combination in plays)
        if (combination.containsRank(wish)) combination,
    ];
    // The seat can fulfil the wish, so it must.
    if (fulfilling.isNotEmpty) return (plays: fulfilling, canPass: false);
  }
  return (plays: plays, canPass: top != null);
}

/// The bombs in [hand]. Skips the full search when the hand cannot hold one.
List<Combination> _bombsIn(List<Card> hand) {
  final perRank = List<int>.filled(15, 0);
  final perSuit = List<int>.filled(Suit.values.length, 0);
  var possible = false;
  for (final card in hand) {
    if (!card.isSuited) continue;
    if (++perRank[card.rank] == 4) possible = true;
    if (++perSuit[card.suit!.index] == 5) possible = true;
  }
  if (!possible) return const [];
  return [
    for (final combination in combinationsIn(hand))
      if (combination.isBomb) combination,
  ];
}

/// True when [seat] is at turn, a wish is open and the seat holds a legal
/// play with a card of the wished rank.
bool _wishBinds(GameState state, int seat) {
  final wish = state.wish;
  if (wish == null || seat != state.turn) return false;
  final hand = state.hands[seat];
  if (!hand.any((card) => card.isSuited && card.rank == wish)) return false;
  final top = state.topPlay?.combination;
  // On a lead the single card of the wished rank is always a legal play.
  if (top == null) return true;
  return combinationsIn(hand).any((c) => c.containsRank(wish) && beats(c, top));
}

ApplyResult _play(GameState state, int seat, PlayCards move) {
  if (state.phase != Phase.playing) return _wrongPhase;
  final hand = state.hands[seat];
  if (!move.cards.every(hand.contains)) {
    return const Rejected(RejectReason.cardNotInHand);
  }
  final classified = classify(move.cards, phoenixAs: move.phoenixAs);
  if (classified == null) {
    return const Rejected(RejectReason.invalidCombination);
  }
  final wish = move.wish;
  if (wish != null &&
      (wish < 2 || wish > Card.aceRank || !move.cards.contains(Card.mahJong))) {
    return const Rejected(RejectReason.invalidWish);
  }
  final top = state.topPlay?.combination;
  final atTurn = seat == state.turn;
  if (top == null) {
    if (!atTurn) return const Rejected(RejectReason.notYourTurn);
  } else {
    if (classified.type == CombinationType.dog) {
      return const Rejected(RejectReason.dogOnlyAsLead);
    }
    if (!atTurn && !classified.isBomb) {
      return const Rejected(RejectReason.notYourTurn);
    }
    if (!beats(classified, top)) {
      final comparable =
          (classified.isBomb && top.isBomb) ||
          (classified.type == top.type && classified.length == top.length);
      return Rejected(
        comparable ? RejectReason.tooLow : RejectReason.wrongType,
      );
    }
  }
  final openWish = state.wish;
  if (openWish != null &&
      !classified.containsRank(openWish) &&
      _wishBinds(state, seat)) {
    return const Rejected(RejectReason.mustFulfilWish);
  }

  // The move is legal.
  final played = classified.playedOn(top);
  final rest = [
    for (final card in hand)
      if (!move.cards.contains(card)) card,
  ];
  final hands = _replace(state.hands, seat, List<Card>.unmodifiable(rest));
  final trick = List<TrickPlay>.unmodifiable([
    ...state.trick,
    TrickPlay(seat, played),
  ]);
  final finishOrder = rest.isEmpty
      ? List<int>.unmodifiable([...state.finishOrder, seat])
      : state.finishOrder;
  // A played card of the wished rank ends the wish. A new wish comes only
  // with the Mah Jong, and no wish is open before the Mah Jong is played.
  final nextWish =
      wish ??
      (openWish != null && played.containsRank(openWish) ? null : openWish);
  final next = state.copyWith(
    hands: hands,
    trick: trick,
    passes: const [],
    finishOrder: finishOrder,
    wish: nextWish,
  );

  if (rest.isEmpty) {
    // Double victory: the round ends at once, and no Dragon trick is given.
    if (finishOrder.length == 2 &&
        teamOf(finishOrder[0]) == teamOf(finishOrder[1])) {
      return Accepted(_scoreRound(_collectTrick(next, seat)));
    }
    // Only one seat holds cards: the open trick goes to the seat that played
    // last. A Dragon trick is given away first.
    if (finishOrder.length == 3) {
      if (played.isDragon) {
        return Accepted(next.copyWith(phase: Phase.dragonGift, turn: seat));
      }
      return Accepted(_scoreRound(_collectTrick(next, seat)));
    }
  }
  if (played.type == CombinationType.dog) {
    // The trick ends at once and the partner leads.
    final afterDog = _collectTrick(next, seat);
    return Accepted(
      afterDog.copyWith(turn: _leaderFrom(afterDog, partnerOf(seat))),
    );
  }
  return Accepted(next.copyWith(turn: _leaderFrom(next, nextSeat(seat))));
}

ApplyResult _pass(GameState state, int seat) {
  if (state.phase != Phase.playing) return _wrongPhase;
  if (seat != state.turn) return const Rejected(RejectReason.notYourTurn);
  final top = state.topPlay;
  if (top == null) return const Rejected(RejectReason.cannotPassOnLead);
  if (_wishBinds(state, seat)) {
    return const Rejected(RejectReason.mustFulfilWish);
  }
  final passes = List<int>.unmodifiable([...state.passes, seat]);
  // The trick ends when every seat that holds cards, except the seat of the
  // top play, has passed since that play.
  var open = false;
  for (var s = 0; s < seatCount; s++) {
    if (s != top.seat && state.hands[s].isNotEmpty && !passes.contains(s)) {
      open = true;
    }
  }
  if (open) {
    return Accepted(
      state.copyWith(passes: passes, turn: _leaderFrom(state, nextSeat(seat))),
    );
  }
  if (top.combination.isDragon) {
    return Accepted(
      state.copyWith(passes: passes, phase: Phase.dragonGift, turn: top.seat),
    );
  }
  final collected = _collectTrick(state, top.seat);
  return Accepted(collected.copyWith(turn: _leaderFrom(collected, top.seat)));
}

ApplyResult _giveDragonTrick(GameState state, int seat, GiveDragonTrick move) {
  if (state.phase != Phase.dragonGift) return _wrongPhase;
  if (seat != state.turn) return const Rejected(RejectReason.notYourTurn);
  final toSeat = move.toSeat;
  if (toSeat < 0 || toSeat >= seatCount || teamOf(toSeat) == teamOf(seat)) {
    return const Rejected(RejectReason.invalidGiftTarget);
  }
  final collected = _collectTrick(state, toSeat);
  if (state.finishOrder.length == 3) return Accepted(_scoreRound(collected));
  return Accepted(
    collected.copyWith(
      phase: Phase.playing,
      turn: _leaderFrom(collected, seat),
    ),
  );
}

// ---------------------------------------------------------------------------
// The next round

ApplyResult _startNextRound(GameState state, int seat) {
  if (state.phase != Phase.roundEnd) return _wrongPhase;
  if (state.readyForNextRound[seat]) {
    return const Rejected(RejectReason.alreadyReady);
  }
  final ready = _replace(state.readyForNextRound, seat, true);
  if (ready.contains(false)) {
    return Accepted(state.copyWith(readyForNextRound: ready));
  }
  // Every seat is ready: the first 8 cards of the next round. The totals
  // stay, and the result of the last round stays until the next score.
  final roundIndex = state.roundIndex + 1;
  return Accepted(
    GameState(
      setup: state.setup,
      roundIndex: roundIndex,
      totals: state.totals,
      rounds: state.rounds,
      phase: Phase.grandTichu,
      hands: _freeze2([
        for (final hand in _deal(state.setup.seed, roundIndex))
          hand.sublist(0, 8)..sort(),
      ]),
      result: state.result,
    ),
  );
}

/// Moves the cards of the open trick to the won tricks of [toSeat] and adds
/// the trick to the finished tricks of the round.
GameState _collectTrick(GameState state, int toSeat) => state.copyWith(
  won: _replace(
    state.won,
    toSeat,
    List<Card>.unmodifiable([
      ...state.won[toSeat],
      for (final play in state.trick) ...play.combination.cards,
    ]),
  ),
  tricks: List<FinishedTrick>.unmodifiable([
    ...state.tricks,
    FinishedTrick(plays: state.trick, takenBy: toSeat),
  ]),
  trick: const [],
  passes: const [],
);

/// The first seat that holds cards, from [seat] on in play order.
int _leaderFrom(GameState state, int seat) {
  for (var i = 0; i < seatCount; i++) {
    final candidate = (seat + i) % seatCount;
    if (state.hands[candidate].isNotEmpty) return candidate;
  }
  throw StateError('no seat holds cards');
}

// ---------------------------------------------------------------------------
// Scoring

/// Scores the round of [state]. The open trick must be collected before.
///
/// The match is over when a total is at or above the target and the totals
/// differ: the next phase is `matchEnd`. Else the next phase is `roundEnd`.
GameState _scoreRound(GameState state) {
  final order = state.finishOrder;
  final first = order[0];
  final cardPoints = [0, 0];
  final doubleVictory =
      order.length == 2 && teamOf(order[0]) == teamOf(order[1]);
  if (doubleVictory) {
    cardPoints[teamOf(first)] = 200;
  } else {
    // The last seat gives its hand to the other team and its won tricks to
    // the seat that finished first.
    var last = 0;
    while (order.contains(last)) {
      last++;
    }
    for (var seat = 0; seat < seatCount; seat++) {
      final receiver = seat == last ? first : seat;
      cardPoints[teamOf(receiver)] += _points(state.won[seat]);
    }
    cardPoints[1 - teamOf(last)] += _points(state.hands[last]);
  }
  final callPoints = [0, 0];
  for (var seat = 0; seat < seatCount; seat++) {
    final points = state.calls[seat].points;
    callPoints[teamOf(seat)] += seat == first ? points : -points;
  }
  final result = RoundResult(
    cardPoints: List<int>.unmodifiable(cardPoints),
    callPoints: List<int>.unmodifiable(callPoints),
    doubleVictory: doubleVictory,
  );
  final score = result.score;
  final totals = List<int>.unmodifiable([
    state.totals[0] + score[0],
    state.totals[1] + score[1],
  ]);
  final target = state.setup.targetPoints;
  final matchOver =
      (totals[0] >= target || totals[1] >= target) && totals[0] != totals[1];
  return state.copyWith(
    phase: matchOver ? Phase.matchEnd : Phase.roundEnd,
    turn: null,
    result: result,
    totals: totals,
    rounds: List<FinishedRound>.unmodifiable([
      ...state.rounds,
      FinishedRound(
        score: List<int>.unmodifiable(score),
        calls: state.calls,
        first: first,
      ),
    ]),
  );
}

int _points(List<Card> cards) {
  var sum = 0;
  for (final card in cards) {
    sum += card.points;
  }
  return sum;
}

// ---------------------------------------------------------------------------
// Helpers

const Rejected _wrongPhase = Rejected(RejectReason.wrongPhase);

int _byStrength(Card a, Card b) {
  final byStrength = a.strength - b.strength;
  return byStrength != 0 ? byStrength : a.id - b.id;
}

/// Orders plays for the fallback move: fewest cards, then lowest rank, then
/// lowest card ids, so the choice does not depend on the order of the hand.
int _compareForFallback(Combination a, Combination b) {
  if (a.length != b.length) return a.length - b.length;
  if (a.rank2 != b.rank2) return a.rank2 - b.rank2;
  for (var i = 0; i < a.length; i++) {
    if (a.cards[i] != b.cards[i]) return a.cards[i].id - b.cards[i].id;
  }
  return 0;
}

/// A copy of [list] with [value] at [index]. The copy cannot be changed.
List<T> _replace<T>(List<T> list, int index, T value) {
  final copy = [...list];
  copy[index] = value;
  return List<T>.unmodifiable(copy);
}

/// A copy of [lists] that cannot be changed at either level.
List<List<T>> _freeze2<T>(List<List<T>> lists) => List<List<T>>.unmodifiable([
  for (final list in lists) List<T>.unmodifiable(list),
]);

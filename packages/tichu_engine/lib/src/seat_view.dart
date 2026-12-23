import 'card.dart';
import 'engine.dart';
import 'game_state.dart';
import 'util.dart';

/// What a human in one seat may see of a game state. Immutable.
///
/// The view holds no hand card of another seat, apart from the cards that
/// were played, and it does not hold the seed (the seed gives the deal
/// away). It holds all that `legalMovesInView` reads, so a bot can list its
/// legal moves from its view. Every list has one entry for each seat unless
/// its comment says otherwise.
final class SeatView {
  const SeatView({
    required this.seat,
    required this.targetPoints,
    required this.roundIndex,
    required this.totals,
    required this.rounds,
    required this.phase,
    required this.hand,
    required this.cardCounts,
    required this.grandTichuDecided,
    required this.calls,
    required this.exchanged,
    required this.given,
    required this.received,
    required this.turn,
    required this.seatsToAct,
    required this.trick,
    required this.passes,
    required this.won,
    required this.tricks,
    required this.wish,
    required this.finishOrder,
    required this.result,
    required this.readyForNextRound,
  });

  /// The seat that this view belongs to.
  final int seat;

  final int targetPoints;
  final int roundIndex;

  /// The match total of each team.
  final List<int> totals;

  /// The finished rounds of the match, oldest first, with the round that
  /// has just ended. Every seat gets the same list.
  final List<FinishedRound> rounds;

  final Phase phase;

  /// The cards in the hand of [seat].
  final List<Card> hand;

  /// The number of cards in the hand of each seat.
  final List<int> cardCounts;

  /// True for each seat that has answered "Grand Tichu?".
  final List<bool> grandTichuDecided;

  final List<TichuCall> calls;

  /// True for each seat that has chosen its 3 cards for the exchange.
  final List<bool> exchanged;

  /// The cards that [seat] gave to the next seat, the partner and the
  /// previous seat. Null while the seat has not chosen.
  final List<Card>? given;

  /// The cards that [seat] got from the next seat, the partner and the
  /// previous seat. Null until all seats have chosen.
  final List<Card>? received;

  /// The seat at turn, or the seat that gives the Dragon trick away.
  final int? turn;

  /// The seats that must act before the round can go on.
  final List<int> seatsToAct;

  /// The plays of the open trick, oldest first.
  final List<TrickPlay> trick;

  /// The seats that passed since the top play of the open trick.
  final List<int> passes;

  /// The cards in the won tricks of each seat. Every one of these cards was
  /// played face up.
  final List<List<Card>> won;

  /// The finished tricks of the round, oldest first, each with its plays
  /// and the seat that took it. Every seat gets the same list: every player
  /// at a table saw these cards.
  final List<FinishedTrick> tricks;

  /// The open wish (a rank from 2 to 14), or null.
  final int? wish;

  /// The seats that have no cards left, in the order in which they finished.
  final List<int> finishOrder;

  /// The score of the round that was scored last, or null.
  final RoundResult? result;

  /// True for each seat that has sent `StartNextRound` at [Phase.roundEnd].
  final List<bool> readyForNextRound;

  /// The team that won the match (0 or 1) at [Phase.matchEnd], else null.
  int? get winningTeam =>
      phase == Phase.matchEnd ? (totals[0] > totals[1] ? 0 : 1) : null;

  @override
  bool operator ==(Object other) =>
      other is SeatView &&
      other.seat == seat &&
      other.targetPoints == targetPoints &&
      other.roundIndex == roundIndex &&
      other.phase == phase &&
      other.turn == turn &&
      other.wish == wish &&
      other.result == result &&
      listEquals(other.totals, totals) &&
      listEquals(other.rounds, rounds) &&
      listEquals(other.hand, hand) &&
      listEquals(other.cardCounts, cardCounts) &&
      listEquals(other.grandTichuDecided, grandTichuDecided) &&
      listEquals(other.calls, calls) &&
      listEquals(other.exchanged, exchanged) &&
      listEquals(other.given, given) &&
      listEquals(other.received, received) &&
      listEquals(other.seatsToAct, seatsToAct) &&
      listEquals(other.trick, trick) &&
      listEquals(other.passes, passes) &&
      listEquals(other.tricks, tricks) &&
      listEquals(other.finishOrder, finishOrder) &&
      listEquals(other.readyForNextRound, readyForNextRound) &&
      nestedListEquals(other.won, won);

  @override
  int get hashCode => Object.hashAll([
    seat,
    targetPoints,
    roundIndex,
    phase,
    turn,
    wish,
    result,
    listHash(totals),
    listHash(rounds),
    listHash(hand),
    listHash(cardCounts),
    listHash(grandTichuDecided),
    listHash(calls),
    listHash(exchanged),
    listHash(given),
    listHash(received),
    listHash(seatsToAct),
    listHash(trick),
    listHash(passes),
    listHash(tricks),
    listHash(finishOrder),
    listHash(readyForNextRound),
    nestedListHash(won),
  ]);
}

/// Builds the view of [seat] on [state].
SeatView viewFor(GameState state, int seat) {
  if (seat < 0 || seat >= seatCount) {
    throw ArgumentError.value(seat, 'seat', 'must be 0 to 3');
  }
  final exchanges = state.exchanges;
  final allExchanged = !exchanges.contains(null);
  return SeatView(
    seat: seat,
    targetPoints: state.setup.targetPoints,
    roundIndex: state.roundIndex,
    totals: state.totals,
    rounds: state.rounds,
    phase: state.phase,
    hand: state.hands[seat],
    cardCounts: List<int>.unmodifiable([
      for (final hand in state.hands) hand.length,
    ]),
    grandTichuDecided: state.grandTichuDecided,
    calls: state.calls,
    exchanged: List<bool>.unmodifiable([
      for (final cards in exchanges) cards != null,
    ]),
    given: exchanges[seat],
    // The next seat gave its "previous seat" card, the partner its "partner"
    // card and the previous seat its "next seat" card.
    received: allExchanged
        ? List<Card>.unmodifiable([
            exchanges[(seat + 1) % seatCount]![2],
            exchanges[(seat + 2) % seatCount]![1],
            exchanges[(seat + 3) % seatCount]![0],
          ])
        : null,
    turn: state.turn,
    seatsToAct: List<int>.unmodifiable(seatsToAct(state)),
    trick: state.trick,
    passes: state.passes,
    won: state.won,
    tricks: state.tricks,
    wish: state.wish,
    finishOrder: state.finishOrder,
    result: state.result,
    readyForNextRound: state.readyForNextRound,
  );
}

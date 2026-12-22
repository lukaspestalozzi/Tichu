import 'card.dart';
import 'combination.dart';
import 'util.dart';

/// Number of seats at a table.
const int seatCount = 4;

/// The team of [seat]: 0 for the seats 0 and 2, 1 for the seats 1 and 3.
int teamOf(int seat) => seat % 2;

/// The partner of [seat].
int partnerOf(int seat) => (seat + 2) % seatCount;

/// The seat after [seat] in play order.
int nextSeat(int seat) => (seat + 1) % seatCount;

/// The plain data that starts a match.
///
/// The bot specification of a bot seat is not here: the package `tichu_bots`
/// owns that type, and the table snapshot carries it.
final class MatchSetup {
  const MatchSetup({required this.seed, this.targetPoints = 1000});

  /// The source of all randomness of the match.
  final int seed;

  /// The match ends when a team reaches this total.
  final int targetPoints;

  @override
  bool operator ==(Object other) =>
      other is MatchSetup &&
      other.seed == seed &&
      other.targetPoints == targetPoints;

  @override
  int get hashCode => Object.hash(seed, targetPoints);

  @override
  String toString() => 'MatchSetup(seed: $seed, targetPoints: $targetPoints)';
}

/// The phases of a round.
enum Phase {
  /// Each seat holds 8 cards and calls Grand Tichu or declines.
  grandTichu,

  /// Each seat holds 14 cards and names 3 cards to give away.
  exchange,

  /// Seats play tricks.
  playing,

  /// A seat won a trick with the Dragon and names the seat that gets it.
  dragonGift,

  /// The round is scored and the match goes on. Each seat reads the result
  /// and sends `StartNextRound`.
  roundEnd,

  /// The last round is scored and the match is over. No seat has a move.
  matchEnd,
}

/// The call of a seat in a round.
enum TichuCall {
  none(0),
  tichu(100),
  grandTichu(200);

  const TichuCall(this.points);

  /// What the call scores: plus when it succeeds, minus when it fails.
  final int points;
}

/// One play in the open trick.
final class TrickPlay {
  const TrickPlay(this.seat, this.combination);

  final int seat;

  /// The combination as it lies on the table: a Phoenix single carries the
  /// rank that it got from the card under it.
  final Combination combination;

  @override
  bool operator ==(Object other) =>
      other is TrickPlay &&
      other.seat == seat &&
      other.combination == combination;

  @override
  int get hashCode => Object.hash(seat, combination);

  @override
  String toString() => 'seat $seat: $combination';
}

/// The score of a round. Every list has one entry for each team.
final class RoundResult {
  const RoundResult({
    required this.cardPoints,
    required this.callPoints,
    required this.doubleVictory,
  });

  /// The card points of each team. After a double victory: 200 and 0.
  final List<int> cardPoints;

  /// The sum of the Tichu and Grand Tichu calls of each team.
  final List<int> callPoints;

  /// True when both seats of a team finished first and second.
  final bool doubleVictory;

  /// What the round adds to the total of each team.
  List<int> get score => [
    cardPoints[0] + callPoints[0],
    cardPoints[1] + callPoints[1],
  ];

  @override
  bool operator ==(Object other) =>
      other is RoundResult &&
      other.doubleVictory == doubleVictory &&
      listEquals(other.cardPoints, cardPoints) &&
      listEquals(other.callPoints, callPoints);

  @override
  int get hashCode =>
      Object.hash(doubleVictory, listHash(cardPoints), listHash(callPoints));

  @override
  String toString() =>
      'RoundResult(cardPoints: $cardPoints, callPoints: $callPoints, '
      'doubleVictory: $doubleVictory)';
}

/// The complete state of a match at one moment. Immutable.
///
/// Only `apply` makes a next state in a match. The constructor and
/// [copyWith] are public so that tests can build a position directly. Every
/// list has one entry for each seat unless its comment says otherwise. A
/// caller must not change a list after it passed the list in.
final class GameState {
  const GameState({
    required this.setup,
    required this.phase,
    required this.hands,
    this.roundIndex = 0,
    this.totals = const [0, 0],
    this.grandTichuDecided = const [false, false, false, false],
    this.calls = const [
      TichuCall.none,
      TichuCall.none,
      TichuCall.none,
      TichuCall.none,
    ],
    this.exchanges = const [null, null, null, null],
    this.turn,
    this.trick = const [],
    this.passes = const [],
    this.won = const [[], [], [], []],
    this.wish,
    this.finishOrder = const [],
    this.result,
    this.readyForNextRound = const [false, false, false, false],
  });

  final MatchSetup setup;

  /// Number of the round in the match, from 0.
  final int roundIndex;

  /// The match total of each team. At [Phase.roundEnd] and [Phase.matchEnd]
  /// the total includes the score of the round.
  final List<int> totals;

  final Phase phase;

  /// The cards in the hand of each seat.
  final List<List<Card>> hands;

  /// True for each seat that has answered "Grand Tichu?".
  final List<bool> grandTichuDecided;

  final List<TichuCall> calls;

  /// The 3 cards that each seat gives away: for the next seat, the partner
  /// and the previous seat. Null while the seat has not chosen. The cards
  /// change hands when the fourth seat has chosen.
  final List<List<Card>?> exchanges;

  /// The seat at turn in [Phase.playing]; the seat that gives the trick away
  /// in [Phase.dragonGift]; else null.
  final int? turn;

  /// The plays of the open trick, oldest first. Empty when a seat must lead.
  final List<TrickPlay> trick;

  /// The seats that passed since the top play of the open trick.
  final List<int> passes;

  /// The cards in the won tricks of each seat.
  final List<List<Card>> won;

  /// The open wish (a rank from 2 to 14), or null.
  final int? wish;

  /// The seats that have no cards left, in the order in which they finished.
  final List<int> finishOrder;

  /// The score of the round that was scored last. Null in round 0 before its
  /// score. A new round keeps the result of the round before it until its
  /// own score.
  final RoundResult? result;

  /// True for each seat that has sent `StartNextRound` at [Phase.roundEnd].
  /// All false in every other phase.
  final List<bool> readyForNextRound;

  /// The team that won the match (0 or 1) at [Phase.matchEnd], else null.
  int? get winningTeam =>
      phase == Phase.matchEnd ? (totals[0] > totals[1] ? 0 : 1) : null;

  /// The top play of the open trick, or null when a seat must lead.
  TrickPlay? get topPlay => trick.isEmpty ? null : trick.last;

  /// A copy with the named fields replaced. To set [turn], [wish] or
  /// [result] to null, pass null: a field that is not named stays.
  GameState copyWith({
    MatchSetup? setup,
    int? roundIndex,
    List<int>? totals,
    Phase? phase,
    List<List<Card>>? hands,
    List<bool>? grandTichuDecided,
    List<TichuCall>? calls,
    List<List<Card>?>? exchanges,
    Object? turn = _keep,
    List<TrickPlay>? trick,
    List<int>? passes,
    List<List<Card>>? won,
    Object? wish = _keep,
    List<int>? finishOrder,
    Object? result = _keep,
    List<bool>? readyForNextRound,
  }) => GameState(
    setup: setup ?? this.setup,
    roundIndex: roundIndex ?? this.roundIndex,
    totals: totals ?? this.totals,
    phase: phase ?? this.phase,
    hands: hands ?? this.hands,
    grandTichuDecided: grandTichuDecided ?? this.grandTichuDecided,
    calls: calls ?? this.calls,
    exchanges: exchanges ?? this.exchanges,
    turn: identical(turn, _keep) ? this.turn : turn as int?,
    trick: trick ?? this.trick,
    passes: passes ?? this.passes,
    won: won ?? this.won,
    wish: identical(wish, _keep) ? this.wish : wish as int?,
    finishOrder: finishOrder ?? this.finishOrder,
    result: identical(result, _keep) ? this.result : result as RoundResult?,
    readyForNextRound: readyForNextRound ?? this.readyForNextRound,
  );

  @override
  bool operator ==(Object other) =>
      other is GameState &&
      other.setup == setup &&
      other.roundIndex == roundIndex &&
      other.phase == phase &&
      other.turn == turn &&
      other.wish == wish &&
      other.result == result &&
      listEquals(other.totals, totals) &&
      listEquals(other.grandTichuDecided, grandTichuDecided) &&
      listEquals(other.calls, calls) &&
      listEquals(other.trick, trick) &&
      listEquals(other.passes, passes) &&
      listEquals(other.finishOrder, finishOrder) &&
      listEquals(other.readyForNextRound, readyForNextRound) &&
      nestedListEquals(other.hands, hands) &&
      nestedListEquals(other.exchanges, exchanges) &&
      nestedListEquals(other.won, won);

  @override
  int get hashCode => Object.hash(
    setup,
    roundIndex,
    phase,
    turn,
    wish,
    result,
    listHash(totals),
    listHash(grandTichuDecided),
    listHash(calls),
    listHash(trick),
    listHash(passes),
    listHash(finishOrder),
    listHash(readyForNextRound),
    nestedListHash(hands),
    nestedListHash(exchanges),
    nestedListHash(won),
  );

  @override
  String toString() =>
      'GameState(round $roundIndex, ${phase.name}, turn: $turn, '
      'hands: $hands, trick: $trick, passes: $passes, won: $won, '
      'wish: $wish, calls: ${calls.map((c) => c.name).toList()}, '
      'grandTichuDecided: $grandTichuDecided, exchanges: $exchanges, '
      'finishOrder: $finishOrder, totals: $totals, result: $result, '
      'readyForNextRound: $readyForNextRound, $setup)';
}

const Object _keep = Object();

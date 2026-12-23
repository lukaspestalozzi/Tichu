import 'card.dart';
import 'combination.dart';
import 'json.dart';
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

  /// Reads the JSON form that [toJson] writes.
  ///
  /// Throws a [FormatException] for an unknown schema version and for
  /// malformed input.
  factory MatchSetup.fromJson(Object? json) {
    final object = JsonObject(json, 'match setup')
      ..checkSchemaVersion(engineSchemaVersion);
    return MatchSetup._read(object);
  }

  /// Reads the fields of a match setup, with or without a schema version.
  factory MatchSetup._read(JsonObject object) => MatchSetup(
    seed: object.integer('seed'),
    targetPoints: object.integer('targetPoints'),
  );

  /// The source of all randomness of the match.
  final int seed;

  /// The match ends when a team reaches this total.
  final int targetPoints;

  /// The JSON form of a match setup that stands alone, with the schema
  /// version of the engine (AD-8).
  Map<String, Object?> toJson() => {
    schemaVersionKey: engineSchemaVersion,
    ..._fields(),
  };

  /// The fields with no schema version: the form inside a game state.
  Map<String, Object?> _fields() => {
    'seed': seed,
    'targetPoints': targetPoints,
  };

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

  /// Reads the JSON form that [toJson] writes. [on] is the combination
  /// that this play lies on in the trick, or null for the first play: a
  /// Phoenix single gets its rank from it.
  ///
  /// Throws a [FormatException] for malformed input and for cards that
  /// form no combination with the stored rank of the Phoenix.
  factory TrickPlay.fromJson(Object? json, {Combination? on}) {
    final object = JsonObject(json, 'trick play');
    final seat = object.integer('seat', min: 0, max: seatCount - 1);
    final cards = cardsFromJson(object.value('cards'), 'trick play.cards');
    final phoenixRank = object.integerOrNull(
      'phoenixRank',
      min: 2,
      max: Card.aceRank,
    );
    // The higher reading first, then the lower one (see `classify`).
    var combination = classify(cards);
    if (combination != null &&
        phoenixRank != null &&
        combination.phoenixRank != phoenixRank) {
      combination = classify(cards, phoenixAs: phoenixRank);
    }
    if (combination == null || combination.phoenixRank != phoenixRank) {
      throw FormatException(
        'trick play: the cards ${cards.join(' ')} form no combination with '
        'the Phoenix as $phoenixRank',
      );
    }
    return TrickPlay(seat, combination.playedOn(on));
  }

  final int seat;

  /// The combination as it lies on the table: a Phoenix single carries the
  /// rank that it got from the card under it.
  final Combination combination;

  /// The JSON form: the seat, the cards and the rank that the Phoenix
  /// stands for. The type and the rank of the combination are not stored:
  /// [TrickPlay.fromJson] names the combination again with `classify`.
  Map<String, Object?> toJson() => {
    'seat': seat,
    'cards': cardsToJson(combination.cards),
    'phoenixRank': combination.phoenixRank,
  };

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

/// Reads [json] as the plays of a trick, oldest first. A Phoenix single gets
/// its rank from the play under it.
List<TrickPlay> _playsFromJson(List<Object?> json) {
  final plays = <TrickPlay>[];
  for (final play in json) {
    plays.add(
      TrickPlay.fromJson(
        play,
        on: plays.isEmpty ? null : plays.last.combination,
      ),
    );
  }
  return List<TrickPlay>.unmodifiable(plays);
}

/// A trick that is over: its plays and the seat that took its cards.
///
/// Every card of a finished trick was played face up, so every seat may see
/// it. A led Dog is a finished trick of one play.
final class FinishedTrick {
  /// A finished trick. [plays] must hold at least one play.
  const FinishedTrick({required this.plays, required this.takenBy});

  /// Reads the JSON form that [toJson] writes.
  ///
  /// Throws a [FormatException] for malformed input and for a trick with
  /// no play.
  factory FinishedTrick.fromJson(Object? json) {
    final object = JsonObject(json, 'finished trick');
    final plays = _playsFromJson(object.list('plays'));
    if (plays.isEmpty) {
      throw const FormatException('finished trick: no play');
    }
    return FinishedTrick(
      plays: plays,
      takenBy: object.integer('takenBy', min: 0, max: seatCount - 1),
    );
  }

  /// The plays of the trick, oldest first.
  final List<TrickPlay> plays;

  /// The seat that has the cards of the trick in its won tricks. It differs
  /// from [wonBy] for a Dragon trick, which the winner gives away.
  final int takenBy;

  /// The seat of the last play: the seat that won the trick.
  int get wonBy => plays.last.seat;

  /// The cards of all plays, in the order of the plays.
  List<Card> get cards => [for (final play in plays) ...play.combination.cards];

  /// The JSON form: the plays and the seat that took the trick.
  Map<String, Object?> toJson() => {
    'plays': [for (final play in plays) play.toJson()],
    'takenBy': takenBy,
  };

  @override
  bool operator ==(Object other) =>
      other is FinishedTrick &&
      other.takenBy == takenBy &&
      listEquals(other.plays, plays);

  @override
  int get hashCode => Object.hash(takenBy, listHash(plays));

  @override
  String toString() => 'FinishedTrick($plays, taken by seat $takenBy)';
}

/// The score of a round. Every list has one entry for each team.
final class RoundResult {
  const RoundResult({
    required this.cardPoints,
    required this.callPoints,
    required this.doubleVictory,
  });

  /// Reads the JSON form that [toJson] writes.
  ///
  /// Throws a [FormatException] for malformed input.
  factory RoundResult.fromJson(Object? json) {
    final object = JsonObject(json, 'round result');
    return RoundResult(
      cardPoints: _teamPoints(object, 'cardPoints'),
      callPoints: _teamPoints(object, 'callPoints'),
      doubleVictory: object.boolean('doubleVictory'),
    );
  }

  /// The card points of each team. After a double victory: 200 and 0.
  final List<int> cardPoints;

  /// The sum of the Tichu and Grand Tichu calls of each team.
  final List<int> callPoints;

  /// True when both seats of a team finished first and second.
  final bool doubleVictory;

  /// The JSON form of the score.
  Map<String, Object?> toJson() => {
    'cardPoints': [...cardPoints],
    'callPoints': [...callPoints],
    'doubleVictory': doubleVictory,
  };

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

/// One finished round of the match, for the table of the scores. Immutable.
final class FinishedRound {
  const FinishedRound({
    required this.score,
    required this.calls,
    required this.first,
  });

  /// Reads the JSON form that [toJson] writes.
  ///
  /// Throws a [FormatException] for malformed input.
  factory FinishedRound.fromJson(Object? json) {
    const what = 'finished round';
    final object = JsonObject(json, what);
    return FinishedRound(
      score: _teamPoints(object, 'score'),
      calls: jsonListOf(
        object.value('calls'),
        '$what.calls',
        (json, what) => jsonEnum(json, TichuCall.values, what),
        length: seatCount,
      ),
      first: object.integer('first', min: 0, max: seatCount - 1),
    );
  }

  /// What the round added to the total of each team.
  final List<int> score;

  /// The call of each seat.
  final List<TichuCall> calls;

  /// The seat that finished first: its call was made, every other call
  /// failed.
  final int first;

  /// The JSON form of the round.
  Map<String, Object?> toJson() => {
    'score': [...score],
    'calls': [for (final call in calls) call.name],
    'first': first,
  };

  @override
  bool operator ==(Object other) =>
      other is FinishedRound &&
      other.first == first &&
      listEquals(other.score, score) &&
      listEquals(other.calls, calls);

  @override
  int get hashCode => Object.hash(first, listHash(score), listHash(calls));

  @override
  String toString() =>
      'FinishedRound($score, calls: ${calls.map((c) => c.name).toList()}, '
      'first: seat $first)';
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
    this.rounds = const [],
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
    this.tricks = const [],
    this.wish,
    this.finishOrder = const [],
    this.result,
    this.readyForNextRound = const [false, false, false, false],
  });

  /// Reads the JSON form that [toJson] writes.
  ///
  /// Throws a [FormatException] for an unknown schema version and for
  /// malformed input: a missing field, a wrong type, a seat that is not 0
  /// to 3, an unknown card id, a list with the wrong number of entries.
  /// The decoder does not prove that the rules can reach the game state.
  factory GameState.fromJson(Object? json) {
    const what = 'game state';
    final object = JsonObject(json, what)
      ..checkSchemaVersion(engineSchemaVersion);
    List<T> seats<T>(String key, T Function(Object? json, String what) read) =>
        jsonListOf(object.value(key), '$what.$key', read, length: seatCount);
    List<int> seatList(String key) =>
        jsonListOf(object.value(key), '$what.$key', _seat);

    final result = object.value('result');
    return GameState(
      setup: MatchSetup._read(JsonObject(object.value('setup'), '$what.setup')),
      roundIndex: object.integer('roundIndex', min: 0),
      totals: _teamPoints(object, 'totals'),
      rounds: jsonListOf(
        object.value('rounds'),
        '$what.rounds',
        (json, _) => FinishedRound.fromJson(json),
      ),
      phase: object.enumValue('phase', Phase.values),
      hands: seats('hands', cardsFromJson),
      grandTichuDecided: seats('grandTichuDecided', jsonBoolean),
      calls: seats(
        'calls',
        (json, what) => jsonEnum(json, TichuCall.values, what),
      ),
      exchanges: seats(
        'exchanges',
        (json, what) =>
            json == null ? null : cardsFromJson(json, what, length: 3),
      ),
      turn: object.integerOrNull('turn', min: 0, max: seatCount - 1),
      trick: _playsFromJson(object.list('trick')),
      passes: seatList('passes'),
      won: seats('won', cardsFromJson),
      tricks: jsonListOf(
        object.value('tricks'),
        '$what.tricks',
        (json, _) => FinishedTrick.fromJson(json),
      ),
      wish: object.integerOrNull('wish', min: 2, max: Card.aceRank),
      finishOrder: seatList('finishOrder'),
      result: result == null ? null : RoundResult.fromJson(result),
      readyForNextRound: seats('readyForNextRound', jsonBoolean),
    );
  }

  final MatchSetup setup;

  /// Number of the round in the match, from 0.
  final int roundIndex;

  /// The match total of each team. At [Phase.roundEnd] and [Phase.matchEnd]
  /// the total includes the score of the round.
  final List<int> totals;

  /// The finished rounds of the match, oldest first. At [Phase.roundEnd]
  /// and [Phase.matchEnd] the last one is the round that has just ended.
  final List<FinishedRound> rounds;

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

  /// The finished tricks of the round, oldest first. Empty after each deal.
  /// The cards of the tricks that a seat took are its cards in [won].
  final List<FinishedTrick> tricks;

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

  /// The JSON form of the game state, with the schema version of the engine
  /// (AD-8): plain maps, lists, numbers, strings, booleans and null. A card
  /// is its id, and an enum value is its name.
  Map<String, Object?> toJson() => {
    schemaVersionKey: engineSchemaVersion,
    'setup': setup._fields(),
    'roundIndex': roundIndex,
    'totals': [...totals],
    'rounds': [for (final round in rounds) round.toJson()],
    'phase': phase.name,
    'hands': [for (final hand in hands) cardsToJson(hand)],
    'grandTichuDecided': [...grandTichuDecided],
    'calls': [for (final call in calls) call.name],
    'exchanges': [
      for (final cards in exchanges) cards == null ? null : cardsToJson(cards),
    ],
    'turn': turn,
    'trick': [for (final play in trick) play.toJson()],
    'passes': [...passes],
    'won': [for (final pile in won) cardsToJson(pile)],
    'tricks': [for (final trick in tricks) trick.toJson()],
    'wish': wish,
    'finishOrder': [...finishOrder],
    'result': result?.toJson(),
    'readyForNextRound': [...readyForNextRound],
  };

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
    List<FinishedRound>? rounds,
    Phase? phase,
    List<List<Card>>? hands,
    List<bool>? grandTichuDecided,
    List<TichuCall>? calls,
    List<List<Card>?>? exchanges,
    Object? turn = _keep,
    List<TrickPlay>? trick,
    List<int>? passes,
    List<List<Card>>? won,
    List<FinishedTrick>? tricks,
    Object? wish = _keep,
    List<int>? finishOrder,
    Object? result = _keep,
    List<bool>? readyForNextRound,
  }) => GameState(
    setup: setup ?? this.setup,
    roundIndex: roundIndex ?? this.roundIndex,
    totals: totals ?? this.totals,
    rounds: rounds ?? this.rounds,
    phase: phase ?? this.phase,
    hands: hands ?? this.hands,
    grandTichuDecided: grandTichuDecided ?? this.grandTichuDecided,
    calls: calls ?? this.calls,
    exchanges: exchanges ?? this.exchanges,
    turn: identical(turn, _keep) ? this.turn : turn as int?,
    trick: trick ?? this.trick,
    passes: passes ?? this.passes,
    won: won ?? this.won,
    tricks: tricks ?? this.tricks,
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
      listEquals(other.rounds, rounds) &&
      listEquals(other.grandTichuDecided, grandTichuDecided) &&
      listEquals(other.calls, calls) &&
      listEquals(other.trick, trick) &&
      listEquals(other.passes, passes) &&
      listEquals(other.tricks, tricks) &&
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
    listHash(rounds),
    listHash(grandTichuDecided),
    listHash(calls),
    listHash(trick),
    listHash(passes),
    listHash(tricks),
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
      'tricks: $tricks, '
      'wish: $wish, calls: ${calls.map((c) => c.name).toList()}, '
      'grandTichuDecided: $grandTichuDecided, exchanges: $exchanges, '
      'finishOrder: $finishOrder, totals: $totals, rounds: $rounds, '
      'result: $result, '
      'readyForNextRound: $readyForNextRound, $setup)';
}

const Object _keep = Object();

/// Reads [json] as a seat number.
int _seat(Object? json, String what) =>
    jsonInteger(json, what, min: 0, max: seatCount - 1);

/// Reads the field [key] of [object] as one whole number for each team.
List<int> _teamPoints(JsonObject object, String key) => jsonListOf(
  object.value(key),
  '${object.what}.$key',
  jsonInteger,
  length: 2,
);

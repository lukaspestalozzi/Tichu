import 'package:tichu_engine/tichu_engine.dart';

/// What a bot may know of the game state. Every bot specification declares
/// one value, and the table builds the input of the bot from it (INV-2).
enum InformationAccess {
  /// The seat view of the seat of the bot: what a human in that seat sees.
  seatView,
}

/// The plain data that names a bot. A bot is built from this value alone.
final class BotSpec {
  const BotSpec({
    required this.botId,
    required this.seed,
    this.level = 0,
    this.information = InformationAccess.seatView,
    this.playouts,
    this.budget,
  }) : assert(playouts == null || playouts >= 1);

  /// Reads the JSON form that [toJson] writes.
  ///
  /// Throws a [FormatException] for malformed input: a missing field, a
  /// wrong type, a level below 0, an unknown information access, a playout
  /// count below 1, a time budget below 1 ms or one that is no whole number
  /// of milliseconds. A bot id that no bot has is not malformed:
  /// `createBot` throws for it.
  ///
  /// The fields `playouts` and `budgetMs` are optional: a form with no such
  /// field (every form that was written before the search bot, and before
  /// its time budget) reads as "no count" and "no budget".
  factory BotSpec.fromJson(Object? json) {
    final object = JsonObject(json, 'bot specification');
    final fields = json as Map<String, Object?>;
    return BotSpec(
      botId: object.string('botId'),
      level: object.integer('level', min: 0),
      seed: object.integer('seed'),
      information: object.enumValue('information', InformationAccess.values),
      playouts: fields.containsKey(_playoutsKey)
          ? object.integer(_playoutsKey, min: 1)
          : null,
      budget: fields.containsKey(_budgetKey)
          ? Duration(
              milliseconds: object.integer(
                _budgetKey,
                min: 1,
                max: maxBudget.inMilliseconds,
              ),
            )
          : null,
    );
  }

  static const String _playoutsKey = 'playouts';
  static const String _budgetKey = 'budgetMs';

  /// Which bot, for example `'random'` or `'heuristic'`. See `createBot`.
  final String botId;

  /// The place of the bot on the ladder of bot levels. The random bot has
  /// level 0, the heuristic bot level 1 and the search bot level 2, see
  /// `botLevels`.
  final int level;

  /// The source of all randomness of the bot.
  final int seed;

  /// What the bot may know of the game state.
  final InformationAccess information;

  /// The playout count of the search bot, 1 or more, or null for "no
  /// count".
  ///
  /// The count is the number of card distributions (deals) that the search
  /// bot plays out for one request: it deals the cards that it has not seen
  /// this many times and plays each of its candidate moves one time on each
  /// deal. A request with c candidate moves so costs `playouts * c`
  /// playouts at most. With a count and no [budget] the search bot reads no
  /// clock, so it gives the same move for the same seat view and seed
  /// (E02-REQ-13). With a count and a [budget] the count is the most deals
  /// of a request, and the search bot stops at the first of the 2 limits
  /// (E02-REQ-21). With no count the search bot deals until its time budget
  /// is nearly used. The other bots do not read the value.
  final int? playouts;

  /// The time budget of the bot for one request, or null for "no budget of
  /// its own". A whole number of milliseconds, 1 or more.
  ///
  /// A search bot uses for a request the shorter one of this budget and
  /// the budget of the request (E02-REQ-15). So 2 bot levels can be one bot
  /// with 2 budgets. The other bots do not read the value.
  final Duration? budget;

  /// The JSON form of the bot specification (AD-8). It carries no schema
  /// version of its own: it travels in the holders of a table snapshot.
  /// The fields `playouts` and `budgetMs` (the budget in whole
  /// milliseconds) are written only when the specification holds the
  /// value.
  ///
  /// Throws an [ArgumentError] for a budget that the form cannot hold: one
  /// below 1 ms, or one that is no whole number of milliseconds.
  Map<String, Object?> toJson() {
    final budget = this.budget;
    if (budget != null && !isWholeBudget(budget)) {
      throw ArgumentError.value(
        budget,
        'budget',
        'must be a whole number of milliseconds from 1 ms to 1 hour',
      );
    }
    return {
      'botId': botId,
      'level': level,
      'seed': seed,
      'information': information.name,
      _playoutsKey: ?playouts,
      _budgetKey: ?budget?.inMilliseconds,
    };
  }

  /// The longest time budget that a bot specification can hold. The bound
  /// keeps a number of a JSON text that no [Duration] can hold out of the
  /// value.
  static const Duration maxBudget = Duration(hours: 1);

  /// True when [budget] is a time budget that a bot specification can
  /// hold: a whole number of milliseconds, 1 or more, and at most
  /// [maxBudget].
  static bool isWholeBudget(Duration budget) =>
      budget.inMicroseconds >= Duration.microsecondsPerMillisecond &&
      budget <= maxBudget &&
      budget.inMicroseconds % Duration.microsecondsPerMillisecond == 0;

  @override
  bool operator ==(Object other) =>
      other is BotSpec &&
      other.botId == botId &&
      other.level == level &&
      other.seed == seed &&
      other.information == information &&
      other.playouts == playouts &&
      other.budget == budget;

  @override
  int get hashCode =>
      Object.hash(botId, level, seed, information, playouts, budget);

  @override
  String toString() =>
      'BotSpec($botId, level $level, seed $seed, ${information.name}'
      '${playouts == null ? '' : ', $playouts playouts'}'
      '${budget == null ? '' : ', budget ${budget!.inMilliseconds} ms'})';
}

/// What the table gives a bot with each request: the seat view of its seat
/// and the time budget, nothing else.
final class BotRequest {
  const BotRequest({
    required this.view,
    required this.mustAct,
    required this.budget,
  });

  /// What the seat of the bot may see.
  final SeatView view;

  /// True when the match waits for a move of this seat. False when the
  /// table asks for an optional move only: a Tichu call or a bomb out of
  /// turn.
  ///
  /// The call request of the exchange also has the value false: in the
  /// phase `exchange`, before any seat has given its cards, the table asks
  /// each bot one time for a Tichu call. The answer is `CallTichu` or null.
  /// Exchange cards are no answer to it, also when the engine lists them as
  /// legal moves: the table asks for them with a second request, in which
  /// this value is true.
  final bool mustAct;

  /// The time that the bot should use at most. The table stops waiting at
  /// its own time limit, which is not shorter than the budget. A bot whose
  /// specification holds a shorter budget uses that one, see
  /// [BotSpec.budget].
  final Duration budget;
}

/// A player that is not a human.
///
/// A bot only proposes moves. The table checks each proposal with the rules
/// engine, like a move from a human, and plays the fallback move of the
/// engine when the proposal is illegal or late.
abstract interface class Bot {
  /// The plain data that this bot was built from.
  BotSpec get spec;

  /// Proposes a move for the seat of [request]. The move must be one of
  /// `legalMovesInView(request.view)`.
  ///
  /// Null means "no move now". Null is allowed only when
  /// [BotRequest.mustAct] is false. In the phase `exchange` the only move
  /// for such a request is a Tichu call, see [BotRequest.mustAct].
  Future<Move?> chooseMove(BotRequest request);
}

/// A bot that counts the card distributions (deals) of its searches. The
/// bot report of a game session reads the count (OKR-4). The count is a
/// measurement only: no decision of a bot or of the table reads it.
abstract interface class DealCounter {
  /// The fewest deals that the bot played out in one search, or null when
  /// the bot has not searched.
  int? get fewestDeals;

  /// The number of searches of the bot.
  int get searches;

  /// The deals of all searches of the bot together: [dealsPlayed] by
  /// [searches] is the mean of a search.
  int get dealsPlayed;

  /// The number of searches that the time limit of the bot ended before
  /// they had played the deals of its deal limit.
  int get searchesEndedByTime;
}

/// A player that answers at once: the player of every seat in the playouts
/// of a search.
abstract interface class RoundPlayer {
  /// The move of the seat of [request]. With [mayCall] false the player
  /// calls no Tichu: the answer is its move without the call.
  Move? choose(BotRequest request, {bool mayCall = true});
}

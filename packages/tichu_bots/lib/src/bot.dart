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
  });

  /// Which bot, for example `'random'`. See `createBot`.
  final String botId;

  /// The place of the bot on the ladder of bot levels. The random bot has
  /// level 0.
  final int level;

  /// The source of all randomness of the bot.
  final int seed;

  /// What the bot may know of the game state.
  final InformationAccess information;

  @override
  bool operator ==(Object other) =>
      other is BotSpec &&
      other.botId == botId &&
      other.level == level &&
      other.seed == seed &&
      other.information == information;

  @override
  int get hashCode => Object.hash(botId, level, seed, information);

  @override
  String toString() =>
      'BotSpec($botId, level $level, seed $seed, ${information.name})';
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

  /// True when the match waits for a move of this seat. False when the seat
  /// only has optional moves: a Tichu call or a bomb out of turn.
  final bool mustAct;

  /// The time that the bot should use at most. The table stops waiting at
  /// its own time limit, which is not shorter than the budget.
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
  /// [BotRequest.mustAct] is false.
  Future<Move?> chooseMove(BotRequest request);
}

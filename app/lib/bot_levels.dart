import 'package:tichu_bots/tichu_bots.dart';

import 'l10n/app_localizations.dart';

/// A bot level that the player can choose for a bot seat (E02-REQ-07).
///
/// The level names its bot by [botId]. Its name on the screen comes from
/// [level], see `botLevelName`. 2 levels can have one bot: the 2 levels of
/// the search bot differ in their limits [deals] and [budget] only
/// (E02-REQ-16). The player can change the limits of a level that has them
/// on the level screen (E02-REQ-22), see [withLimits].
final class BotLevel {
  const BotLevel({
    required this.level,
    required this.botId,
    required this.plays,
    this.information = InformationAccess.seatView,
    this.deals,
    this.budget,
  });

  /// The level of the bot with the specification [spec], with its limits.
  /// [levels] are the levels that the app offers: one of them must have the
  /// level number and the bot of [spec].
  factory BotLevel.of(BotSpec spec, List<BotLevel> levels) => BotLevel(
    level: spec.level,
    botId: spec.botId,
    plays: levels
        .firstWhere(
          (level) => level.level == spec.level && level.botId == spec.botId,
        )
        .plays,
    information: spec.information,
    deals: spec.playouts,
    budget: spec.budget,
  );

  /// The place of the level on the ladder of bot levels: the `level` of the
  /// bot specification that a match seats for it.
  final int level;

  /// The bot of the level, see `createBot`.
  final String botId;

  /// One line on how the level plays, in the language of the phone
  /// (E02-REQ-08).
  final String Function(AppLocalizations l10n) plays;

  /// What a bot of this level may know of the game state: the declared
  /// information of its bot specification (INV-2).
  final InformationAccess information;

  /// The most card distributions (deals) that a bot of this level plays
  /// out for one move, or null for a level whose bot does not search: the
  /// playout count of its bot specification (E02-REQ-21).
  final int? deals;

  /// The time budget of a bot of this level for one move, or null for a
  /// level whose bot does not search: the time budget of its bot
  /// specification (E02-REQ-15).
  final Duration? budget;

  /// True for a level with the 2 limits [deals] and [budget], a level of
  /// the search bot or of the expert bot: the level screen lets the player
  /// change them.
  bool get hasLimits => deals != null && budget != null;

  /// This level with other limits (E02-REQ-22).
  BotLevel withLimits({required int deals, required Duration budget}) =>
      BotLevel(
        level: level,
        botId: botId,
        plays: plays,
        information: information,
        deals: deals,
        budget: budget,
      );

  /// The bot specification that a match seats for this level, with [seed]:
  /// the bot id, the level, the declared information and the 2 limits. A
  /// search bot with both limits stops its search at the first one.
  BotSpec spec(int seed) => BotSpec(
    botId: botId,
    level: level,
    seed: seed,
    information: information,
    playouts: deals,
    budget: budget,
  );

  @override
  String toString() => 'BotLevel($level, $botId)';
}

String _randomPlays(AppLocalizations l10n) => l10n.levelRandomPlays;

String _rulesPlays(AppLocalizations l10n) => l10n.levelRulesPlays;

String _searchPlays(AppLocalizations l10n) => l10n.levelSearchPlays;

String _searchStrongPlays(AppLocalizations l10n) => l10n.levelSearchStrongPlays;

String _expertPlays(AppLocalizations l10n) => l10n.levelExpertPlays;

/// The deal limits that the level screen offers for a level with limits
/// (E02-REQ-22).
const List<int> searchDealsChoices = [20, 40, 80, 200, 400, 800];

/// The time limits that the level screen offers for a level with limits
/// (E02-REQ-22). The table gives each request a budget of 5 s, and it stops
/// waiting after 10 s (INV-6): a longer limit here would not hold.
const List<Duration> searchBudgetChoices = [
  Duration(milliseconds: 500),
  Duration(seconds: 1),
  Duration(seconds: 2),
  Duration(seconds: 4),
];

/// [budget] as a text in seconds: "1 s" for one second, "0.5 s" for half
/// a second.
String budgetText(AppLocalizations l10n, Duration budget) {
  final milliseconds = budget.inMilliseconds;
  return l10n.timeSeconds(
    milliseconds % 1000 == 0
        ? '${milliseconds ~/ 1000}'
        : (milliseconds / 1000)
              .toStringAsFixed(3)
              .replaceFirst(RegExp(r'0+$'), ''),
  );
}

/// The level "Random": the random bot.
const BotLevel randomBotLevel = BotLevel(
  level: RandomBot.level,
  botId: RandomBot.id,
  plays: _randomPlays,
);

/// The level "Rules": the heuristic bot.
const BotLevel rulesBotLevel = BotLevel(
  level: HeuristicBot.level,
  botId: HeuristicBot.id,
  plays: _rulesPlays,
);

/// The level "Search": the search bot with low limits.
///
/// The limits of the 2 search levels are the numbers that the level screen
/// shows at the start. The player can change them there (E02-REQ-22).
const BotLevel searchBotLevel = BotLevel(
  level: SearchBot.level,
  botId: SearchBot.id,
  plays: _searchPlays,
  deals: 40,
  budget: Duration(seconds: 1),
);

/// The level "Search, strong": the search bot with high limits.
const BotLevel searchStrongBotLevel = BotLevel(
  level: SearchBot.level + 1,
  botId: SearchBot.id,
  plays: _searchStrongPlays,
  deals: 200,
  budget: Duration(seconds: 4),
);

/// The level "Expert": the expert bot, which searches with a trained
/// network (E02-REQ-23).
///
/// A playout of this bot costs far more than one of the search bot, and a
/// search of a move with many candidates takes several times as long as
/// one with few. So the deal limit ends most searches, and the time limit
/// only cuts the long ones. A time limit that ends most searches leaves
/// the moves with many candidates, the difficult ones, with the fewest
/// deals: with 200 deals and 1 s the bot lost 19.2 ± 4.5 points a round
/// against the bot with 80 deals and no time limit.
const BotLevel expertBotLevel = BotLevel(
  level: ExpertBot.level,
  botId: ExpertBot.id,
  plays: _expertPlays,
  deals: 80,
  budget: Duration(seconds: 4),
);

/// The bot levels that the app offers, from the weakest to the strongest.
const List<BotLevel> appBotLevels = [
  randomBotLevel,
  rulesBotLevel,
  searchBotLevel,
  searchStrongBotLevel,
  expertBotLevel,
];

/// The level of each bot seat before the player has chosen one.
const BotLevel defaultBotLevel = rulesBotLevel;

/// The bot seats of a solo match in the order of the screens: the places
/// left, partner and right, as the player sees them from left to right.
/// A place is the number that `seatText` takes: 3, 2 and 1. The player
/// has seat 0, so the place of a bot is also its seat.
const List<int> botSeatPlaces = [3, 2, 1];

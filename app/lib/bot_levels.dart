import 'package:tichu_bots/tichu_bots.dart';

import 'l10n/app_localizations.dart';

/// A bot level that the player can choose for a bot seat (E02-REQ-07).
///
/// The level names its bot by [botId]. Its name on the screen comes from
/// [level], see `botLevelName`. 2 levels can have one bot: the 2 levels of
/// the search bot differ in their [budget] only (E02-REQ-16).
final class BotLevel {
  const BotLevel({
    required this.level,
    required this.botId,
    required this.plays,
    this.information = InformationAccess.seatView,
    this.budget,
  });

  /// The place of the level on the ladder of bot levels: the `level` of the
  /// bot specification that a match seats for it.
  final int level;

  /// The bot of the level, see `createBot`.
  final String botId;

  /// One sentence on how the level plays, in the language of the phone
  /// (E02-REQ-08).
  final String Function(AppLocalizations l10n) plays;

  /// What a bot of this level may know of the game state: the declared
  /// information of its bot specification (INV-2).
  final InformationAccess information;

  /// The time budget of a bot of this level for one move, or null for a
  /// level whose bot does not think: the time budget of its bot
  /// specification (E02-REQ-15).
  final Duration? budget;

  /// The bot specification that a match seats for this level, with [seed]:
  /// the bot id, the level, the declared information and the time budget.
  /// It holds no playout count, so a search bot searches by time.
  BotSpec spec(int seed) => BotSpec(
    botId: botId,
    level: level,
    seed: seed,
    information: information,
    budget: budget,
  );

  @override
  String toString() => 'BotLevel($level, $botId)';
}

String _randomPlays(AppLocalizations l10n) => l10n.levelRandomPlays;

String _rulesPlays(AppLocalizations l10n) => l10n.levelRulesPlays;

String _searchPlays(AppLocalizations l10n) =>
    l10n.levelSearchPlays(_seconds(searchBotLevel.budget!));

String _searchStrongPlays(AppLocalizations l10n) =>
    l10n.levelSearchStrongPlays(_seconds(searchStrongBotLevel.budget!));

/// [budget] in seconds for the text of a level: "1" for one second, "1.5"
/// for one and a half.
String _seconds(Duration budget) {
  final milliseconds = budget.inMilliseconds;
  if (milliseconds % 1000 == 0) return '${milliseconds ~/ 1000}';
  return (milliseconds / 1000)
      .toStringAsFixed(3)
      .replaceFirst(RegExp(r'0+$'), '');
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

/// The level "Search": the search bot with a short time budget.
///
/// The budgets of the 2 search levels are assumptions until Q has read the
/// bot report of matches on the phone (OKR-4). The table gives each request
/// a budget of 5 s, and it stops waiting after 10 s (INV-6).
const BotLevel searchBotLevel = BotLevel(
  level: SearchBot.level,
  botId: SearchBot.id,
  plays: _searchPlays,
  budget: Duration(seconds: 1),
);

/// The level "Search, strong": the search bot with a long time budget.
const BotLevel searchStrongBotLevel = BotLevel(
  level: SearchBot.level + 1,
  botId: SearchBot.id,
  plays: _searchStrongPlays,
  budget: Duration(seconds: 4),
);

/// The bot levels that the app offers, from the weakest to the strongest.
const List<BotLevel> appBotLevels = [
  randomBotLevel,
  rulesBotLevel,
  searchBotLevel,
  searchStrongBotLevel,
];

/// The level of each bot seat before the player has chosen one.
const BotLevel defaultBotLevel = rulesBotLevel;

/// The bot seats of a solo match in the order of the screens: the places
/// left, partner and right, as the player sees them from left to right.
/// A place is the number that `seatText` takes: 3, 2 and 1. The player
/// has seat 0, so the place of a bot is also its seat.
const List<int> botSeatPlaces = [3, 2, 1];

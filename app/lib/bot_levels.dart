import 'package:tichu_bots/tichu_bots.dart';

import 'l10n/app_localizations.dart';

/// A bot level that the player can choose for a bot seat (E02-REQ-07).
///
/// The level names its bot by [botId]. Its name on the screen comes from
/// [level], see `botLevelName`.
final class BotLevel {
  const BotLevel({
    required this.level,
    required this.botId,
    required this.plays,
    this.information = InformationAccess.seatView,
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

  @override
  String toString() => 'BotLevel($level, $botId)';
}

String _randomPlays(AppLocalizations l10n) => l10n.levelRandomPlays;

String _rulesPlays(AppLocalizations l10n) => l10n.levelRulesPlays;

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

/// The bot levels that the app offers, from the weakest to the strongest.
/// The 2 levels of the search bot come with story 4 of E02.
const List<BotLevel> appBotLevels = [randomBotLevel, rulesBotLevel];

/// The level of each bot seat before the player has chosen one.
const BotLevel defaultBotLevel = rulesBotLevel;

/// The bot seats of a solo match in the order of the screens: the places
/// left, partner and right, as the player sees them from left to right.
/// A place is the number that `seatText` takes: 3, 2 and 1. The player
/// has seat 0, so the place of a bot is also its seat.
const List<int> botSeatPlaces = [3, 2, 1];

import 'bot.dart';
import 'expert_bot.dart';
import 'heuristic_bot.dart';
import 'random_bot.dart';
import 'search_bot.dart';

/// The level of each bot on the ladder of bot levels, by bot id. The keys
/// are the bot ids that [createBot] knows.
const Map<String, int> botLevels = {
  RandomBot.id: RandomBot.level,
  HeuristicBot.id: HeuristicBot.level,
  SearchBot.id: SearchBot.level,
  ExpertBot.id: ExpertBot.level,
};

/// Builds the bot that [spec] names. The specification is all that a bot is
/// built from, so the app can build the same bot on another thread. A
/// search bot and the expert bot get the clock of the machine. They do not
/// read the clock when the specification holds a playout count and no time
/// budget.
///
/// Throws an [ArgumentError] when no bot has the id of [spec].
Bot createBot(BotSpec spec) => switch (spec.botId) {
  RandomBot.id => RandomBot(spec),
  HeuristicBot.id => HeuristicBot(spec),
  SearchBot.id => SearchBot(spec),
  ExpertBot.id => ExpertBot.trained(spec),
  _ => throw ArgumentError.value(spec.botId, 'spec.botId', 'unknown bot'),
};

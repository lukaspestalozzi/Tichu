import 'bot.dart';
import 'random_bot.dart';

/// Builds the bot that [spec] names. The specification is all that a bot is
/// built from, so the app can build the same bot on another thread.
///
/// Throws an [ArgumentError] when no bot has the id of [spec].
Bot createBot(BotSpec spec) => switch (spec.botId) {
  RandomBot.id => RandomBot(spec),
  _ => throw ArgumentError.value(spec.botId, 'spec.botId', 'unknown bot'),
};

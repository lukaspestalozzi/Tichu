/// The bot interface and the bots of the card game Tichu.
///
/// Pure Dart: no Flutter, no plugin. A bot proposes a move and never changes
/// a game state. A bot is built from its [BotSpec] alone, see [createBot].
library;

export 'src/bot.dart';
export 'src/create_bot.dart';
export 'src/expert_bot.dart';
export 'src/heuristic_bot.dart';
export 'src/heuristic_params.dart';
export 'src/random_bot.dart';
export 'src/search_bot.dart';

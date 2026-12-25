import 'dart:isolate';

import 'package:tichu_bots/tichu_bots.dart';
import 'package:tichu_engine/tichu_engine.dart' show Move;

/// Builds the bot of [spec] for a match on the phone: a bot that searches
/// (the search bot, the expert bot) as a bot whose searches run in another
/// isolate (E02-REQ-17), and every other bot as `createBot` builds it. The
/// random bot and the heuristic bot answer in far less than the time of
/// one screen frame.
///
/// Throws an [ArgumentError] when no bot has the id of [spec], and when
/// its bot does not take [spec].
Bot createAppBot(BotSpec spec) =>
    spec.botId == SearchBot.id || spec.botId == ExpertBot.id
    ? BackgroundSearchBot(spec)
    : createBot(spec);

/// The bot of [spec], a bot that searches, with each answer worked out in
/// another isolate: a search of a second or more does not stop the
/// user-interface thread (E02-REQ-17).
///
/// Each request starts a new isolate. There `createBot` builds the bot from
/// [spec] alone (AD-7), the bot answers the request, and the isolate ends.
/// These bots keep nothing between 2 requests that an answer depends on, so
/// the answer is the one that the bot gives in the thread of the caller.
/// An error in the other isolate is the error of the request.
///
/// A request that the table cancels cannot be stopped. Its isolate ends by
/// itself within the time budget of the bot, and the table drops the
/// answer.
final class BackgroundSearchBot implements Bot, DealCounter {
  /// Throws an [ArgumentError] when no bot takes [spec], and when its bot
  /// counts no deals and so does not search: the check runs here, at the
  /// start of the match, and not in the first request.
  BackgroundSearchBot(this.spec) {
    if (createBot(spec) is! DealCounter) {
      throw ArgumentError.value(spec.botId, 'spec.botId', 'does not search');
    }
  }

  @override
  final BotSpec spec;

  @override
  int? get fewestDeals => _fewestDeals;
  int? _fewestDeals;

  @override
  int get searches => _searches;
  int _searches = 0;

  @override
  int get dealsPlayed => _dealsPlayed;
  int _dealsPlayed = 0;

  @override
  int get searchesEndedByTime => _searchesEndedByTime;
  int _searchesEndedByTime = 0;

  @override
  Future<Move?> chooseMove(BotRequest request) async {
    final answer = await _searchInOtherIsolate(spec, request);
    final deals = answer.fewestDeals;
    final fewest = _fewestDeals;
    if (deals != null && (fewest == null || deals < fewest)) {
      _fewestDeals = deals;
    }
    _searches += answer.searches;
    _dealsPlayed += answer.dealsPlayed;
    _searchesEndedByTime += answer.searchesEndedByTime;
    return answer.move;
  }
}

/// The answer of a bot that searches to one request, and the counts of
/// its searches for this request, see [DealCounter]: [fewestDeals] is null
/// for an answer with no search.
typedef _Answer = ({
  Move? move,
  int? fewestDeals,
  int searches,
  int dealsPlayed,
  int searchesEndedByTime,
});

/// Answers [request] in a new isolate. A top-level function: the function
/// that goes to the other isolate holds [spec] and [request], which are
/// plain data, and nothing else.
Future<_Answer> _searchInOtherIsolate(BotSpec spec, BotRequest request) =>
    Isolate.run(() => _answer(spec, request), debugName: 'search bot');

Future<_Answer> _answer(BotSpec spec, BotRequest request) async {
  final bot = createBot(spec);
  final move = await bot.chooseMove(request);
  final counter = bot as DealCounter;
  return (
    move: move,
    fewestDeals: counter.fewestDeals,
    searches: counter.searches,
    dealsPlayed: counter.dealsPlayed,
    searchesEndedByTime: counter.searchesEndedByTime,
  );
}

import 'dart:isolate';

import 'package:tichu_bots/tichu_bots.dart';
import 'package:tichu_engine/tichu_engine.dart' show Move;

/// Builds the bot of [spec] for a match on the phone: a search bot whose
/// searches run in another isolate (E02-REQ-17), and every other bot as
/// `createBot` builds it. The random bot and the heuristic bot answer in
/// far less than the time of one screen frame.
///
/// Throws an [ArgumentError] when no bot has the id of [spec], and when
/// the search bot does not take [spec].
Bot createAppBot(BotSpec spec) =>
    spec.botId == SearchBot.id ? BackgroundSearchBot(spec) : createBot(spec);

/// The search bot of [spec], with each answer worked out in another
/// isolate: a search of a second or more does not stop the user-interface
/// thread (E02-REQ-17).
///
/// Each request starts a new isolate. There a [SearchBot] is built from
/// [spec] alone (AD-7), answers the request and ends. The search bot keeps
/// nothing between 2 requests that an answer depends on, so the answer is
/// the one that a search bot in the thread of the caller gives. An error in
/// the other isolate is the error of the request.
///
/// A request that the table cancels cannot be stopped. Its isolate ends by
/// itself within the time budget of the bot, and the table drops the
/// answer.
final class BackgroundSearchBot implements Bot, DealCounter {
  /// Throws an [ArgumentError] when the search bot does not take [spec]:
  /// the check runs here, at the start of the match, and not in the first
  /// request.
  BackgroundSearchBot(this.spec) {
    SearchBot(spec);
  }

  @override
  final BotSpec spec;

  @override
  int? get fewestDeals => _fewestDeals;
  int? _fewestDeals;

  @override
  Future<Move?> chooseMove(BotRequest request) async {
    final answer = await _searchInOtherIsolate(spec, request);
    final deals = answer.deals;
    final fewest = _fewestDeals;
    if (deals != null && (fewest == null || deals < fewest)) {
      _fewestDeals = deals;
    }
    return answer.move;
  }
}

/// The answer of a search bot to one request, and the number of deals of
/// its search: null for an answer with no search.
typedef _Answer = ({Move? move, int? deals});

/// Answers [request] in a new isolate. A top-level function: the function
/// that goes to the other isolate holds [spec] and [request], which are
/// plain data, and nothing else.
Future<_Answer> _searchInOtherIsolate(BotSpec spec, BotRequest request) =>
    Isolate.run(() => _answer(spec, request), debugName: 'search bot');

_Answer _answer(BotSpec spec, BotRequest request) {
  final bot = SearchBot(spec);
  final move = bot.choose(request);
  return (move: move, deals: bot.fewestDeals);
}

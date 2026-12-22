import 'package:tichu_engine/tichu_engine.dart';

import 'bot.dart';

/// A bot that plays random legal moves. It is the lowest level of the bot
/// ladder and the player of the crash-free simulation (OKR-1).
///
/// The bot does not choose uniformly among all legal moves. A uniform choice
/// calls Grand Tichu in half of all hands, the totals fall without end, and
/// no match reaches its target. So:
///
/// - When a call (Grand Tichu or Tichu) is among the legal moves, the bot
///   calls with a chance of 1 in 20.
/// - Else it picks one of the other legal moves, each with the same chance.
/// - When the seat need not act, the bot answers with a move in 1 of 4
///   requests and with "no move" in the others.
/// - The call request of the exchange (the phase `exchange`, and the seat
///   need not act) gets a call or "no move", and never exchange cards.
///
/// All randomness comes from the seed of the bot specification, so two bots
/// with the same seed give the same answers to the same requests.
final class RandomBot implements Bot {
  RandomBot(this.spec) : _rng = Rng(spec.seed);

  /// The bot id of this bot in a [BotSpec].
  static const String id = 'random';

  /// The place of this bot on the ladder of bot levels.
  static const int level = 0;

  @override
  final BotSpec spec;

  final Rng _rng;

  @override
  Future<Move?> chooseMove(BotRequest request) async {
    if (!request.mustAct && _rng.nextInt(4) != 0) return null;
    final view = request.view;
    if (!request.mustAct && view.phase == Phase.exchange) {
      // The call request: the engine also lists the exchange cards of the
      // seat, and they are no answer to it.
      final mayCall =
          view.calls[view.seat] == TichuCall.none &&
          view.hand.length == 14 &&
          !view.exchanged.contains(true);
      return mayCall && _rng.nextInt(20) == 0 ? const CallTichu() : null;
    }
    // The exchange lists 2,184 moves: the bot picks from the list of the
    // engine and makes no copy of it.
    final moves = legalMovesInView(view);
    final calls = moves.where(_isCall).toList();
    if (calls.isNotEmpty && _rng.nextInt(20) == 0) {
      return calls[_rng.nextInt(calls.length)];
    }
    final others = moves.length - calls.length;
    if (others == 0) {
      if (request.mustAct) {
        throw StateError('seat ${view.seat} must act with no move');
      }
      return null;
    }
    return moves
        .where((move) => !_isCall(move))
        .elementAt(_rng.nextInt(others));
  }

  static bool _isCall(Move move) =>
      move is CallTichu || (move is GrandTichuDecision && move.call);
}

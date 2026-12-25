import 'dart:typed_data';

import 'package:tichu_engine/tichu_engine.dart';

import '../bot.dart';
import '../heuristic_bot.dart';
import '../heuristic_params.dart';
import '../search_bot.dart';
import 'features.dart';
import 'move_net.dart';

/// The moves among which a seat chooses with the move network, and the
/// move of the heuristic bot among them.
final class MoveChoice {
  const MoveChoice(this.moves, this.heuristic);

  /// The moves. Null is the answer "no move" to a request that needs none.
  final List<Move?> moves;

  /// The index in [moves] of the move of the heuristic bot.
  final int heuristic;
}

/// A bot that plays the move to which the move network gives the highest
/// value. It searches nothing, so it answers in a few milliseconds.
///
/// The network was trained on what each move wins over the move of the
/// heuristic bot. So the bot is the heuristic bot with the changes of which
/// the network is sure enough, see [margin].
///
/// The network decides on Grand Tichu, on the Tichu calls, on every play
/// and pass, on a bomb out of turn and on the gift of the Dragon trick.
/// The exchange, the wish of the Mah Jong and "next round" are the answers
/// of the heuristic bot. A Tichu call comes at the call request before the
/// exchange or at a turn of the seat, never between the turns.
final class NeuralBot implements Bot, RoundPlayer {
  NeuralBot(
    this.spec,
    this.net, {
    this.margin = 0,
    this.keepsPartnerCall = false,
    HeuristicParams playerParams = const HeuristicParams(),
  }) : choices = MoveChoices(playerParams: playerParams);

  /// The bot id of this bot in a [BotSpec].
  static const String id = 'neural';

  @override
  final BotSpec spec;

  /// The move network of this bot.
  final MoveNet net;

  /// How much better than the move of the heuristic bot another move must
  /// be, in hundreds of points of a round, see [best].
  final double margin;

  /// True when the bot never plays its last cards while a call of its
  /// partner is open (the partner has called and no seat has finished),
  /// unless the heuristic bot does: that bot ends its hand only when it
  /// must.
  final bool keepsPartnerCall;

  /// The moves among which the bot chooses.
  final MoveChoices choices;

  final Uint16List _bits = Uint16List(512);

  @override
  Future<Move?> chooseMove(BotRequest request) async => choose(request);

  /// The answer of [chooseMove] with no future.
  @override
  Move? choose(BotRequest request, {bool mayCall = true}) {
    final choice = choices.of(request, mayCall: mayCall);
    if (choice == null) return choices.fixed(request);
    return choice.moves[best(request, choice)];
  }

  /// The value of each of [moves] for the seat of [request]: what the
  /// network expects the move to win over the move of the heuristic bot,
  /// in points of a round. [base] is the index of the move of the
  /// heuristic bot among [moves].
  List<double> valuesOf(BotRequest request, List<Move?> moves, int base) {
    final view = request.view;
    final judge = choices.judgeOf(view);
    net.setState(
      _bits,
      Features.encodeState(view, request.mustAct, judge, _bits),
    );
    return [
      for (var i = 0; i < moves.length; i++)
        100 *
            net.value(
              _bits,
              Features.encodeAction(
                view,
                moves[i],
                judge,
                _bits,
                isBase: i == base,
              ),
            ),
    ];
  }

  /// The index of the move of [choice] that the bot plays: the move with
  /// the highest value, when that value is more than [margin] above the
  /// value of the move of the heuristic bot, and else the move of the
  /// heuristic bot.
  int best(BotRequest request, MoveChoice choice) {
    final view = request.view;
    final moves = choice.moves;
    final judge = choices.judgeOf(view);
    net.setState(
      _bits,
      Features.encodeState(view, request.mustAct, judge, _bits),
    );
    double valueOf(int i) => net.value(
      _bits,
      Features.encodeAction(
        view,
        moves[i],
        judge,
        _bits,
        isBase: i == choice.heuristic,
      ),
    );
    final keeps =
        keepsPartnerCall &&
        view.phase == Phase.playing &&
        view.finishOrder.isEmpty &&
        view.calls[partnerOf(view.seat)] != TichuCall.none;
    var best = choice.heuristic;
    var bestValue = valueOf(best) + margin;
    for (var i = 0; i < moves.length; i++) {
      if (i == choice.heuristic) continue;
      final move = moves[i];
      if (keeps && move is PlayCards && move.cards.length == view.hand.length) {
        continue;
      }
      final value = valueOf(i);
      if (value > bestValue) {
        bestValue = value;
        best = i;
      }
    }
    return best;
  }
}

/// Lists the moves among which a seat chooses with the move network.
///
/// The exchange, the wish of the Mah Jong and "next round" are the answers
/// of the heuristic bot. A Tichu call comes at the call request before the
/// exchange or at a turn of the seat, never between the turns.
final class MoveChoices {
  MoveChoices({HeuristicParams playerParams = const HeuristicParams()})
    : _search = SearchBot(
        const BotSpec(
          botId: SearchBot.id,
          level: SearchBot.level,
          seed: 0,
          playouts: 1,
        ),
        playerParams: playerParams,
      ),
      _player = HeuristicBot(
        const BotSpec(
          botId: HeuristicBot.id,
          level: HeuristicBot.level,
          seed: 0,
        ),
        params: playerParams,
      );

  final SearchBot _search;
  final HeuristicBot _player;

  /// The judge of the hand of [view], with the numbers of the heuristic bot
  /// of this class.
  HandJudge judgeOf(SeatView view) => HandJudge(_player, view);

  /// The answer of the heuristic bot to a request for which [of] gives no
  /// choice.
  Move? fixed(BotRequest request) => _player.choose(request, mayCall: false);

  /// The move of the heuristic bot under the rules of this class: the move
  /// with the index [MoveChoice.heuristic] of [of], or the answer of
  /// [fixed] where [of] gives no choice. It costs less than [of].
  Move? heuristicMove(BotRequest request) {
    final view = request.view;
    return switch (view.phase) {
      Phase.exchange when !request.mustAct =>
        view.calls[view.seat] != TichuCall.none || view.exchanged.contains(true)
            ? null
            : _player.choose(request),
      Phase.playing when view.turn != view.seat => _player.choose(
        request,
        mayCall: false,
      ),
      _ => _player.choose(request),
    };
  }

  /// The moves among which the seat of [request] chooses. Null when the
  /// network has no say: the exchange, "next round", a request out of turn
  /// with no bomb, and a request with one move.
  ///
  /// With [mayCall] false a Tichu call is none of the moves.
  MoveChoice? of(BotRequest request, {bool mayCall = true}) {
    final view = request.view;
    final seat = view.seat;
    switch (view.phase) {
      case Phase.grandTichu:
        if (view.grandTichuDecided[seat]) return null;
        final wants = _player.choose(request) as GrandTichuDecision;
        return MoveChoice(const [
          GrandTichuDecision(false),
          GrandTichuDecision(true),
        ], wants.call ? 1 : 0);
      case Phase.exchange:
        if (request.mustAct ||
            !mayCall ||
            view.calls[seat] != TichuCall.none ||
            view.exchanged.contains(true)) {
          return null;
        }
        final wants = _player.choose(request) is CallTichu;
        return MoveChoice(const [null, CallTichu()], wants ? 1 : 0);
      case Phase.dragonGift:
        if (view.turn != seat) return null;
        final gift = _player.choose(request)!;
        return MoveChoice([
          gift,
          for (final move in legalMovesInView(view))
            if (move is GiveDragonTrick && move != gift) move,
        ], 0);
      case Phase.playing:
        if (view.hand.isEmpty) return null;
        final legal = legalMovesInView(view);
        if (view.turn != seat) {
          // A bomb out of turn, or no move.
          final heuristic = _player.choose(request, mayCall: false);
          final bombs = _search.representativeMoves(view, legal);
          if (bombs.isEmpty) return null;
          return MoveChoice([
            null,
            ?heuristic,
            for (final bomb in bombs)
              if (bomb != heuristic) bomb,
          ], heuristic == null ? 0 : 1);
        }
        final heuristic = _player.choose(request, mayCall: mayCall)!;
        final moves = <Move?>[
          heuristic,
          for (final move in legal)
            if ((move is Pass || (mayCall && move is CallTichu)) &&
                move != heuristic)
              move,
          for (final play in _search.representativeMoves(view, legal))
            if (play != heuristic) play,
        ];
        if (moves.length < 2) return null;
        return MoveChoice(moves, 0);
      case Phase.roundEnd || Phase.matchEnd:
        return null;
    }
  }
}

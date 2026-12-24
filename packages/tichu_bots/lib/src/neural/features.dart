import 'dart:typed_data';

import 'package:tichu_engine/tichu_engine.dart';

import '../heuristic_bot.dart';

/// What the move network reads: a seat view and one move of its seat, each
/// as a list of bits.
///
/// Every feature is one bit, so a view is the short list of the bits that
/// are set. The network adds up one column of its first layer for each of
/// them, and a file of training data stores a sample as packed bits.
///
/// All seats are counted from the seat of the view: 0 is the seat itself, 1
/// the next seat, 2 the partner and 3 the previous seat. A block of 56 bits
/// stands for a set of cards, one bit for each card id.
///
/// The layout is part of the format of the weight files and of the data
/// files: [layoutVersion] goes up with every change.
abstract final class Features {
  /// The version of the layout below.
  static const int layoutVersion = 3;

  // The card blocks of a view, in this order.
  static const int _hand = 0;
  static const int _unseen = 56;
  static const int _played = 112; // 4 blocks, by seat
  static const int _given = 336; // 3 blocks: to the seats 1, 2, 3
  static const int _received = 504; // 3 blocks: from the seats 1, 2, 3
  static const int _top = 672;

  // The other bits of a view.
  static const int _counts = 728; // 4 seats, 15 bits each: 0 to 14 cards
  static const int _calls = 788; // 4 seats: Tichu, Grand Tichu
  static const int _finished = 796; // 4 seats, 3 bits each: first to third
  static const int _phase = 808; // 5 bits, see [_phaseOf]
  static const int _topType = 813; // 9 types
  static const int _topLength = 822; // 15 bits: 0 to 14 cards
  static const int _topRank = 837; // 32 bits: 2 times the rank
  static const int _topSeat = 869; // 4 seats
  static const int _leads = 873; // 1 bit: the trick is empty
  static const int _passes = 874; // 4 seats
  static const int _turn = 878; // 4 seats
  static const int _wish = 882; // 13 ranks: 2 to Ace
  static const int _trickPoints = 895; // 25 bits, steps of 5 from -25
  static const int _teamPoints = 920; // 2 teams, 26 bits each, as above
  static const int _handCost = 972; // 32 bits, steps of 0.5 from -4

  /// The number of bits of a view.
  static const int stateBits = 1004;

  // The bits of a move.
  static const int _kind = 0; // 8 kinds, see [_kindOf]
  static const int _cards = 8;
  static const int _type = 64;
  static const int _length = 73;
  static const int _rank = 88;
  static const int _wished = 120;
  static const int _base = 133; // 1 bit: the move of the heuristic bot
  static const int _after = 134; // 56 bits: the hand after a play
  static const int _left = 190; // 15 bits: 0 to 14 cards after a play
  static const int _costAfter = 205; // 32 bits, steps of 0.5 from -4
  static const int _costChange = 237; // 32 bits, steps of 0.25 from -4
  static const int _strength = 269; // 11 bits, steps of 0.1 from 0

  /// The number of bits of a move.
  static const int actionBits = 280;

  /// The offsets of the card blocks among the bits of a view followed by
  /// the bits of a move: the training turns the suits of all blocks of a
  /// sample in the same way.
  static const List<int> cardBlocks = [
    _hand,
    _unseen,
    _played,
    _played + 56,
    _played + 112,
    _played + 168,
    _given,
    _given + 56,
    _given + 112,
    _received,
    _received + 56,
    _received + 112,
    _top,
    stateBits + _cards,
    stateBits + _after,
  ];

  /// Writes the bits of [view] that are set into [out], in rising order,
  /// and returns their number. [mustAct] is the value of the request.
  ///
  /// [judge] is the judge of the hand of [view].
  static int encodeState(
    SeatView view,
    bool mustAct,
    HandJudge judge,
    Uint16List out,
  ) {
    final seat = view.seat;
    var n = 0;
    int relative(int other) => (other - seat) & 3;

    final seen = Uint8List(Card.count);
    for (final card in view.hand) {
      seen[card.id] = 1;
    }
    final played = [for (var i = 0; i < seatCount; i++) Uint8List(Card.count)];
    void addPlays(List<TrickPlay> plays) {
      for (final play in plays) {
        final block = played[relative(play.seat)];
        for (final card in play.combination.cards) {
          block[card.id] = 1;
          seen[card.id] = 1;
        }
      }
    }

    for (final trick in view.tricks) {
      addPlays(trick.plays);
    }
    addPlays(view.trick);

    for (final card in view.hand) {
      out[n++] = _hand + card.id;
    }
    for (var id = 0; id < Card.count; id++) {
      if (seen[id] == 0) out[n++] = _unseen + id;
    }
    for (var i = 0; i < seatCount; i++) {
      final block = played[i];
      for (var id = 0; id < Card.count; id++) {
        if (block[id] != 0) out[n++] = _played + i * 56 + id;
      }
    }
    final given = view.given;
    if (given != null) {
      for (var i = 0; i < 3; i++) {
        out[n++] = _given + i * 56 + given[i].id;
      }
    }
    final received = view.received;
    if (received != null) {
      for (var i = 0; i < 3; i++) {
        out[n++] = _received + i * 56 + received[i].id;
      }
    }
    final top = view.trick.isEmpty ? null : view.trick.last;
    if (top != null) {
      final ids = [for (final card in top.combination.cards) card.id]..sort();
      for (final id in ids) {
        out[n++] = _top + id;
      }
    }

    for (var i = 0; i < seatCount; i++) {
      out[n++] = _counts + i * 15 + view.cardCounts[(seat + i) & 3];
    }
    for (var i = 0; i < seatCount; i++) {
      final call = view.calls[(seat + i) & 3];
      if (call == TichuCall.tichu) out[n++] = _calls + i * 2;
      if (call == TichuCall.grandTichu) out[n++] = _calls + i * 2 + 1;
    }
    final finished = <int>[];
    for (var place = 0; place < view.finishOrder.length && place < 3; place++) {
      finished.add(_finished + relative(view.finishOrder[place]) * 3 + place);
    }
    finished.sort();
    for (final bit in finished) {
      out[n++] = bit;
    }
    out[n++] = _phase + _phaseOf(view, mustAct);
    if (top == null) {
      out[n++] = _leads;
    } else {
      final combination = top.combination;
      out[n++] = _topType + combination.type.index;
      out[n++] = _topLength + combination.length;
      out[n++] = _topRank + _clamp(combination.rank2, 31);
      out[n++] = _topSeat + relative(top.seat);
    }
    final passes = [for (final other in view.passes) relative(other)]..sort();
    for (final i in passes) {
      out[n++] = _passes + i;
    }
    final turn = view.turn;
    if (turn != null) out[n++] = _turn + relative(turn);
    final wish = view.wish;
    if (wish != null) out[n++] = _wish + wish - 2;

    var trickPoints = 0;
    for (final play in view.trick) {
      for (final card in play.combination.cards) {
        trickPoints += card.points;
      }
    }
    out[n++] = _trickPoints + _clamp((trickPoints + 25) ~/ 5, 24);
    for (var team = 0; team < 2; team++) {
      var points = 0;
      for (final other in [seat + team, seat + team + 2]) {
        for (final card in view.won[other & 3]) {
          points += card.points;
        }
      }
      out[n++] = _teamPoints + team * 26 + _clamp((points + 25) ~/ 5, 25);
    }
    out[n++] = _handCost + _clamp(((judge.handCost + 4) * 2).round(), 31);
    return n;
  }

  /// Writes the bits of [move] that are set into [out], in rising order,
  /// and returns their number. Null is the answer "no move" to a request
  /// that needs none. [view] is the view in which the seat makes the move.
  ///
  /// [isBase] says that [move] is the move of the heuristic bot in this
  /// view: the network learns what every other move wins over this one, so
  /// it has to know which one it is.
  ///
  /// An exchange and "next round" are no moves of the network.
  static int encodeAction(
    SeatView view,
    Move? move,
    HandJudge judge,
    Uint16List out, {
    required bool isBase,
  }) {
    var n = 0;
    out[n++] = _kind + _kindOf(view, move);
    if (move is PlayCards) {
      final ids = [for (final card in move.cards) card.id]..sort();
      for (final id in ids) {
        out[n++] = _cards + id;
      }
      final top = view.trick.isEmpty ? null : view.trick.last.combination;
      final combination = classify(
        move.cards,
        phoenixAs: move.phoenixAs,
      )!.playedOn(top);
      out[n++] = _type + combination.type.index;
      out[n++] = _length + combination.length;
      out[n++] = _rank + _clamp(combination.rank2, 31);
      final wish = move.wish;
      if (wish != null) out[n++] = _wished + wish - 2;
    }
    if (isBase) out[n++] = _base;
    if (move is PlayCards) {
      var left = 0;
      for (final card in view.hand) {
        if (!move.cards.contains(card)) {
          out[n++] = _after + card.id;
          left++;
        }
      }
      out[n++] = _left + left;
      final top = view.trick.isEmpty ? null : view.trick.last.combination;
      final after = judge.costAfter(move.cards);
      out[n++] = _costAfter + _clamp(((after + 4) * 2).round(), 31);
      out[n++] =
          _costChange + _clamp(((after - judge.handCost + 4) * 4).round(), 31);
      final combination = classify(move.cards, phoenixAs: move.phoenixAs)!;
      out[n++] =
          _strength +
          _clamp((judge.strengthOf(combination, top) * 10).round(), 10);
    }
    return n;
  }

  static int _clamp(int value, int max) =>
      value < 0 ? 0 : (value > max ? max : value);

  /// 0 Grand Tichu, 1 the call request before the exchange, 2 the seat is
  /// on turn, 3 a request for a move out of turn, 4 the gift of the Dragon
  /// trick.
  static int _phaseOf(SeatView view, bool mustAct) => switch (view.phase) {
    Phase.grandTichu => 0,
    Phase.exchange => 1,
    Phase.dragonGift => 4,
    _ => mustAct ? 2 : 3,
  };

  /// 0 pass, 1 play, 2 Tichu, 3 Grand Tichu, 4 no Grand Tichu, 5 the Dragon
  /// trick to the next seat, 6 to the previous seat, 7 no move.
  static int _kindOf(SeatView view, Move? move) => switch (move) {
    null => 7,
    Pass() => 0,
    PlayCards() => 1,
    CallTichu() => 2,
    GrandTichuDecision(:final call) => call ? 3 : 4,
    GiveDragonTrick(:final toSeat) => ((toSeat - view.seat) & 3) == 1 ? 5 : 6,
    _ => throw ArgumentError.value(move, 'move', 'no move of the network'),
  };
}

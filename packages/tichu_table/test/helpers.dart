import 'dart:async';

import 'package:tichu_bots/tichu_bots.dart';
import 'package:tichu_engine/tichu_engine.dart';
import 'package:tichu_table/tichu_table.dart';

/// The specification of the random bot of [seat] in the match with [seed].
BotSpec randomSpec(int seed, int seat) =>
    BotSpec(botId: RandomBot.id, seed: seed * 4 + seat);

/// Four random bot drivers for the match with [seed].
List<SeatDriver> randomDrivers(int seed) => [
  for (var seat = 0; seat < seatCount; seat++)
    BotDriver.fromSpec(randomSpec(seed, seat)),
];

/// A short match: a target of 300 points.
MatchSetup shortMatch(int seed) => MatchSetup(seed: seed, targetPoints: 300);

/// A bot that passes each request to [onRequest] and then answers like the
/// random bot.
class RecordingBot implements Bot {
  RecordingBot(this.spec, {this.onRequest}) : _inner = RandomBot(spec);

  @override
  final BotSpec spec;
  final Bot _inner;
  final void Function(BotRequest request)? onRequest;
  final requests = <BotRequest>[];

  @override
  Future<Move?> chooseMove(BotRequest request) {
    requests.add(request);
    onRequest?.call(request);
    return _inner.chooseMove(request);
  }
}

/// A bot that never answers its first [silentRequests] requests (all
/// requests when null) and then answers like the random bot.
class SilentBot implements Bot {
  SilentBot(this.spec, {this.silentRequests}) : _inner = RandomBot(spec);

  @override
  final BotSpec spec;
  final Bot _inner;
  final int? silentRequests;
  int requests = 0;

  @override
  Future<Move?> chooseMove(BotRequest request) {
    requests++;
    final silent = silentRequests;
    if (silent == null || requests <= silent) {
      return Completer<Move?>().future;
    }
    return _inner.chooseMove(request);
  }
}

/// A bot that answers its first request after [delay] with a Grand Tichu
/// call, and then answers like the random bot.
class LateBot implements Bot {
  LateBot(this.spec, this.delay) : _inner = RandomBot(spec);

  @override
  final BotSpec spec;
  final Duration delay;
  final Bot _inner;
  int requests = 0;
  bool answeredLate = false;

  @override
  Future<Move?> chooseMove(BotRequest request) async {
    if (++requests > 1) return _inner.chooseMove(request);
    await Future<void>.delayed(delay);
    answeredLate = true;
    return const GrandTichuDecision(true);
  }
}

/// A bot that proposes a move that is never legal: the Dragon and the Dog
/// in one play.
class IllegalBot implements Bot {
  IllegalBot(this.spec);

  static final Move illegalMove = PlayCards([Card.dragon, Card.dog]);

  @override
  final BotSpec spec;
  int requests = 0;
  int mustActRequests = 0;

  @override
  Future<Move?> chooseMove(BotRequest request) async {
    requests++;
    if (request.mustAct) mustActRequests++;
    return illegalMove;
  }
}

/// A bot that gives no move for its first [nullAnswers] requests, also when
/// it must act, and then answers like the random bot.
class NoMoveBot implements Bot {
  NoMoveBot(this.spec, this.nullAnswers) : _inner = RandomBot(spec);

  @override
  final BotSpec spec;
  final int nullAnswers;
  final Bot _inner;
  int requests = 0;
  int mustActNulls = 0;

  @override
  Future<Move?> chooseMove(BotRequest request) async {
    if (++requests > nullAnswers) return _inner.chooseMove(request);
    if (request.mustAct) mustActNulls++;
    return null;
  }
}

/// A bot that throws when [when] is true for a request, and else answers
/// like the random bot.
class ThrowingBot implements Bot {
  ThrowingBot(this.spec, {this.when}) : _inner = RandomBot(spec);

  @override
  final BotSpec spec;
  final bool Function(BotRequest request)? when;
  final Bot _inner;

  @override
  Future<Move?> chooseMove(BotRequest request) async {
    if (when?.call(request) ?? true) throw StateError('boom');
    return _inner.chooseMove(request);
  }
}

/// A human driver for tests, with no user interface.
///
/// For a seat that must act it proposes the fallback move of the engine.
/// Before that it proposes a pass in the phase `grandTichu`, which is
/// illegal, until the table has rejected [illegalProposals] moves. It never
/// answers a request about optional moves, except every third one, which it
/// declines.
class ScriptedHuman implements SeatDriver {
  ScriptedHuman(this.name, {this.illegalProposals = 0});

  final String name;
  final int illegalProposals;
  final requests = <MoveRequest>[];
  final rejections = <(Move, RejectReason)>[];

  /// The number of requests at the time of each rejection: the index of
  /// the request that follows the rejection.
  final requestsAtRejection = <int>[];
  int cancels = 0;
  int optionalRequests = 0;

  @override
  SeatHolder get holder => HumanHolder(name);

  @override
  Future<Move?> requestMove(MoveRequest request) async {
    requests.add(request);
    if (!request.mustAct) {
      if (++optionalRequests % 3 == 0) return null;
      return Completer<Move?>().future;
    }
    if (rejections.length < illegalProposals &&
        request.state.phase == Phase.grandTichu) {
      return const Pass();
    }
    return fallbackMove(request.state, request.seat);
  }

  @override
  void cancelRequest() => cancels++;

  @override
  void moveRejected(Move move, RejectReason reason) {
    rejections.add((move, reason));
    requestsAtRejection.add(requests.length);
  }
}

/// A human driver that never answers.
class WaitingHuman implements SeatDriver {
  final requests = <MoveRequest>[];
  int cancels = 0;

  /// True while the table waits for this driver.
  bool get hasOpenRequest => requests.length > cancels;

  @override
  SeatHolder get holder => const HumanHolder('Q');

  @override
  Future<Move?> requestMove(MoveRequest request) {
    requests.add(request);
    return Completer<Move?>().future;
  }

  @override
  void cancelRequest() => cancels++;

  @override
  void moveRejected(Move move, RejectReason reason) {}
}

/// A human driver that calls Tichu in the exchange of each round, before it
/// gives its cards, until the table rejects a call. Otherwise it proposes
/// the fallback move of the engine and makes no optional move.
class CallingHuman implements SeatDriver {
  final rejections = <(Move, RejectReason)>[];

  @override
  SeatHolder get holder => const HumanHolder('Q');

  @override
  Future<Move?> requestMove(MoveRequest request) async {
    if (!request.mustAct) return Completer<Move?>().future;
    final state = request.state;
    if (state.phase == Phase.exchange &&
        state.calls[request.seat] == TichuCall.none &&
        rejections.isEmpty) {
      return const CallTichu();
    }
    return fallbackMove(state, request.seat);
  }

  @override
  void cancelRequest() {}

  @override
  void moveRejected(Move move, RejectReason reason) =>
      rejections.add((move, reason));
}

/// A bot that blocks its thread for [block] and then answers with a Grand
/// Tichu call on its first request. After that it answers like the random
/// bot.
class BlockingBot implements Bot {
  BlockingBot(this.spec, this.block) : _inner = RandomBot(spec);

  @override
  final BotSpec spec;
  final Duration block;
  final Bot _inner;
  int requests = 0;

  @override
  Future<Move?> chooseMove(BotRequest request) {
    if (++requests > 1) return _inner.chooseMove(request);
    final watch = Stopwatch()..start();
    while (watch.elapsed < block) {}
    return Future.value(const GrandTichuDecision(true));
  }
}

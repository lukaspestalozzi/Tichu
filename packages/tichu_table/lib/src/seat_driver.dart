import 'package:tichu_bots/tichu_bots.dart';
import 'package:tichu_engine/tichu_engine.dart';

/// Who holds a seat: a human or a bot. The table snapshot carries one holder
/// for each seat, so every phone can show who plays and what a bot may know
/// (INV-2).
///
/// The JSON form (AD-8) has a `type` field: `human` with the name, or `bot`
/// with the bot specification. The bot specification of a seat lives here
/// and not in the match setup.
///
/// A human holder that waits for its player has the field `waiting`, and a
/// stand-in bot has the field `standInFor` (E03-REQ-19, E03-REQ-20). Both
/// fields are optional: a form with no such field reads as a holder with
/// its player and as a bot of the table, so the schema version stays.
sealed class SeatHolder {
  const SeatHolder();

  /// Reads the JSON form that [toJson] writes.
  ///
  /// Throws a [FormatException] for an unknown type and for malformed
  /// input.
  factory SeatHolder.fromJson(Object? json) {
    final object = JsonObject(json, 'seat holder');
    final fields = json as Map<String, Object?>;
    final type = object.string('type');
    return switch (type) {
      HumanHolder._type => HumanHolder(
        object.string('name'),
        waiting:
            fields.containsKey(HumanHolder._waitingKey) &&
            object.boolean(HumanHolder._waitingKey),
      ),
      BotHolder._type => BotHolder(
        BotSpec.fromJson(object.value('spec')),
        standInFor: fields.containsKey(BotHolder._standInForKey)
            ? object.string(BotHolder._standInForKey)
            : null,
      ),
      _ => throw FormatException('seat holder: unknown type $type'),
    };
  }

  /// The JSON form of the holder.
  Map<String, Object?> toJson();
}

/// A human holds the seat.
final class HumanHolder extends SeatHolder {
  const HumanHolder(this.name, {this.waiting = false});

  static const String _type = 'human';
  static const String _waitingKey = 'waiting';

  /// The name that the player chose.
  final String name;

  /// True when the seat waits for its player: the link to the phone of the
  /// player has ended (E03-REQ-19).
  final bool waiting;

  @override
  Map<String, Object?> toJson() => {
    'type': _type,
    'name': name,
    if (waiting) _waitingKey: true,
  };

  @override
  bool operator ==(Object other) =>
      other is HumanHolder && other.name == name && other.waiting == waiting;

  @override
  int get hashCode => Object.hash(HumanHolder, name, waiting);

  @override
  String toString() => 'HumanHolder($name${waiting ? ', waiting' : ''})';
}

/// A bot holds the seat.
final class BotHolder extends SeatHolder {
  const BotHolder(this.spec, {this.standInFor});

  static const String _type = 'bot';
  static const String _standInForKey = 'standInFor';

  /// The bot specification, with the declared information access.
  final BotSpec spec;

  /// The name of the player that the bot stands in for (E03-REQ-20). Null
  /// for a bot that holds its seat from the start of the match.
  final String? standInFor;

  @override
  Map<String, Object?> toJson() => {
    'type': _type,
    'spec': spec.toJson(),
    _standInForKey: ?standInFor,
  };

  @override
  bool operator ==(Object other) =>
      other is BotHolder &&
      other.spec == spec &&
      other.standInFor == standInFor;

  @override
  int get hashCode => Object.hash(BotHolder, spec, standInFor);

  @override
  String toString() =>
      'BotHolder($spec${standInFor == null ? '' : ', stand-in for $standInFor'})';
}

/// What the table asks the driver of a seat.
final class MoveRequest {
  const MoveRequest({
    required this.stateVersion,
    required this.state,
    required this.seat,
    required this.mustAct,
    required this.budget,
    this.botAnswered,
  });

  /// The state version of the table snapshot that the request belongs to.
  final int stateVersion;

  /// The game state. A driver passes on only what its player may know: a
  /// bot driver builds the input of its bot from the declared information
  /// access.
  final GameState state;

  /// The seat that the driver plays.
  final int seat;

  /// True when the match waits for a move of this seat. False when the
  /// table asks for an optional move only: a Tichu call or a bomb out of
  /// turn. A bot seat also gets such a request at the start of the exchange,
  /// before any seat gives its cards: the call request. Its answer is a
  /// Tichu call or no move, and never exchange cards.
  final bool mustAct;

  /// The time budget of a bot. A human has no time limit.
  final Duration budget;

  /// Tells the table that the bot of the seat has given its answer. Null in
  /// the request to a human seat.
  ///
  /// The table measures the thinking time of a bot from the request to the
  /// answer of the driver (OKR-4). A driver that holds the answer of its bot
  /// back, as the bot pace of a local game session does, calls this in the
  /// moment when the bot answers: the thinking time of the request then ends
  /// there, and the wait of the driver is not in it. Only the first call of
  /// a request counts. The call changes nothing else: the time limit of the
  /// table runs until the answer of the driver, and the measured time never
  /// changes a move.
  final void Function()? botAnswered;
}

/// The player of one seat, as the table loop sees it: a local human, a
/// remote human or a bot.
///
/// The table has at most one open request for a driver. A request is open
/// from [requestMove] until its future completes or until the table calls
/// [cancelRequest]. The table drops the answer to a request that is not
/// open any more. It also drops an answer that comes in the same moment as
/// the accepted move of another seat: every answer belongs to one game
/// state. The driver then gets a new request when its seat still has a move.
///
/// The table reads [holder] to tell a bot from a human. For a bot it sets a
/// time limit and plays the fallback move of the engine for a late or
/// illegal answer. For a human it has no time limit, and an illegal proposal
/// goes back to the driver with [moveRejected].
abstract interface class SeatDriver {
  /// Who holds the seat. Must not change during the life of the driver.
  SeatHolder get holder;

  /// Asks for a move.
  ///
  /// The future completes with the proposed move. It may complete with null
  /// only when [MoveRequest.mustAct] is false: the seat makes none of its
  /// optional moves in this game state.
  Future<Move?> requestMove(MoveRequest request);

  /// The table no longer waits for an answer to the open request: another
  /// seat moved, the time limit passed, or the table has a new driver for
  /// the seat.
  void cancelRequest();

  /// The engine rejected [move], the answer of this driver to its last
  /// request. The table calls this for a human only and then opens a new
  /// request.
  void moveRejected(Move move, RejectReason reason);
}

/// The driver of a bot seat.
///
/// It builds the input of the bot from the information access that the bot
/// specification declares (AD-7). A bot with "seat view" gets the seat view
/// of its seat and the time budget, nothing else.
final class BotDriver implements SeatDriver {
  /// A driver for [bot]. With [standInFor] the bot is a stand-in: the
  /// holder names the player whose seat it plays.
  BotDriver(this.bot, {this.standInFor});

  /// A driver for the bot that [spec] names, see [createBot].
  BotDriver.fromSpec(BotSpec spec) : bot = createBot(spec), standInFor = null;

  final Bot bot;

  /// See [BotHolder.standInFor].
  final String? standInFor;

  @override
  SeatHolder get holder => BotHolder(bot.spec, standInFor: standInFor);

  @override
  Future<Move?> requestMove(MoveRequest request) => bot.chooseMove(
    BotRequest(
      view: switch (bot.spec.information) {
        InformationAccess.seatView => viewFor(request.state, request.seat),
      },
      mustAct: request.mustAct,
      budget: request.budget,
    ),
  );

  /// A bot has no way to stop. The table drops its late answer.
  @override
  void cancelRequest() {}

  /// The table never calls this for a bot: it plays the fallback move.
  @override
  void moveRejected(Move move, RejectReason reason) {}
}

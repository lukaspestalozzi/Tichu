import 'dart:convert';
import 'dart:typed_data';

import 'package:tichu_bots/tichu_bots.dart';
import 'package:tichu_engine/tichu_engine.dart';

import 'table.dart';

/// The version of the table protocol: the messages between the host of a
/// table and its joiners. Every message carries it. A host refuses a joiner
/// with another value (E03-REQ-03).
const int tableProtocolVersion = 1;

/// A person at a table, before the match starts.
final class TablePlayer {
  const TablePlayer({required this.id, required this.name});

  /// A random text that the phone of the player made one time. The host
  /// knows a player by it when the player comes back (story 2 of E03).
  final String id;

  /// The name that the player chose.
  final String name;

  @override
  bool operator ==(Object other) =>
      other is TablePlayer && other.id == id && other.name == name;

  @override
  int get hashCode => Object.hash(id, name);

  @override
  String toString() => 'TablePlayer($id, $name)';
}

/// Who holds each seat of an open table: 4 seats, each empty or a player.
/// Immutable.
///
/// The seating names the players from the opening of the table on. After
/// the start of the match the table snapshot names the holder of each seat,
/// and the seating changes only when a new player gets a bot seat
/// (E03-REQ-55). The host knows a player that comes back by the player id
/// in it (E03-REQ-22).
final class Seating {
  /// A seating. [seats] holds the player of each seat, or null for an
  /// empty seat. Throws an [ArgumentError] unless it has 4 entries.
  Seating(List<TablePlayer?> seats)
    : seats = List<TablePlayer?>.unmodifiable(seats) {
    if (seats.length != seatCount) {
      throw ArgumentError.value(seats, 'seats', 'must hold 4 seats');
    }
  }

  /// The seating of a table with nobody.
  static final Seating empty = Seating(List.filled(seatCount, null));

  /// The player of each seat, or null for an empty seat.
  final List<TablePlayer?> seats;

  /// The player of [seat], or null for an empty seat.
  TablePlayer? operator [](int seat) => seats[seat];

  /// The numbers of the empty seats, lowest first.
  List<int> get emptySeats => [
    for (var seat = 0; seat < seatCount; seat++)
      if (seats[seat] == null) seat,
  ];

  /// This seating with [player] in [seat], or with an empty [seat].
  Seating withSeat(int seat, TablePlayer? player) {
    RangeError.checkValidIndex(seat, seats, 'seat');
    return Seating([...seats]..[seat] = player);
  }

  /// This seating with the holders of the seats [a] and [b] swapped.
  Seating swapped(int a, int b) {
    RangeError.checkValidIndex(a, seats, 'a');
    RangeError.checkValidIndex(b, seats, 'b');
    return Seating(
      [...seats]
        ..[a] = seats[b]
        ..[b] = seats[a],
    );
  }

  @override
  bool operator ==(Object other) {
    if (other is! Seating) return false;
    for (var seat = 0; seat < seatCount; seat++) {
      if (other.seats[seat] != seats[seat]) return false;
    }
    return true;
  }

  @override
  int get hashCode => Object.hashAll(seats);

  @override
  String toString() => 'Seating($seats)';
}

/// Why the host refuses a joiner. The app turns the code into text.
enum RefuseReason {
  /// The joiner names another protocol version or schema version.
  versionMismatch,

  /// Every seat of the table is held. During a match: no bot holds a seat
  /// from the start, so no seat is there for a new player (E03-REQ-25).
  tableFull,
}

/// How the host answers a proposal.
enum ProposalResult {
  /// The table accepted the move. The snapshot with the new game state was
  /// sent before this answer.
  accepted,

  /// The rules engine rejected the move.
  rejected,

  /// The proposal names a state version that is not the current one. The
  /// host passed nothing to the table.
  stale,
}

/// A message of the table protocol.
///
/// This file is the only place that knows the form of the messages on the
/// link. The form is UTF-8 JSON: an object with the protocol version, a
/// `type` and the fields of the message. A table snapshot and a move in a
/// message have the JSON form of AD-8, unchanged.
///
/// A joiner sends [Hello] and [Proposal]. The host sends [Refused],
/// [SeatingMessage], [SnapshotMessage], [Answer] and [TableEnded].
sealed class TableMessage {
  const TableMessage();

  /// Reads the bytes that [toBytes] writes.
  ///
  /// Bytes from a link are input from outside the program. The decoder
  /// throws a [FormatException], and no other exception, for bytes that
  /// are no UTF-8 text or no JSON, for an unknown type, for another
  /// protocol version, and for malformed input: a missing field, a wrong
  /// type, a value out of range.
  ///
  /// A [Hello] and a [Refused] are read whatever protocol version they
  /// name: they are how a host and a joiner of 2 versions tell each other
  /// that they do not fit. So their form must not change with the protocol
  /// version.
  factory TableMessage.fromBytes(Uint8List bytes) {
    // Both decoders throw a [FormatException] for bad input.
    final json = jsonDecode(utf8.decode(bytes));
    final object = JsonObject(json, 'table message');
    final version = object.integer(_versionKey);
    final type = object.string(_typeKey);
    if (type != Hello._type &&
        type != Refused._type &&
        version != tableProtocolVersion) {
      throw FormatException(
        'table message: protocol version $version, expected '
        '$tableProtocolVersion',
      );
    }
    switch (type) {
      case Hello._type:
        return Hello(
          protocolVersion: version,
          engineSchema: object.integer(Hello._engineKey),
          tableSchema: object.integer(Hello._tableKey),
          playerId: object.string('playerId'),
          playerName: object.string('playerName'),
        );
      case Refused._type:
        return Refused(object.enumValue('reason', RefuseReason.values));
      case SeatingMessage._type:
        final seating = Seating(
          jsonListOf(
            object.value('seats'),
            'table message.seats',
            _playerFromJson,
            length: seatCount,
          ),
        );
        final yourSeat = object.integerOrNull(
          'yourSeat',
          min: 0,
          max: seatCount - 1,
        );
        if (yourSeat != null && seating[yourSeat] == null) {
          throw FormatException(
            'table message.yourSeat: the seat $yourSeat is empty',
          );
        }
        // The 2 fields of story 4 of E03 are optional: a host that sets
        // neither sends neither.
        final fields = json as Map<String, Object?>;
        final bots = <int, BotSpec>{};
        if (fields.containsKey(SeatingMessage._botsKey)) {
          final specs = jsonListOf(
            object.value(SeatingMessage._botsKey),
            'table message.bots',
            (json, _) => json == null ? null : BotSpec.fromJson(json),
            length: seatCount,
          );
          for (final (seat, spec) in specs.indexed) {
            if (spec == null) continue;
            if (seating[seat] != null) {
              throw FormatException(
                'table message.bots: the seat $seat has a player',
              );
            }
            bots[seat] = spec;
          }
        }
        return SeatingMessage(
          seating,
          yourSeat: yourSeat,
          bots: bots,
          targetPoints: fields.containsKey(SeatingMessage._targetKey)
              ? object.integer(SeatingMessage._targetKey, min: 1)
              : null,
        );
      case TableEnded._type:
        return const TableEnded();
      case SnapshotMessage._type:
        return SnapshotMessage(
          TableSnapshot.fromJson(object.value('snapshot')),
        );
      case Proposal._type:
        return Proposal(
          id: object.integer('id', min: 0),
          stateVersion: object.integer('stateVersion', min: 0),
          move: Move.fromJson(object.value('move')),
        );
      case Answer._type:
        final id = object.integer('proposalId', min: 0);
        final result = object.enumValue('result', ProposalResult.values);
        if (result == ProposalResult.rejected) {
          return Answer.rejected(
            id,
            object.enumValue('reason', RejectReason.values),
          );
        }
        if ((json as Map<String, Object?>)['reason'] != null) {
          throw FormatException(
            'table message.reason: an answer "${result.name}" has no reason',
          );
        }
        return result == ProposalResult.accepted
            ? Answer.accepted(id)
            : Answer.stale(id);
      default:
        throw FormatException('table message: unknown type $type');
    }
  }

  static const String _versionKey = 'protocolVersion';
  static const String _typeKey = 'type';

  /// The JSON form of the message, with the protocol version and the type.
  Map<String, Object?> toJson();

  /// The bytes of the message on the link: the UTF-8 text of [toJson].
  Uint8List toBytes() => utf8.encode(jsonEncode(toJson()));
}

/// The JSON form of a message with the type name [type] and its [fields].
Map<String, Object?> _messageJson(
  String type,
  Map<String, Object?> fields, {
  int protocolVersion = tableProtocolVersion,
}) => {
  TableMessage._versionKey: protocolVersion,
  TableMessage._typeKey: type,
  ...fields,
};

TablePlayer? _playerFromJson(Object? json, String what) {
  if (json == null) return null;
  final object = JsonObject(json, what);
  return TablePlayer(id: object.string('id'), name: object.string('name'));
}

/// The first message of a joiner: it asks for a seat (E03-REQ-02).
final class Hello extends TableMessage {
  /// A hello of this build, when the caller gives no version.
  const Hello({
    required this.playerId,
    required this.playerName,
    this.protocolVersion = tableProtocolVersion,
    this.engineSchema = engineSchemaVersion,
    this.tableSchema = tableSchemaVersion,
  });

  static const String _type = 'hello';
  static const String _engineKey = 'engineSchemaVersion';
  static const String _tableKey = 'tableSchemaVersion';

  /// The version of the table protocol that the joiner speaks.
  final int protocolVersion;

  /// The schema version of the game state and the move of the joiner.
  final int engineSchema;

  /// The schema version of the table snapshot of the joiner.
  final int tableSchema;

  /// The id of the player, see [TablePlayer.id].
  final String playerId;

  /// The name of the player.
  final String playerName;

  /// True when the joiner names the 3 versions of this build.
  bool get versionsMatch =>
      protocolVersion == tableProtocolVersion &&
      engineSchema == engineSchemaVersion &&
      tableSchema == tableSchemaVersion;

  @override
  Map<String, Object?> toJson() => _messageJson(_type, {
    _engineKey: engineSchema,
    _tableKey: tableSchema,
    'playerId': playerId,
    'playerName': playerName,
  }, protocolVersion: protocolVersion);

  @override
  bool operator ==(Object other) =>
      other is Hello &&
      other.protocolVersion == protocolVersion &&
      other.engineSchema == engineSchema &&
      other.tableSchema == tableSchema &&
      other.playerId == playerId &&
      other.playerName == playerName;

  @override
  int get hashCode => Object.hash(
    Hello,
    protocolVersion,
    engineSchema,
    tableSchema,
    playerId,
    playerName,
  );

  @override
  String toString() =>
      'Hello($playerId, $playerName, protocol $protocolVersion, '
      'engine $engineSchema, table $tableSchema)';
}

/// The answer of the host to a [Hello] that gets no seat. The host ends the
/// link after it.
final class Refused extends TableMessage {
  const Refused(this.reason);

  static const String _type = 'refused';

  final RefuseReason reason;

  @override
  Map<String, Object?> toJson() => _messageJson(_type, {'reason': reason.name});

  @override
  bool operator ==(Object other) => other is Refused && other.reason == reason;

  @override
  int get hashCode => Object.hash(Refused, reason);

  @override
  String toString() => 'Refused(${reason.name})';
}

/// The seating of the table, for one joiner (E03-REQ-07). The seating is a
/// message of its own, because a table snapshot needs a game state.
///
/// The host sends it at each change of the seating, and to a phone that
/// says hello during the match: a player that is back, or a new player
/// that waits for a seat (E03-REQ-22, E03-REQ-25).
final class SeatingMessage extends TableMessage {
  /// The seating for the joiner at [yourSeat], with what the host player
  /// chose for the match: [bots] and [targetPoints].
  SeatingMessage(
    this.seating, {
    required this.yourSeat,
    Map<int, BotSpec> bots = const {},
    this.targetPoints,
  }) : bots = Map<int, BotSpec>.unmodifiable(bots);

  static const String _type = 'seating';
  static const String _botsKey = 'bots';
  static const String _targetKey = 'targetPoints';

  final Seating seating;

  /// The seat of the joiner that gets the message. Null for a player that
  /// waits for a seat.
  final int? yourSeat;

  /// The bot that the host player chose for each empty seat, by seat
  /// number (E03-REQ-41): the bot that plays the seat when the match
  /// starts. Empty when the host names none. No seat with a player has an
  /// entry.
  final Map<int, BotSpec> bots;

  /// The target points that the host player chose for the match
  /// (E03-REQ-40), or null when the host names none.
  final int? targetPoints;

  /// The 2 fields of story 4 of E03 are left out when they are not set: a
  /// message with neither has the bytes of the protocol before that story.
  @override
  Map<String, Object?> toJson() => _messageJson(_type, {
    'seats': [
      for (final player in seating.seats)
        player == null ? null : {'id': player.id, 'name': player.name},
    ],
    'yourSeat': yourSeat,
    if (bots.isNotEmpty)
      _botsKey: [
        for (var seat = 0; seat < seatCount; seat++) bots[seat]?.toJson(),
      ],
    _targetKey: ?targetPoints,
  });

  @override
  bool operator ==(Object other) {
    if (other is! SeatingMessage ||
        other.seating != seating ||
        other.yourSeat != yourSeat ||
        other.targetPoints != targetPoints ||
        other.bots.length != bots.length) {
      return false;
    }
    for (final MapEntry(key: seat, value: spec) in bots.entries) {
      if (other.bots[seat] != spec) return false;
    }
    return true;
  }

  @override
  int get hashCode => Object.hash(
    SeatingMessage,
    seating,
    yourSeat,
    targetPoints,
    Object.hashAll([for (var seat = 0; seat < seatCount; seat++) bots[seat]]),
  );

  @override
  String toString() =>
      'SeatingMessage($seating, your seat $yourSeat'
      '${bots.isEmpty ? '' : ', bots $bots'}'
      '${targetPoints == null ? '' : ', target $targetPoints'})';
}

/// The table has ended: the host player closed it, or the match of the host
/// stopped on an error (E03-REQ-26). The host ends the link after it.
final class TableEnded extends TableMessage {
  const TableEnded();

  static const String _type = 'tableEnded';

  @override
  Map<String, Object?> toJson() => _messageJson(_type, const {});

  @override
  bool operator ==(Object other) => other is TableEnded;

  @override
  int get hashCode => (TableEnded).hashCode;

  @override
  String toString() => 'TableEnded()';
}

/// A table snapshot of the host (AD-5, E03-REQ-10).
final class SnapshotMessage extends TableMessage {
  const SnapshotMessage(this.snapshot);

  static const String _type = 'snapshot';

  final TableSnapshot snapshot;

  @override
  Map<String, Object?> toJson() =>
      _messageJson(_type, {'snapshot': snapshot.toJson()});

  @override
  bool operator ==(Object other) =>
      other is SnapshotMessage && other.snapshot == snapshot;

  @override
  int get hashCode => Object.hash(SnapshotMessage, snapshot);

  @override
  String toString() => 'SnapshotMessage($snapshot)';
}

/// A move that the player of a joiner proposes (E03-REQ-13).
final class Proposal extends TableMessage {
  const Proposal({
    required this.id,
    required this.stateVersion,
    required this.move,
  });

  static const String _type = 'proposal';

  /// A number that the joiner chooses. The [Answer] names it.
  final int id;

  /// The state version of the view in which the player made the move.
  final int stateVersion;

  final Move move;

  @override
  Map<String, Object?> toJson() => _messageJson(_type, {
    'id': id,
    'stateVersion': stateVersion,
    'move': move.toJson(),
  });

  @override
  bool operator ==(Object other) =>
      other is Proposal &&
      other.id == id &&
      other.stateVersion == stateVersion &&
      other.move == move;

  @override
  int get hashCode => Object.hash(Proposal, id, stateVersion, move);

  @override
  String toString() => 'Proposal($id, version $stateVersion, $move)';
}

/// The answer of the host to a [Proposal] (E03-REQ-14, E03-REQ-15).
final class Answer extends TableMessage {
  /// The table accepted the move.
  const Answer.accepted(this.proposalId)
    : result = ProposalResult.accepted,
      reason = null;

  /// The rules engine rejected the move for [reason].
  const Answer.rejected(this.proposalId, RejectReason this.reason)
    : result = ProposalResult.rejected;

  /// The proposal named a state version that is not the current one.
  const Answer.stale(this.proposalId)
    : result = ProposalResult.stale,
      reason = null;

  static const String _type = 'answer';

  /// The [Proposal.id] of the proposal.
  final int proposalId;

  final ProposalResult result;

  /// Why the engine rejected the move. Null unless [result] is `rejected`.
  final RejectReason? reason;

  @override
  Map<String, Object?> toJson() => _messageJson(_type, {
    'proposalId': proposalId,
    'result': result.name,
    if (reason case final reason?) 'reason': reason.name,
  });

  @override
  bool operator ==(Object other) =>
      other is Answer &&
      other.proposalId == proposalId &&
      other.result == result &&
      other.reason == reason;

  @override
  int get hashCode => Object.hash(Answer, proposalId, result, reason);

  @override
  String toString() =>
      'Answer($proposalId, ${result.name}'
      '${reason == null ? '' : ' ${reason!.name}'})';
}

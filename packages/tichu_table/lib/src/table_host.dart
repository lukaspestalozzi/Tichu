import 'dart:async';
import 'dart:typed_data';

import 'package:tichu_bots/tichu_bots.dart';
import 'package:tichu_engine/tichu_engine.dart';

import 'link.dart';
import 'local_game_session.dart';
import 'seat_driver.dart';
import 'simulation.dart' show BotFactory;
import 'table.dart';
import 'table_protocol.dart';

/// The table on the phone of the player who created it (AD-5).
///
/// The host has 2 stages. While the table is open, it seats each joiner
/// that says hello and sends the seating to every joiner. [start] begins
/// the match: the host then runs a [LocalGameSession] with the seat of the
/// host player and the seat of each joiner, sends each table snapshot to
/// every joiner, and passes each proposal of a joiner on to the table.
/// Only that table makes the game state go on (INV-1).
///
/// The host uses the [Link] interface only (AD-9). Bytes from the link are
/// input from outside: for a message that the table protocol cannot read,
/// or that has no place at this moment, the host ends the link to that
/// joiner and writes a log line (E03-REQ-16). No exception leaves the host
/// for a bad message.
///
/// A joiner whose link ends while the table is open loses its seat. After
/// the start its seat stays, and the table waits for it as for any human:
/// the stand-in bot and the rejoin are story 2 of E03.
final class TableHost {
  /// Opens a table on [link] with the host player at seat 0.
  ///
  /// [playerId] and [playerName] are those of the host player, see
  /// [TablePlayer]. The host writes its log lines to [log], with the time
  /// of [clock] in ISO 8601 UTC where a line has a time (E03-REQ-17).
  TableHost({
    required Link link,
    required String playerId,
    required String playerName,
    this._clock = DateTime.now,
    this._log,
  }) : _link = link,
       _player = TablePlayer(id: playerId, name: playerName) {
    _seating = Seating.empty.withSeat(_seat, _player);
    _subscription = link.events.listen(_onEvent);
    _log?.call('table opened at ${_time()}');
  }

  final Link _link;
  final DateTime Function() _clock;
  final void Function(String line)? _log;
  final TablePlayer _player;
  late final StreamSubscription<LinkEvent> _subscription;
  final List<void Function()> _listeners = [];

  late Seating _seating;
  int _seat = 0;

  /// The peer id of the joiner of each seat. Null for the seat of the host
  /// player, for an empty seat, and for a seat whose link has ended.
  final List<String?> _peers = List.filled(seatCount, null);

  LocalGameSession? _session;
  TableSnapshot? _snapshot;
  bool _closed = false;

  /// Who holds each seat. After the start: the seating of that moment.
  Seating get seating => _seating;

  /// The seat of the host player.
  int get seat => _seat;

  /// True from [start] on.
  bool get started => _session != null;

  /// The game session of the host player, or null before [start].
  LocalGameSession? get session => _session;

  /// The newest table snapshot, or null before [start].
  TableSnapshot? get snapshot => _snapshot;

  /// Calls [listener] after each change of [seating].
  void addListener(void Function() listener) => _listeners.add(listener);

  void removeListener(void Function() listener) => _listeners.remove(listener);

  /// Moves the player of the seat [from] to the seat [to] of the open
  /// table: the holders of the 2 seats are swapped (E03-REQ-06). Every
  /// joiner gets the new seating. Nothing happens when both seats are
  /// empty or the same.
  ///
  /// Throws a [StateError] after [start] or [close] and a [RangeError] for
  /// a seat that is not 0 to 3.
  void movePlayer(int from, int to) {
    if (_closed) throw StateError('the table is closed');
    if (started) throw StateError('the match has started');
    RangeError.checkValueInInterval(from, 0, seatCount - 1, 'from');
    RangeError.checkValueInInterval(to, 0, seatCount - 1, 'to');
    if (from == to || (_seating[from] == null && _seating[to] == null)) return;
    _seating = _seating.swapped(from, to);
    final peer = _peers[from];
    _peers[from] = _peers[to];
    _peers[to] = peer;
    if (_seat == from) {
      _seat = to;
    } else if (_seat == to) {
      _seat = from;
    }
    _seatingChanged();
  }

  /// Starts the match and returns the game session of the host player.
  ///
  /// [bots] names the bot of each empty seat (E03-REQ-09). The players
  /// keep their seats, and the first table snapshot goes to every joiner.
  /// From now on the host refuses a new joiner. The host calls [onSnapshot]
  /// with each table snapshot, after it has sent the snapshot. The other
  /// parameters are those of [LocalGameSession.new].
  ///
  /// Throws an [ArgumentError] unless [bots] names exactly the empty
  /// seats, and a [StateError] for a second call and after [close].
  LocalGameSession start({
    required MatchSetup setup,
    Map<int, BotSpec> bots = const {},
    Duration botPace = LocalGameSession.defaultBotPace,
    Duration botTimeLimit = Table.defaultBotTimeLimit,
    Duration? botBudget,
    BotFactory botFactory = createBot,
    TimerFactory createTimer = Timer.new,
    void Function(TableSnapshot snapshot)? onSnapshot,
  }) {
    if (_closed) throw StateError('the table is closed');
    if (started) throw StateError('the match has started');
    final empty = _seating.emptySeats;
    if (bots.length != empty.length || !empty.every(bots.containsKey)) {
      throw ArgumentError.value(
        bots,
        'bots',
        'must name the empty seats $empty and no other seat',
      );
    }
    final session = _session = LocalGameSession(
      setup: setup,
      bots: bots,
      seat: _seat,
      playerName: _player.name,
      otherHumans: {
        for (var seat = 0; seat < seatCount; seat++)
          if (seat != _seat)
            if (_seating[seat] case final player?)
              seat: HumanHolder(player.name),
      },
      botPace: botPace,
      botTimeLimit: botTimeLimit,
      botBudget: botBudget,
      botFactory: botFactory,
      createTimer: createTimer,
      log: _log,
      onSnapshot: (snapshot) {
        _snapshot = snapshot;
        // E03-REQ-10: one encoding for all joiners.
        final bytes = SnapshotMessage(snapshot).toBytes();
        for (final peer in _peers) {
          if (peer != null) _send(peer, bytes);
        }
        onSnapshot?.call(snapshot);
      },
    );
    _log?.call(
      'match started at ${_time()}: '
      '${seatCount - empty.length} of $seatCount seats held',
    );
    return session;
  }

  /// Closes the table: the session of the host player is disposed, and the
  /// link to every joiner ends. A second call does nothing.
  Future<void> close() async {
    if (_closed) return;
    _closed = true;
    _listeners.clear();
    _session?.dispose();
    await _subscription.cancel();
    await _link.close();
  }

  // -------------------------------------------------------------------------
  // The link

  void _onEvent(LinkEvent event) {
    switch (event) {
      case PeerConnected():
        // The phone has a seat when its hello is here.
        break;
      case PeerDisconnected(:final peerId):
        _peerGone(peerId);
      case MessageReceived(:final peerId, :final message):
        final TableMessage decoded;
        try {
          decoded = TableMessage.fromBytes(message);
        } on FormatException catch (problem) {
          _drop(peerId, 'an unreadable message (${problem.message})');
          return;
        }
        switch (decoded) {
          case Hello():
            _onHello(peerId, decoded);
          case Proposal():
            _onProposal(peerId, decoded);
          case Refused() || SeatingMessage() || SnapshotMessage() || Answer():
            _drop(peerId, 'a message that only a host sends');
        }
    }
  }

  void _onHello(String peer, Hello hello) {
    if (_peers.contains(peer)) {
      _drop(peer, 'a second hello');
      return;
    }
    if (!hello.versionsMatch) {
      _refuse(peer, RefuseReason.versionMismatch);
      return;
    }
    if (started) {
      _refuse(peer, RefuseReason.matchRunning);
      return;
    }
    final empty = _seating.emptySeats;
    if (empty.isEmpty) {
      _refuse(peer, RefuseReason.tableFull);
      return;
    }
    // E03-REQ-05: the free seat with the lowest number.
    final seat = empty.first;
    _seating = _seating.withSeat(
      seat,
      TablePlayer(id: hello.playerId, name: hello.playerName),
    );
    _peers[seat] = peer;
    _log?.call('seat $seat held at ${_time()}: $_held');
    _seatingChanged();
  }

  void _onProposal(String peer, Proposal proposal) {
    final seat = _peers.indexOf(peer);
    final session = _session;
    if (seat < 0) {
      _drop(peer, 'a proposal before a hello');
      return;
    }
    if (session == null) {
      _drop(peer, 'a proposal before the start of the match');
      return;
    }
    final id = proposal.id;
    // E03-REQ-15: the player did not see the table as it is now. Nothing
    // goes to the table; the joiner proposes again on its newest view.
    if (proposal.stateVersion != session.view.stateVersion) {
      _send(peer, Answer.stale(id).toBytes());
      return;
    }
    final Future<RejectReason?> answer;
    try {
      answer = session.sendFor(seat, proposal.move);
    } on StateError catch (error) {
      // The session is disposed: the match is over on this phone.
      _log?.call('seat $seat: the session takes no move (${error.message})');
      return;
    }
    answer.then(
      (reason) {
        // The snapshot of an accepted move went out before, in the
        // `onSnapshot` of the session. A joiner that is gone gets nothing.
        if (_peers[seat] != peer) return;
        final message = reason == null
            ? Answer.accepted(id)
            : Answer.rejected(id, reason);
        _send(peer, message.toBytes());
      },
      onError: (Object error) {
        // The table has stopped and cannot take the move.
        _log?.call('seat $seat: no answer to a proposal ($error)');
      },
    );
  }

  /// Ends the link to a phone that sent what the host cannot use.
  void _drop(String peer, String why) {
    _log?.call('link to $peer closed: $why');
    unawaited(_link.disconnect(peer));
    _peerGone(peer);
  }

  void _refuse(String peer, RefuseReason reason) {
    _log?.call('joiner $peer refused: ${reason.name}');
    _send(peer, Refused(reason).toBytes());
    // The link sends the refusal first.
    unawaited(_link.disconnect(peer));
  }

  /// The link to [peer] has ended.
  void _peerGone(String peer) {
    final seat = _peers.indexOf(peer);
    if (seat < 0) return;
    _peers[seat] = null;
    if (started) {
      _log?.call('seat $seat: the link to its player ended at ${_time()}');
      return;
    }
    // E03-REQ-08: the seat is free.
    _seating = _seating.withSeat(seat, null);
    _log?.call('seat $seat free at ${_time()}: $_held');
    _seatingChanged();
  }

  /// Sends the seating to every joiner and tells the listeners.
  void _seatingChanged() {
    for (var seat = 0; seat < seatCount; seat++) {
      final peer = _peers[seat];
      if (peer == null) continue;
      _send(peer, SeatingMessage(_seating, yourSeat: seat).toBytes());
    }
    for (final listener in [..._listeners]) {
      listener();
    }
  }

  /// Sends [bytes] to [peer]. A phone that is gone in this moment is no
  /// bug: the host writes a log line.
  void _send(String peer, Uint8List bytes) {
    _link
        .send(peer, bytes)
        .then<void>(
          (_) {},
          onError: (Object error) {
            _log?.call('no message to $peer: $error');
          },
        );
  }

  String get _held =>
      '${seatCount - _seating.emptySeats.length} of $seatCount seats held';

  String _time() => _clock().toUtc().toIso8601String();
}

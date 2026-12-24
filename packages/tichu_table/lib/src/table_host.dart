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
/// the start its seat stays: the seat waits for its player (E03-REQ-19),
/// and the match stands still when the seat must act. The host starts no
/// bot by itself and runs no time limit for the seat. The host player can
/// give the seat to a stand-in bot with [seatStandIn]. A hello with the
/// player id of the seat gives the seat back to the player (E03-REQ-22):
/// the newest link of a player id holds the seat.
///
/// A phone with an unknown player id that says hello during the match
/// waits for a seat, see [waitingPlayers]. The host player gives it the
/// seat of a bot at the end of a round with [seatWaitingPlayer].
///
/// While the table is open, the host player also chooses the bot of each
/// empty seat and the target points of the match, see [setBot] and
/// [setTargetPoints]. Every seating message carries both, so each joiner
/// sees before the start what the table offers (E03-REQ-40, E03-REQ-41).
///
/// The host calls its listeners after each change of [seating], of
/// [waitingPlayers], of [bots] and of [targetPoints].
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
    _opened = _clock();
    _log?.call('table opened at ${_opened.toUtc().toIso8601String()}');
  }

  final Link _link;
  final DateTime Function() _clock;
  final void Function(String line)? _log;
  final TablePlayer _player;
  late final StreamSubscription<LinkEvent> _subscription;
  final List<void Function()> _listeners = [];

  /// When the table opened, by [_clock].
  late final DateTime _opened;

  late Seating _seating;
  int _seat = 0;

  /// The peer id of the joiner of each seat. Null for the seat of the host
  /// player, for an empty seat, and for a seat whose link has ended.
  final List<String?> _peers = List.filled(seatCount, null);

  /// The players that wait for a seat, by player id, with the peer id of
  /// the phone of each one. Oldest first.
  final Map<String, ({TablePlayer player, String peer})> _waiting = {};

  /// The bot that the host player chose for each seat, by seat number,
  /// also for a seat that a player holds now.
  final Map<int, BotSpec> _bots = {};
  int? _targetPoints;

  LocalGameSession? _session;
  TableSnapshot? _snapshot;
  bool _closed = false;

  /// True when the match of a started table goes on no more: it has
  /// ended or stopped on an error, or the host player has disposed the
  /// session. From then on the host changes no holder.
  bool get _over => !_session!.running;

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

  /// The players that wait for a seat, oldest first: each one said hello
  /// during the match with a player id that holds no seat (E03-REQ-25).
  List<TablePlayer> get waitingPlayers => [
    for (final entry in _waiting.values) entry.player,
  ];

  /// How often a player dropped during the running match: the link to the
  /// phone of a seated player ended (E03-REQ-54). A joiner that leaves the
  /// open table and a link that ends after the end of the match are no
  /// drop. A player that comes on a new link while the host still holds
  /// the old one counts as a drop and a rejoin, so [drops] less [rejoins]
  /// is the number of drops with no rejoin after them. The count goes to
  /// no other phone.
  int get drops => _drops;
  int _drops = 0;

  /// How often a player came back to its seat during the running match
  /// (E03-REQ-54): the number of the log lines of E03-REQ-29 for a rejoin.
  int get rejoins => _rejoins;
  int _rejoins = 0;

  /// The time from the opening of the table to the first moment when all 4
  /// seats had a player before the start of the match (OKR-6). Null while
  /// no such moment was, and for a match that started with a bot.
  Duration? get seatedAfter => _seatedAfter;
  Duration? _seatedAfter;

  /// The bot that the host player chose with [setBot] for each seat that
  /// is empty now, by seat number: what [start] takes as its bots when
  /// every empty seat has one. A chosen bot stays with its seat number: a
  /// seat that a player takes and leaves again has its bot of before.
  /// Unmodifiable.
  Map<int, BotSpec> get bots => Map.unmodifiable({
    for (final seat in _seating.emptySeats) seat: ?_bots[seat],
  });

  /// The target points that the host player chose with [setTargetPoints],
  /// or null.
  int? get targetPoints => _targetPoints;

  /// Calls [listener] after each change of [seating], of [waitingPlayers],
  /// of [bots] and of [targetPoints].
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

  /// Chooses the bot with the specification [spec] for the seat [seat] of
  /// the open table (E03-REQ-41). When the seat is empty, every joiner
  /// gets the seating with the bot, and the listeners are called. A bot
  /// for a seat that a player holds is kept for the time when the seat is
  /// empty. Nothing happens when the seat has that bot already.
  ///
  /// Throws a [StateError] after [start] or [close] and a [RangeError] for
  /// a seat that is not 0 to 3.
  void setBot(int seat, BotSpec spec) {
    if (_closed) throw StateError('the table is closed');
    if (started) throw StateError('the match has started');
    RangeError.checkValueInInterval(seat, 0, seatCount - 1, 'seat');
    if (_bots[seat] == spec) return;
    _bots[seat] = spec;
    if (_seating[seat] == null) _seatingChanged();
  }

  /// Chooses the target points of the match of the open table
  /// (E03-REQ-40). Every joiner gets the seating with them, and the
  /// listeners are called. Nothing happens when the table has these target
  /// points already.
  ///
  /// Throws a [StateError] after [start] or [close] and a [RangeError] for
  /// points below 1.
  void setTargetPoints(int points) {
    if (_closed) throw StateError('the table is closed');
    if (started) throw StateError('the match has started');
    if (points < 1) throw RangeError.range(points, 1, null, 'points');
    if (_targetPoints == points) return;
    _targetPoints = points;
    _seatingChanged();
  }

  /// Starts the match and returns the game session of the host player.
  ///
  /// [bots] names the bot of each empty seat (E03-REQ-09). The players
  /// keep their seats, and the first table snapshot goes to every joiner.
  /// From now on a new joiner waits for a seat, see [waitingPlayers]. The
  /// host calls [onSnapshot] with each table snapshot, after it has sent
  /// the snapshot. The other parameters are those of
  /// [LocalGameSession.new]; [botFactory] also builds a stand-in bot.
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
    // OKR-6: the time counts for a match of 4 players only.
    if (empty.isNotEmpty) _seatedAfter = null;
    session.done.then<void>(
      (_) {
        // E03-REQ-57: the match has its result, so no seat comes any
        // more. The table protocol has one message for the end of a table:
        // a player that waits gets it, and the seated phones keep the
        // result. A session that the host player disposed is no end of the
        // match: the close of the table follows.
        if (_closed ||
            _waiting.isEmpty ||
            _snapshot?.state.phase != Phase.matchEnd) {
          return;
        }
        _log?.call('table ended at ${_time()} for the players that wait');
        final bytes = const TableEnded().toBytes();
        for (final entry in _waiting.values) {
          _send(entry.peer, bytes);
          unawaited(_link.disconnect(entry.peer));
        }
        _waiting.clear();
        _notify();
      },
      onError: (Object error) {
        if (_closed) return;
        // E03-REQ-26: the match does not go on, so the table has ended for
        // every phone. The session has written the error to the log.
        _log?.call('table ended at ${_time()}: the match stopped on an error');
        final waited = _waiting.isNotEmpty;
        _endLinks();
        if (waited) _notify();
      },
    );
    return session;
  }

  /// Gives the waiting seat [seat] to a stand-in bot with the bot
  /// specification [spec]: the host player chooses the bot and its level
  /// (E03-REQ-20, E03-REQ-21). The next table snapshot names the bot at the
  /// seat, with the name of the player that it stands in for. The player
  /// gets the seat back at the rejoin.
  ///
  /// Throws a [StateError], and changes nothing, when the seat does not
  /// wait for its player, before [start], after the end of the match and
  /// after [close]. Throws a [RangeError] for a seat that is not 0 to 3.
  void seatStandIn(int seat, BotSpec spec) {
    final session = _runningSession();
    RangeError.checkValueInInterval(seat, 0, seatCount - 1, 'seat');
    final holder = _snapshot!.holders[seat];
    if (holder is! HumanHolder || !holder.waiting) {
      throw StateError('seat $seat does not wait for its player');
    }
    session.replaceHolder(seat, BotHolder(spec, standInFor: holder.name));
    _log?.call('seat $seat: the stand-in bot $spec plays at ${_time()}');
  }

  /// Gives the seat [seat] of a bot to the waiting player [playerId] while
  /// the round result shows (E03-REQ-55). Every phone gets the new seating,
  /// and the next table snapshot names the player at the seat.
  ///
  /// Throws a [StateError], and changes nothing, when the phase is not
  /// `roundEnd`, when the seat has a human or a stand-in bot, when no
  /// player with that id waits, before [start] and after [close]. Throws a
  /// [RangeError] for a seat that is not 0 to 3.
  void seatWaitingPlayer(String playerId, int seat) {
    final session = _runningSession();
    RangeError.checkValueInInterval(seat, 0, seatCount - 1, 'seat');
    final snapshot = _snapshot!;
    if (snapshot.state.phase != Phase.roundEnd) {
      throw StateError('a new player gets a seat at the end of a round only');
    }
    final holder = snapshot.holders[seat];
    if (holder is! BotHolder || holder.standInFor != null) {
      throw StateError('seat $seat is no seat of a bot of the table');
    }
    final waiting = _waiting.remove(playerId);
    if (waiting == null) throw StateError('no player $playerId waits');
    _seating = _seating.withSeat(seat, waiting.player);
    _peers[seat] = waiting.peer;
    _log?.call('seat $seat held at ${_time()}: $_held');
    _seatingChanged();
    // The snapshot of the change goes to the phone of the player too.
    session.replaceHolder(seat, HumanHolder(waiting.player.name));
  }

  /// Closes the table: every joiner and every waiting player learns that
  /// the table has ended (E03-REQ-26), the session of the host player is
  /// disposed, and the link to every phone ends. A second call does
  /// nothing.
  Future<void> close() async {
    if (_closed) return;
    _closed = true;
    _listeners.clear();
    _session?.dispose();
    _endLinks();
    await _subscription.cancel();
    await _link.close();
  }

  /// The session of a match that goes on. Throws a [StateError] when no
  /// holder can change any more.
  LocalGameSession _runningSession() {
    if (_closed) throw StateError('the table is closed');
    final session = _session;
    if (session == null) throw StateError('the match has not started');
    if (_over) throw StateError('the match is over');
    return session;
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
          case Refused() ||
              SeatingMessage() ||
              SnapshotMessage() ||
              Answer() ||
              TableEnded():
            _drop(peerId, 'a message that only a host sends');
        }
    }
  }

  void _onHello(String peer, Hello hello) {
    if (_peers.contains(peer) || _waitingPeer(peer) != null) {
      _drop(peer, 'a second hello');
      return;
    }
    if (!hello.versionsMatch) {
      _refuse(peer, RefuseReason.versionMismatch);
      return;
    }
    final session = _session;
    // E03-REQ-22: the player of a seat is back, or comes on a new link
    // while the host still holds the old one. The newest link of a player
    // id holds the seat.
    for (var seat = 0; seat < seatCount; seat++) {
      if (seat == _seat || _seating[seat]?.id != hello.playerId) continue;
      final old = _peers[seat];
      _peers[seat] = peer;
      if (old != null) unawaited(_link.disconnect(old));
      if (session == null) {
        _send(peer, _seatingFor(seat));
        return;
      }
      if (_over) {
        // No holder changes any more.
        if (_snapshot!.state.phase == Phase.matchEnd) {
          // The phone shows the result of the match.
          _send(peer, _seatingFor(seat));
          _send(peer, SnapshotMessage(_snapshot!).toBytes());
        } else {
          // E03-REQ-26: the match stopped while the phone was away.
          _peers[seat] = null;
          _send(peer, const TableEnded().toBytes());
          unawaited(_link.disconnect(peer));
        }
        return;
      }
      _send(peer, _seatingFor(seat));
      // The old link is gone for the host with no event of its own.
      if (old != null) _drops++;
      _rejoins++;
      _log?.call('seat $seat: its player is back at ${_time()}');
      // E03-REQ-23: the snapshot of the change goes to the phone like to
      // every phone. A new human seat: the moves that the old link sent
      // and the table has not taken are dropped.
      session.replaceHolder(seat, HumanHolder(_seating[seat]!.name));
      return;
    }
    if (_waiting[hello.playerId] case final waiting?) {
      // The newest link of a waiting player is the link of that player.
      unawaited(_link.disconnect(waiting.peer));
      _waiting[hello.playerId] = (player: waiting.player, peer: peer);
      _send(peer, _seatingFor(null));
      return;
    }
    if (session != null) {
      // E03-REQ-25: a new player waits for the seat of a bot of the table.
      // The seat of a stand-in bot stays with its player.
      final botSeat = _snapshot!.holders.any(
        (holder) => holder is BotHolder && holder.standInFor == null,
      );
      if (_over || !botSeat) {
        _refuse(peer, RefuseReason.tableFull);
        return;
      }
      _waiting[hello.playerId] = (
        player: TablePlayer(id: hello.playerId, name: hello.playerName),
        peer: peer,
      );
      _log?.call('a player waits for a seat at ${_time()}');
      _send(peer, _seatingFor(null));
      _notify();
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
    if (_snapshot!.holders[seat] is! HumanHolder) {
      // The match ended with a stand-in bot at the seat. The phone shows
      // the result, and the session has no human seat for a move.
      _drop(peer, 'a proposal for a seat that a bot holds');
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
    if (seat < 0) {
      // A player that waits for a seat waits no more.
      final playerId = _waitingPeer(peer);
      if (playerId == null) return;
      _waiting.remove(playerId);
      _notify();
      return;
    }
    _peers[seat] = null;
    final session = _session;
    if (session != null) {
      _log?.call('seat $seat: the link to its player ended at ${_time()}');
      // E03-REQ-19: the seat waits for its player, and every phone learns
      // it from the snapshot.
      if (!_over) {
        _drops++;
        session.replaceHolder(
          seat,
          HumanHolder(_seating[seat]!.name, waiting: true),
        );
      }
      return;
    }
    // E03-REQ-08: the seat is free.
    _seating = _seating.withSeat(seat, null);
    _log?.call('seat $seat free at ${_time()}: $_held');
    _seatingChanged();
  }

  /// The player id of the waiting player whose phone is [peer], or null.
  String? _waitingPeer(String peer) {
    for (final MapEntry(:key, :value) in _waiting.entries) {
      if (value.peer == peer) return key;
    }
    return null;
  }

  /// Tells every seated and every waiting phone that the table has ended,
  /// and ends the link to it. The link sends the message first.
  void _endLinks() {
    final bytes = const TableEnded().toBytes();
    for (final peer in [
      ..._peers.nonNulls,
      for (final entry in _waiting.values) entry.peer,
    ]) {
      _send(peer, bytes);
      unawaited(_link.disconnect(peer));
    }
    _peers.fillRange(0, seatCount, null);
    _waiting.clear();
  }

  /// The bytes of the seating message for the joiner at [seat], or for a
  /// player that waits for a seat: the seating, and what the host player
  /// chose for the match.
  Uint8List _seatingFor(int? seat) => SeatingMessage(
    _seating,
    yourSeat: seat,
    bots: bots,
    targetPoints: _targetPoints,
  ).toBytes();

  /// Sends the seating to every joiner and every waiting player and tells
  /// the listeners.
  void _seatingChanged() {
    // OKR-6: the first moment with a player in every seat, before the
    // start.
    if (!started && _seating.emptySeats.isEmpty) {
      _seatedAfter ??= _clock().difference(_opened);
    }
    for (var seat = 0; seat < seatCount; seat++) {
      final peer = _peers[seat];
      if (peer == null) continue;
      _send(peer, _seatingFor(seat));
    }
    for (final entry in _waiting.values) {
      _send(entry.peer, _seatingFor(null));
    }
    _notify();
  }

  void _notify() {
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

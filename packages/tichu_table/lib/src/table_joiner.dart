import 'dart:async';
import 'dart:collection';

import 'package:tichu_bots/tichu_bots.dart' show BotSpec;
import 'package:tichu_engine/tichu_engine.dart';

import 'game_session.dart';
import 'link.dart';
import 'local_game_session.dart' show TimerFactory;
import 'table.dart';
import 'table_protocol.dart';

/// Why a table is closed for a joiner.
enum TableClosedReason {
  /// The host player ended the table, or the match of the host stopped on
  /// an error (E03-REQ-26).
  endedByHost,

  /// The joiner had no link to the host for too long, or the host does not
  /// know its player any more (E03-REQ-27).
  lost,
}

/// The table is closed for a joiner: the [TableJoiner.failure] of the
/// joiner and the [GameSession.failure] of its session. The app turns the
/// reason into text.
final class TableClosed implements Exception {
  const TableClosed(this.reason);

  final TableClosedReason reason;

  @override
  String toString() => 'TableClosed(${reason.name})';
}

/// A phone at the table of another phone (AD-5): it says hello to the host,
/// keeps the seating that the host sends, and holds the game session of
/// its player once the match has started.
///
/// The joiner uses the [Link] interface only (AD-9): one end with one peer,
/// the host. It says hello each time the link to the host is there, also
/// when the link comes back after a break: the host then gives the seat
/// back to the player (E03-REQ-22).
///
/// Bytes from the link are input from outside. A message of the host that
/// the table protocol cannot read, or that has no place at this moment,
/// stops the joiner: it sets [failure], or the failure of [session] once
/// the match has started, and closes its end of the link (E03-REQ-16).
///
/// The table is closed for the joiner when the host says that the table
/// has ended (E03-REQ-26), and when the joiner has no link to the host for
/// [lostAfter] (E03-REQ-27). The joiner then sets a [TableClosed] as its
/// [failure] and as the failure of [session], and closes its end of the
/// link.
///
/// The joiner calls its listeners after each change of [seating], [seat],
/// [bots], [targetPoints], [waiting], [refusal], [session], [failure] and
/// [connected].
final class TableJoiner {
  /// A joiner on [link] for the player [playerId] with the name
  /// [playerName], see [TablePlayer]. The joiner writes its log lines to
  /// [log]. It reports the table as lost after [lostAfter] with no link to
  /// the host, and it calls [createTimer] for that wait: a test passes a
  /// function with fake time.
  TableJoiner({
    required Link link,
    required String playerId,
    required String playerName,
    this.lostAfter = defaultLostAfter,
    this._createTimer = Timer.new,
    this._log,
  }) : _link = link,
       _hello = Hello(playerId: playerId, playerName: playerName) {
    _subscription = link.events.listen(_onEvent);
    // The link to the host is there already: its event is still to come.
    final peers = link.peers;
    if (peers.isNotEmpty) _connected(peers.first);
  }

  /// How long a joiner waits for the link to the host (E03-REQ-27).
  static const Duration defaultLostAfter = Duration(seconds: 60);

  /// The joiner reports the table as lost when it has no link to the host
  /// for this time.
  final Duration lostAfter;

  final Link _link;
  final TimerFactory _createTimer;
  final void Function(String line)? _log;
  final Hello _hello;
  late final StreamSubscription<LinkEvent> _subscription;
  final List<void Function()> _listeners = [];

  /// The peer id of the host while the link to it is there.
  String? _host;
  bool _closed = false;

  /// Runs while the link to the host is gone (E03-REQ-27).
  Timer? _lostTimer;

  /// Who holds each seat of the open table, as the host sent it last. Null
  /// until the host has seated this joiner.
  Seating? get seating => _seating;
  Seating? _seating;

  /// The seat of this joiner, or null until the host has seated it.
  int? get seat => _seat;
  int? _seat;

  /// The bot that the host player chose for each empty seat, by seat
  /// number, as the host sent it last (E03-REQ-41). Empty when the host
  /// names none. Unmodifiable.
  Map<int, BotSpec> get bots => _bots;
  Map<int, BotSpec> _bots = const {};

  /// The target points that the host player chose for the match, as the
  /// host sent them last (E03-REQ-40), or null when the host names none.
  int? get targetPoints => _targetPoints;
  int? _targetPoints;

  /// Why the host refused this joiner, or null. The app turns the code
  /// into text.
  RefuseReason? get refusal => _refusal;
  RefuseReason? _refusal;

  /// The game session of the player, or null until the first table
  /// snapshot of the match is here.
  RemoteGameSession? get session => _session;
  RemoteGameSession? _session;

  /// The error that stopped the joiner, or null.
  ///
  /// A [TableClosed] when the table has ended or is lost; it is also the
  /// [GameSession.failure] of [session]. A [FormatException] for a message
  /// of the host that the joiner cannot read before the match; after the
  /// start of the match that error is the failure of [session] only.
  Object? get failure => _failure;
  Object? _failure;

  /// True while the link to the host is there.
  bool get connected => _host != null;

  /// True while the player waits for a seat: the host has sent the seating
  /// with no seat for this phone (E03-REQ-25).
  bool get waiting => _seating != null && _seat == null;

  /// Calls [listener] after each change, see [TableJoiner].
  void addListener(void Function() listener) => _listeners.add(listener);

  void removeListener(void Function() listener) => _listeners.remove(listener);

  /// Leaves the table: the session is disposed and the link ends. A second
  /// call does nothing.
  Future<void> close() async {
    _listeners.clear();
    _session?.dispose();
    await _shut();
  }

  /// Ends the link. No event reaches the joiner after it.
  Future<void> _shut() async {
    if (_closed) return;
    _closed = true;
    _host = null;
    _lostTimer?.cancel();
    _lostTimer = null;
    await _subscription.cancel();
    await _link.close();
  }

  // -------------------------------------------------------------------------
  // The link

  void _onEvent(LinkEvent event) {
    switch (event) {
      case PeerConnected(:final peerId):
        _connected(peerId);
      case PeerDisconnected(:final peerId):
        if (peerId != _host) return;
        _host = null;
        // E03-REQ-27: the transport connects again by itself, or the table
        // is lost. A joiner that the host refused has no table to lose: it
        // keeps the reason.
        if (_refusal == null) {
          _lostTimer = _createTimer(
            lostAfter,
            () => _close(TableClosedReason.lost),
          );
        }
        _session?._onLinkGone();
        _notify();
      case MessageReceived(:final message):
        final TableMessage decoded;
        try {
          decoded = TableMessage.fromBytes(message);
        } on FormatException catch (problem) {
          _fail(problem);
          return;
        }
        final problem = _onMessage(decoded);
        if (problem != null) _fail(FormatException(problem));
    }
  }

  /// The link to the host is there: the first message is the hello.
  void _connected(String peerId) {
    if (_host != null) return;
    _host = peerId;
    _lostTimer?.cancel();
    _lostTimer = null;
    _refusal = null;
    _send(_hello);
    _notify();
  }

  /// Takes a message of the host. Returns the problem of a message that
  /// has no place at this moment, or null.
  String? _onMessage(TableMessage message) {
    final session = _session;
    switch (message) {
      case Refused(:final reason):
        if (_seating != null) {
          // The host knew this player and does not any more.
          _log?.call('the host refused the player: ${reason.name}');
          _close(TableClosedReason.lost);
          return null;
        }
        _refusal = reason;
        _notify();
      case SeatingMessage(:final seating, :final yourSeat):
        // During the match the host sends the seating at a rejoin and when
        // a new player gets a seat. The seat of a session never changes.
        if (session != null && yourSeat != session.seat) {
          return 'a seating that names another seat than the seat of the '
              'session';
        }
        _seating = seating;
        _seat = yourSeat;
        _bots = message.bots;
        _targetPoints = message.targetPoints;
        _notify();
      case SnapshotMessage(:final snapshot):
        if (session != null) return session._onSnapshot(snapshot);
        final seat = _seat;
        if (seat == null) return 'a table snapshot before a seating';
        final view = _viewOf(snapshot, seat);
        if (view == null) return _noView;
        _session = RemoteGameSession._(view, _send);
        _notify();
      case Answer():
        if (session == null) return 'an answer before the start of the match';
        return session._onAnswer(message);
      case TableEnded():
        _close(TableClosedReason.endedByHost);
      case Hello() || Proposal():
        return 'a message that only a joiner sends';
    }
    return null;
  }

  /// Stops the joiner on a message that it cannot use.
  void _fail(FormatException problem) {
    _log?.call('the table is lost: ${problem.message}');
    final session = _session;
    if (session != null) {
      session._fail(problem);
    } else {
      _failure = problem;
    }
    unawaited(_shut());
    _notify();
  }

  /// The table is closed for this phone (E03-REQ-26, E03-REQ-27).
  void _close(TableClosedReason reason) {
    final closed = TableClosed(reason);
    _log?.call('the table is closed: ${reason.name}');
    _failure = closed;
    _session?._fail(closed);
    unawaited(_shut());
    _notify();
  }

  /// Sends [message] to the host. Returns false when the link is not there.
  bool _send(TableMessage message) {
    final host = _host;
    if (host == null) return false;
    _link
        .send(host, message.toBytes())
        .then<void>(
          (_) {},
          onError: (Object error) {
            _log?.call('no message to the host: $error');
          },
        );
    return true;
  }

  void _notify() {
    for (final listener in [..._listeners]) {
      listener();
    }
  }
}

/// The game session of a joiner (AD-6): it shows the table snapshots of
/// the host and sends the moves of its player to the host as proposals.
///
/// The session never changes a snapshot and never calls `apply` (AD-5,
/// INV-1). Its view is the seat view of the newest snapshot of the host; a
/// snapshot whose state version is not higher changes nothing (E03-REQ-12).
///
/// A [TableJoiner] makes the session and owns the link. [dispose] ends the
/// session on this phone and does not leave the table: `TableJoiner.close`
/// does.
final class RemoteGameSession implements GameSession {
  RemoteGameSession._(this._view, this._propose) : seat = _view.seat;

  @override
  final int seat;

  /// Sends a proposal to the host. False when the link is not there.
  final bool Function(Proposal proposal) _propose;

  final List<void Function()> _listeners = [];

  /// The moves of [send] that have no answer yet. Only the first one can
  /// be with the host.
  final Queue<_RemoteSend> _sends = Queue();
  int _nextProposalId = 0;
  bool _disposed = false;

  /// True from a break of the link to the first snapshot after it, the
  /// snapshot of the rejoin.
  bool _rejoining = false;

  @override
  SessionView get view => _view;
  SessionView _view;

  /// Null: the bots run on the phone of the host.
  @override
  BotReport? get botReport => null;

  /// A message of the host that the joiner could not read, or a
  /// [TableClosed]: the table has ended or is lost for this phone.
  @override
  Object? get failure => _failure;
  Object? _failure;

  @override
  void addListener(void Function() listener) => _listeners.add(listener);

  @override
  void removeListener(void Function() listener) => _listeners.remove(listener);

  /// Sends [move] to the host as a proposal with the state version of
  /// [view] (E03-REQ-13).
  ///
  /// The future completes as [GameSession.send] says: with null after the
  /// view of the accepted move was published, or with the reason of the
  /// rules engine of the host. When the host answers that the proposal is
  /// stale, the session proposes the move again with the state version of
  /// its newest view (E03-REQ-15); a caller sees nothing of it.
  ///
  /// A move that has no answer when the link to the host breaks is dropped
  /// (E03-REQ-23): the session does not send it again, because the table
  /// can have gone on with a stand-in bot. So is a move of a call while the
  /// link is gone, and until the snapshot of the rejoin is here. The future
  /// of a dropped move completes with null when the session shows that
  /// snapshot; the player sees the table as it is and moves again.
  ///
  /// The future completes with a [StateError] when the session has a
  /// [failure].
  @override
  Future<RejectReason?> send(Move move) {
    if (_disposed) throw StateError('the session is disposed');
    if (_failure != null) {
      return Future.error(
        StateError('the table is lost and cannot take a move'),
        StackTrace.current,
      );
    }
    final pending = _RemoteSend(move)..dropped = _rejoining;
    _sends.add(pending);
    _pump();
    return pending.completer.future;
  }

  @override
  void dispose() {
    _disposed = true;
    _listeners.clear();
    _sends.clear();
  }

  /// Proposes the first waiting move when no proposal is with the host.
  void _pump() {
    if (_sends.isEmpty || _disposed) return;
    final pending = _sends.first;
    // A dropped move goes to the host no more.
    if (pending.proposalId != null || pending.dropped) return;
    final proposal = Proposal(
      id: _nextProposalId,
      stateVersion: _view.stateVersion,
      move: pending.move,
    );
    if (!_propose(proposal)) return;
    _nextProposalId++;
    pending
      ..proposalId = proposal.id
      ..stateVersion = proposal.stateVersion;
  }

  /// A table snapshot of the host. Returns the problem of a snapshot that
  /// the session cannot show, or null.
  String? _onSnapshot(TableSnapshot snapshot) {
    if (_disposed || _failure != null) return null;
    // E03-REQ-12: only a higher state version replaces the view.
    final newer = snapshot.stateVersion > _view.stateVersion;
    if (newer) {
      final view = _viewOf(snapshot, seat);
      if (view == null) return _noView;
      _view = view;
    }
    if (_rejoining) {
      // E03-REQ-23: the snapshot of the rejoin. The player sees the table
      // as it is now, and each dropped move has its answer. The futures
      // complete after the listeners have the view, and a move that a
      // listener sends on that view goes to the host.
      _rejoining = false;
      while (_sends.isNotEmpty && _sends.first.dropped) {
        _sends.removeFirst().completer.complete(null);
      }
    }
    if (newer) _notify();
    return null;
  }

  /// The link to the host has ended: the moves that have no answer are
  /// dropped (E03-REQ-23).
  void _onLinkGone() {
    _rejoining = true;
    for (final pending in _sends) {
      pending.dropped = true;
    }
  }

  /// The answer of the host to a proposal. Returns the problem of an
  /// answer that has no place at this moment, or null.
  String? _onAnswer(Answer answer) {
    if (_disposed || _failure != null) return null;
    final pending = _sends.isEmpty ? null : _sends.first;
    if (pending == null || pending.proposalId != answer.proposalId) {
      return 'an answer to no open proposal';
    }
    switch (answer.result) {
      case ProposalResult.accepted:
        // AD-6: the view of the move is published before `send` completes.
        // The host sends the snapshot before the answer.
        if (_view.stateVersion <= pending.stateVersion) {
          return 'an accepted proposal with no new table snapshot';
        }
        _sends.removeFirst();
        pending.completer.complete(null);
      case ProposalResult.rejected:
        _sends.removeFirst();
        pending.completer.complete(answer.reason);
      case ProposalResult.stale:
        // The host is at another state version, and its snapshot came
        // before this answer.
        if (_view.stateVersion == pending.stateVersion) {
          return 'a stale proposal with no new table snapshot';
        }
        pending.proposalId = null;
    }
    _pump();
    return null;
  }

  /// The joiner could not read a message of the host, or the table is
  /// closed.
  void _fail(Object error) {
    if (_failure != null) return;
    _failure = error;
    // The moves that wait get no answer: the screen shows the failure.
    _sends.clear();
    _notify();
  }

  void _notify() {
    for (final listener in [..._listeners]) {
      if (_disposed) return;
      listener();
    }
  }
}

const String _noView =
    'a table snapshot with a game state that the rules engine cannot show';

/// The view of [seat] on [snapshot], or null when the rules engine cannot
/// show the game state.
///
/// The snapshot comes from another phone. Its decoder does not prove that
/// the rules can reach the game state (see `TableSnapshot.fromJson`), and
/// the engine throws an error of any kind for a state that they cannot
/// reach. The joiner treats such a snapshot as an unreadable message
/// (E03-REQ-16).
SessionView? _viewOf(TableSnapshot snapshot, int seat) {
  try {
    return SessionView.of(snapshot, seat);
  } on Object {
    return null;
  }
}

/// A move of `send` that waits for the answer of the host.
final class _RemoteSend {
  _RemoteSend(this.move);

  final Move move;
  final Completer<RejectReason?> completer = Completer();

  /// The id of the proposal that is with the host. Null while the move
  /// waits to be proposed.
  int? proposalId;

  /// The state version that the proposal named.
  int stateVersion = -1;

  /// True when the link broke before the answer, see
  /// [RemoteGameSession.send].
  bool dropped = false;
}

import 'dart:async';
import 'dart:typed_data';

/// One end of the link between the phones of a table (AD-9).
///
/// The table host and the table joiner talk to this interface only, so they
/// do not know what carries the bytes: Bluetooth in the app, [MemoryLink]
/// in a test. The host end has one peer for each joiner; a joiner end has
/// one peer, the host.
///
/// A link carries whole messages: the receiver gets the bytes that the
/// sender gave, and the messages of one sender to one peer arrive in the
/// order of sending.
///
/// A link can break and come back: after the [PeerDisconnected] of a peer a
/// [PeerConnected] of the same peer id can follow. No message of the old
/// connection comes after its [PeerDisconnected]: a message that was on its
/// way is lost.
abstract interface class Link {
  /// What happens at this end: a peer connects, a peer is gone, a message
  /// arrives. The stream has one listener, and it keeps the events until
  /// the listener is there. It ends when the end is closed.
  Stream<LinkEvent> get events;

  /// The ids of the peers that are connected now.
  Set<String> get peers;

  /// Sends one whole message to one peer. The future completes when the
  /// link has taken the message, which does not prove that it arrives.
  ///
  /// Completes with a [StateError] when [peerId] is not connected.
  Future<void> send(String peerId, Uint8List message);

  /// Ends the link to one peer. The messages that this end sent to the peer
  /// before go out first; a message of the peer that has not arrived is
  /// lost. Does nothing when [peerId] is not connected.
  ///
  /// The link need not report the end with a [PeerDisconnected] at this
  /// end, so a caller does its own clean-up and takes a later
  /// [PeerDisconnected] of that peer as nothing new.
  Future<void> disconnect(String peerId);

  /// Closes this end: every peer is disconnected, and [events] ends. A
  /// second call does nothing.
  Future<void> close();
}

/// Something that happened at one end of a [Link].
sealed class LinkEvent {
  const LinkEvent(this.peerId);

  /// The peer that the event is about.
  final String peerId;
}

/// A peer is connected: this end can send to it.
final class PeerConnected extends LinkEvent {
  const PeerConnected(super.peerId);

  @override
  String toString() => 'PeerConnected($peerId)';
}

/// The link to a peer has ended.
final class PeerDisconnected extends LinkEvent {
  const PeerDisconnected(super.peerId);

  @override
  String toString() => 'PeerDisconnected($peerId)';
}

/// A whole message of a peer.
final class MessageReceived extends LinkEvent {
  const MessageReceived(super.peerId, this.message);

  /// The bytes that the peer sent. Input from outside the program.
  final Uint8List message;

  @override
  String toString() => 'MessageReceived($peerId, ${message.length} bytes)';
}

/// A link inside one process, for the tests and the simulation runner
/// (E03-REQ-01). This object is the host end; [join] gives the end of a
/// joiner.
///
/// Like a radio, the link delivers nothing inside a call: each event comes
/// in a later microtask of its own, in the order of the calls at all ends.
/// The [Link.peers] of an end change when its event arrives. So an end that
/// the other side has left can still send for a moment, and that message is
/// lost. The end that calls [disconnect] or [close] gets no
/// [PeerDisconnected] for it.
///
/// A test breaks the connection of a joiner with [drop] and restores it
/// with [reconnect].
final class MemoryLink implements Link {
  /// A host end with no joiner. A joiner sees the host as the peer
  /// [hostId].
  ///
  /// The link calls [onIdle] each time no event waits for its delivery any
  /// more: every listener has what was sent to it. A listener that
  /// subscribed after an event arrived gets that event later.
  MemoryLink({this.hostId = 'host', this.onIdle});

  /// The peer id of the host end at each joiner end.
  final String hostId;

  /// Called when the last waiting event was delivered, see
  /// [MemoryLink.new].
  final void Function()? onIdle;

  late final _MemoryEnd _host = _MemoryEnd(this);

  /// The newest connection of each joiner id.
  final Map<String, _Connection> _connections = {};

  /// The number of events that wait for their delivery.
  int _waiting = 0;

  /// True when no event waits for its delivery.
  bool get isIdle => _waiting == 0;

  /// Connects a joiner with the peer id [peerId] and returns its end. Both
  /// ends get a [PeerConnected] in a later microtask.
  ///
  /// Throws a [StateError] when the host end is closed or a joiner with
  /// that id is connected, and an [ArgumentError] for the id of the host.
  Link join(String peerId) {
    if (_host._closed) throw StateError('the host end is closed');
    if (peerId == hostId) {
      throw ArgumentError.value(peerId, 'peerId', 'is the id of the host');
    }
    if (_connections[peerId]?.open ?? false) {
      throw StateError('a joiner with the id $peerId is connected');
    }
    final joiner = _MemoryEnd(this);
    _connect(joiner, peerId);
    return joiner;
  }

  /// Breaks the connection of the joiner [peerId], as a radio does: both
  /// ends get a [PeerDisconnected] in a later microtask, and the messages
  /// that wait on the connection are lost, in both directions. The end of
  /// the joiner stays open, so [reconnect] can restore the connection.
  ///
  /// Throws a [StateError] when no joiner with that id is connected.
  void drop(String peerId) {
    final connection = _connections[peerId];
    if (connection == null || !connection.open) {
      throw StateError('no joiner with the id $peerId is connected');
    }
    connection
      ..open = false
      ..lost = true;
    final joiner = connection.joiner;
    _host._connections.remove(connection);
    joiner._connections.remove(connection);
    _schedule(_host, connection, _EventKind.disconnected);
    _schedule(joiner, connection, _EventKind.disconnected);
  }

  /// Connects the joiner [peerId] again, on the end that [join] returned.
  /// Both ends get a [PeerConnected] in a later microtask.
  ///
  /// Throws a [StateError] when the joiner is connected, when no joiner had
  /// that id, and when its end or the host end is closed.
  void reconnect(String peerId) {
    final old = _connections[peerId];
    if (old == null) throw StateError('no joiner had the id $peerId');
    if (old.open) throw StateError('the joiner $peerId is connected');
    if (_host._closed || old.joiner._closed) {
      throw StateError('an end of the link to $peerId is closed');
    }
    _connect(old.joiner, peerId);
  }

  /// Makes a new connection between the host end and [joiner].
  void _connect(_MemoryEnd joiner, String peerId) {
    final connection = _Connection(_host, joiner, peerId);
    _connections[peerId] = connection;
    _host._connections.add(connection);
    joiner._connections.add(connection);
    _schedule(_host, connection, _EventKind.connected);
    _schedule(joiner, connection, _EventKind.connected);
  }

  @override
  Stream<LinkEvent> get events => _host.events;

  @override
  Set<String> get peers => _host.peers;

  @override
  Future<void> send(String peerId, Uint8List message) =>
      _host.send(peerId, message);

  @override
  Future<void> disconnect(String peerId) => _host.disconnect(peerId);

  @override
  Future<void> close() => _host.close();

  /// Delivers one event of [connection] to [target] in a later microtask.
  void _schedule(
    _MemoryEnd target,
    _Connection connection,
    _EventKind kind, [
    Uint8List? message,
  ]) {
    _waiting++;
    scheduleMicrotask(() {
      target._receive(connection, kind, message);
      if (--_waiting == 0) onIdle?.call();
    });
  }
}

enum _EventKind { connected, disconnected, message }

/// The link between the host end and one joiner end.
final class _Connection {
  _Connection(this.host, this.joiner, this.joinerId);

  final _MemoryEnd host;
  final _MemoryEnd joiner;
  final String joinerId;

  /// False when one side has ended the connection, or the connection broke.
  bool open = true;

  /// True when the connection broke, see [MemoryLink.drop]: its messages
  /// are lost.
  bool lost = false;

  _MemoryEnd otherThan(_MemoryEnd end) => identical(end, host) ? joiner : host;

  /// The peer id of the other side at [end].
  String peerIdAt(_MemoryEnd end) =>
      identical(end, host) ? joinerId : host._link.hostId;
}

/// One end of a [MemoryLink].
final class _MemoryEnd implements Link {
  _MemoryEnd(this._link);

  final MemoryLink _link;

  /// Sync: the listener runs in the microtask of the delivery.
  final StreamController<LinkEvent> _controller = StreamController(sync: true);

  /// Every connection of this end that no side has ended.
  final Set<_Connection> _connections = {};

  /// The connections whose [PeerConnected] has arrived here, by peer id.
  final Map<String, _Connection> _peers = {};

  bool _closed = false;

  @override
  Stream<LinkEvent> get events => _controller.stream;

  @override
  Set<String> get peers => {..._peers.keys};

  @override
  Future<void> send(String peerId, Uint8List message) async {
    final connection = _peers[peerId];
    if (_closed || connection == null) {
      throw StateError('the peer $peerId is not connected');
    }
    // A copy: the message is the bytes of this moment.
    _link._schedule(
      connection.otherThan(this),
      connection,
      _EventKind.message,
      Uint8List.fromList(message),
    );
  }

  @override
  Future<void> disconnect(String peerId) async {
    final connection = _peers.remove(peerId);
    if (connection != null) _end(connection);
  }

  @override
  Future<void> close() async {
    if (_closed) return;
    _closed = true;
    _peers.clear();
    for (final connection in [..._connections]) {
      _end(connection);
    }
    unawaited(_controller.close());
  }

  /// Ends [connection] from this side and tells the other side.
  void _end(_Connection connection) {
    _connections.remove(connection);
    if (!connection.open) return;
    connection.open = false;
    _link._schedule(
      connection.otherThan(this),
      connection,
      _EventKind.disconnected,
    );
  }

  /// One event of [connection] arrives at this end.
  void _receive(_Connection connection, _EventKind kind, Uint8List? message) {
    if (_closed) return;
    final peerId = connection.peerIdAt(this);
    switch (kind) {
      case _EventKind.connected:
        // Ended before it began: this end never hears of the peer.
        if (!connection.open) return;
        _peers[peerId] = connection;
        _controller.add(PeerConnected(peerId));
      case _EventKind.disconnected:
        _connections.remove(connection);
        if (!identical(_peers[peerId], connection)) return;
        _peers.remove(peerId);
        _controller.add(PeerDisconnected(peerId));
      case _EventKind.message:
        // This end has ended the connection, or the connection broke: the
        // message is lost.
        if (!identical(_peers[peerId], connection) || connection.lost) return;
        _controller.add(MessageReceived(peerId, message!));
    }
  }
}

import 'dart:async';
import 'dart:convert';
import 'dart:typed_data';

import 'package:tichu_table/tichu_table.dart'
    show Link, LinkEvent, MessageReceived, PeerConnected, PeerDisconnected;

import 'ble_ports.dart';
import 'framing.dart';

/// The most bytes of a name in the advertisement of a table. An
/// advertisement has 31 bytes: next to its flags and the service id, 8
/// bytes are left for a name.
const int advertisedNameLength = 8;

/// The name of a table in its advertisement (E03-REQ-32): the longest
/// prefix of [playerName] that has at most [advertisedNameLength] bytes in
/// UTF-8 and cuts no character. A character is a Unicode code point here.
String advertisedName(String playerName) {
  final name = StringBuffer();
  var length = 0;
  for (final rune in playerName.runes) {
    final character = String.fromCharCode(rune);
    length += utf8.encode(character).length;
    if (length > advertisedNameLength) break;
    name.write(character);
  }
  return name.toString();
}

/// The host end of the Bluetooth link (AD-9, E03-REQ-31): a Bluetooth
/// peripheral that advertises the table and serves the joiners. The peer
/// id of a joiner is the device id of its phone at this phone.
///
/// A central is a peer from its subscription to the notify characteristic
/// on: that is the one signal that iOS and Android both give. It is gone
/// when its subscription or its connection ends.
///
/// A message travels as frames, see `framing.dart`. The sends to one peer
/// run one after the other, so the frames of 2 messages do not mix.
///
/// A peripheral cannot end the connection of a central on every platform.
/// So this end sends the close frame, forgets the peer and ignores what it
/// writes later; the joiner end ends the connection. That happens on
/// [disconnect] and [close], and when the radio fails a send or a frame of
/// the peer does not fit. In the last 2 cases the end also reports a
/// [PeerDisconnected], because its caller did not ask for the end.
final class BleHostLink implements Link {
  /// A host end on [port] that is not started. It writes its log lines to
  /// [log].
  BleHostLink(this._port, {this._log});

  final BlePeripheralPort _port;
  final void Function(String line)? _log;

  /// Sync: a listener gets an event in the moment in which the radio
  /// reports it, so no event of an old connection waits behind a call.
  final StreamController<LinkEvent> _events = StreamController(sync: true);
  final List<StreamSubscription<Object?>> _subscriptions = [];

  /// The peers, by device id.
  final Map<String, _Central> _centrals = {};

  /// The centrals that this end has ended and whose last frames go out,
  /// each with the future of its close frame.
  final Map<_Central, Future<void>> _leaving = {};

  bool _closed = false;

  /// Offers the table service and advertises it with the name of the host
  /// player [playerName], cut by [advertisedName].
  ///
  /// Completes with an [Exception] when the radio does not start. The
  /// caller then closes this end.
  Future<void> start(String playerName) async {
    _subscriptions
      ..add(_port.subscriptions.listen(_onSubscription))
      ..add(_port.disconnects.listen(_onGone))
      ..add(_port.writes.listen(_onWrite))
      ..add(
        _port.advertisingFailures.listen(
          (reason) => _log?.call('advertising failed: $reason'),
        ),
      );
    await _port.start(
      serviceId: tableServiceId,
      toHostCharacteristicId: toHostCharacteristicId,
      toJoinerCharacteristicId: toJoinerCharacteristicId,
      localName: advertisedName(playerName),
    );
  }

  @override
  Stream<LinkEvent> get events => _events.stream;

  @override
  Set<String> get peers => {..._centrals.keys};

  @override
  Future<void> send(String peerId, Uint8List message) {
    final central = _centrals[peerId];
    if (central == null) {
      return Future.error(_notConnected(peerId), StackTrace.current);
    }
    // A copy: the message is the bytes of this moment.
    final copy = Uint8List.fromList(message);
    return central.run(() => _sendFrames(central, copy));
  }

  @override
  Future<void> disconnect(String peerId) async {
    final central = _centrals.remove(peerId);
    if (central != null) await _sayGoodbye(central);
  }

  @override
  Future<void> close() async {
    if (_closed) return;
    _closed = true;
    for (final central in [..._centrals.values]) {
      unawaited(_sayGoodbye(central));
    }
    _centrals.clear();
    // The service must be there until the last frame is out.
    await Future.wait([..._leaving.values]);
    for (final subscription in _subscriptions) {
      await subscription.cancel();
    }
    try {
      await _port.stop();
    } on Exception catch (error) {
      _log?.call('the radio did not stop: $error');
    }
    unawaited(_events.close());
  }

  // -------------------------------------------------------------------------
  // The radio

  void _onSubscription(SubscriptionChange change) {
    if (_closed) return;
    final id = change.deviceId;
    if (!change.subscribed) {
      _onGone(id);
      return;
    }
    // The radio can report a subscription more than once.
    if (_centrals.containsKey(id)) return;
    // A new connection: no frame of an old one may reach it.
    _stopLeaving(id);
    _centrals[id] = _Central(id);
    _events.add(PeerConnected(id));
  }

  /// The subscription or the connection of [deviceId] has ended.
  void _onGone(String deviceId) {
    if (_closed) return;
    _stopLeaving(deviceId);
    final central = _centrals.remove(deviceId);
    if (central == null) return;
    central
      ..stopped = true
      ..gone = true;
    _events.add(PeerDisconnected(deviceId));
  }

  /// The radio has no connection for the last frames of [deviceId] any
  /// more.
  void _stopLeaving(String deviceId) {
    for (final central in _leaving.keys) {
      if (central.id == deviceId) {
        central
          ..stopped = true
          ..gone = true;
      }
    }
  }

  void _onWrite(CentralWrite write) {
    if (_closed) return;
    final central = _centrals[write.deviceId];
    if (central == null) {
      _log?.call('write of ${write.deviceId} ignored: not subscribed');
      return;
    }
    switch (central.reassembler.add(write.bytes)) {
      case FrameTaken():
        break;
      case WholeMessage(:final message):
        _events.add(MessageReceived(central.id, message));
      case BrokenStream(:final reason):
        _log?.call('link to ${central.id} closed: $reason');
        _drop(central);
    }
  }

  /// Sends [message] to [central] as the frames of its next message.
  Future<void> _sendFrames(_Central central, Uint8List message) async {
    if (central.stopped) throw _notConnected(central.id);
    final int? notifyLength;
    try {
      notifyLength = await _port.maxNotifyLength(central.id);
    } on Exception catch (error) {
      _sendFailed(central, error);
      throw _notConnected(central.id);
    }
    final frameLength = frameLengthFor(notifyLength);
    if (frameLength != central.frameLength) {
      central.frameLength = frameLength;
      _log?.call('frames of $frameLength bytes to ${central.id}');
    }
    final frames = splitIntoFrames(
      message,
      messageId: central.nextMessageId++,
      maxFrameLength: frameLength,
    );
    for (final frame in frames) {
      if (central.stopped) throw _notConnected(central.id);
      try {
        await _port.notify(central.id, frame);
      } on Exception catch (error) {
        _sendFailed(central, error);
        throw _notConnected(central.id);
      }
    }
  }

  /// The radio failed a send to [central]: the peer is ended.
  void _sendFailed(_Central central, Exception error) {
    if (central.stopped) return;
    // A central that the caller has ended is leaving already: its close
    // frame is on its way.
    if (!identical(_centrals[central.id], central)) {
      central.stopped = true;
      return;
    }
    _log?.call('link to ${central.id} closed: $error');
    _drop(central);
  }

  /// Ends [central] after a fault. The table learns it from the event, the
  /// joiner end from the close frame.
  void _drop(_Central central) {
    central.stopped = true;
    final peer = identical(_centrals[central.id], central);
    if (peer) _centrals.remove(central.id);
    unawaited(_sayGoodbye(central));
    if (peer) _events.add(PeerDisconnected(central.id));
  }

  /// Sends the close frame to [central] behind the frames that wait.
  Future<void> _sayGoodbye(_Central central) {
    final done = central.run(() async {
      if (central.gone) return;
      try {
        await _port.notify(central.id, closeFrame());
      } on Exception catch (error) {
        _log?.call('no close frame to ${central.id}: $error');
      }
    });
    _leaving[central] = done;
    return done.whenComplete(() => _leaving.remove(central));
  }

  static StateError _notConnected(String peerId) =>
      StateError('the peer $peerId is not connected');
}

/// A central that has subscribed: one connection of a joiner.
final class _Central {
  _Central(this.id);

  final String id;
  final Reassembler reassembler = Reassembler();

  /// The id of the next message to the central.
  int nextMessageId = 0;

  /// The frame length of the last send, for the log.
  int? frameLength;

  /// True when no frame of a message goes to the central any more.
  bool stopped = false;

  /// True when the radio has no connection to the central any more.
  bool gone = false;

  Future<void> _tail = Future.value();

  /// Runs [task] when every task before it has ended.
  Future<void> run(Future<void> Function() task) {
    final result = _tail.then((_) => task());
    _tail = result.then((_) {}, onError: (Object _) {});
    return result;
  }
}

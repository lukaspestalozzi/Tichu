import 'dart:async';
import 'dart:typed_data';

import 'package:tichu_table/tichu_table.dart'
    show
        Link,
        LinkEvent,
        MessageReceived,
        PeerConnected,
        PeerDisconnected,
        TimerFactory;

import 'ble_ports.dart';
import 'framing.dart';

/// The joiner end of the Bluetooth link (AD-9, E03-REQ-31): a Bluetooth
/// central with one peer, the host.
///
/// [connect] names the table one time. From then on the end keeps the
/// connection alive until [close] (E03-REQ-33): after a break it waits for
/// [retryPause] and tries the device id that it knows. When that fails, it
/// scans for [scanTime] for a table with the same device id or the same
/// name, because an Android phone can change its address, and tries what
/// it found. Then the pause comes again. The end reports each break with a
/// [PeerDisconnected] and each new connection with a [PeerConnected].
///
/// A message travels as frames, see `framing.dart`. A frame of the host
/// that does not fit, the close frame of the host, a write that the radio
/// fails and Bluetooth that goes off end the connection like a break.
final class BleJoinerLink implements Link {
  /// A joiner end on [port] with no table yet. It calls [createTimer] for
  /// the pause and the scan time, so a test passes a function with fake
  /// time, and it writes its log lines to [log].
  BleJoinerLink(this._port, {this._createTimer = Timer.new, this._log});

  /// The peer id of the host. A constant: the device id of a phone can
  /// change between 2 connections.
  static const String hostId = 'host';

  /// The wait before each attempt that follows a break or a failed
  /// attempt.
  static const Duration retryPause = Duration(seconds: 1);

  /// How long one scan for the table lasts. Android allows 5 scan starts in
  /// 30 s, so a scan does not end early when it has found the table.
  static const Duration scanTime = Duration(seconds: 7);

  /// How long the radio may take for one connection.
  static const Duration connectTimeout = Duration(seconds: 15);

  final BleCentralPort _port;
  final TimerFactory _createTimer;
  final void Function(String line)? _log;

  /// Sync: a listener gets an event in the moment in which the radio
  /// reports it, so no event of an old connection waits behind a call.
  final StreamController<LinkEvent> _events = StreamController(sync: true);

  /// The device id of the host as this phone knows it now, and the name of
  /// the table. Null before [connect].
  String? _deviceId;
  String _name = '';

  /// The connection to the host, or null while there is none.
  _HostConnection? _connection;

  /// The device id of the attempt to connect that runs now, or null.
  String? _attempting;

  /// The pause or the scan time that runs now.
  Timer? _timer;
  Completer<void>? _waiting;

  /// Listens to the state of Bluetooth of this phone, from [connect] on.
  StreamSubscription<bool>? _radio;

  bool _closed = false;

  /// Connects to [table], and from now on keeps the connection alive until
  /// [close]. The first [PeerConnected] comes when the connection is there.
  ///
  /// Throws a [StateError] for a second call and after [close].
  void connect(FoundTable table) {
    if (_closed) throw StateError('the end is closed');
    if (_deviceId != null) throw StateError('the end has its table');
    _deviceId = table.deviceId;
    _name = table.name;
    _radio = _port.radioOn.listen(_onRadio);
    unawaited(_reconnect(pause: false));
  }

  /// Bluetooth of this phone went off or on. Off ends the connection: not
  /// every phone reports that end in another way.
  void _onRadio(bool on) {
    final connection = _connection;
    if (on || connection == null) return;
    _log?.call('link to the host closed: Bluetooth is off');
    unawaited(_break(connection, disconnect: true));
  }

  /// Breaks the connection on purpose, for the link test (E03-REQ-38): the
  /// connection ends like a break of the radio, and the end connects
  /// again. Does nothing while there is no connection.
  void dropNow() {
    final connection = _connection;
    if (connection == null) return;
    _log?.call('link to the host dropped on purpose');
    unawaited(_break(connection, disconnect: true));
  }

  @override
  Stream<LinkEvent> get events => _events.stream;

  @override
  Set<String> get peers => {if (_connection != null) hostId};

  @override
  Future<void> send(String peerId, Uint8List message) {
    final connection = _connection;
    if (peerId != hostId || connection == null) {
      return Future.error(_notConnected(peerId), StackTrace.current);
    }
    // A copy: the message is the bytes of this moment.
    final copy = Uint8List.fromList(message);
    return connection.run(() => _sendFrames(connection, copy));
  }

  /// Ends the connection to the host when the messages that wait are out.
  /// The end reports a [PeerDisconnected] and connects again: it keeps the
  /// connection alive until [close].
  @override
  Future<void> disconnect(String peerId) async {
    final connection = _connection;
    if (peerId != hostId || connection == null) return;
    await connection.sent;
    await _break(connection, disconnect: true);
  }

  @override
  Future<void> close() async {
    if (_closed) return;
    _closed = true;
    _stopWaiting();
    await _radio?.cancel();
    final connection = _connection;
    _connection = null;
    if (connection != null) {
      await connection.sent;
      await _release(connection);
    } else if (_attempting case final deviceId?) {
      // The radio gives up the attempt.
      await _disconnect(deviceId);
    }
    unawaited(_events.close());
  }

  // -------------------------------------------------------------------------
  // Connect and reconnect

  /// Tries to connect until the connection is there or the end is closed.
  Future<void> _reconnect({required bool pause}) async {
    while (!_closed) {
      if (pause) await _wait(retryPause);
      pause = true;
      if (_closed) return;
      if (await _attempt(_deviceId!)) return;
      if (_closed) return;
      final found = await _scanForTable();
      if (found == null) continue;
      _deviceId = found;
      if (await _attempt(found)) return;
    }
  }

  /// One attempt to connect to [deviceId]. True when the connection is
  /// there; a step that fails ends the attempt and the connection.
  Future<bool> _attempt(String deviceId) async {
    final connection = _HostConnection(deviceId);
    _attempting = deviceId;
    try {
      await _port.connect(deviceId, timeout: connectTimeout);
      await _port.discoverServices(deviceId);
      final mtu = await _port.requestMtu(deviceId);
      connection.frameLength = frameLengthFor(mtu - 3);
      connection.frames = _port
          .frames(deviceId)
          .listen((frame) => _onFrame(connection, frame));
      await _port.subscribe(deviceId);
      if (!_closed) {
        connection.states = _port.connectionState(deviceId).listen((connected) {
          if (!connected) unawaited(_break(connection, disconnect: false));
        });
        _attempting = null;
        _connection = connection;
        _log?.call('connected to $deviceId: MTU $mtu');
        _events.add(const PeerConnected(hostId));
        return true;
      }
    } on Exception catch (error) {
      _log?.call('connect to $deviceId failed: $error');
    }
    _attempting = null;
    await _release(connection);
    return false;
  }

  /// Scans for the table. Returns the device id of the table when the scan
  /// found one with the known device id or the name of the table, or null.
  Future<String?> _scanForTable() async {
    String? found;
    final results = _port.scanResults.listen((table) {
      if (table.deviceId == _deviceId) {
        found = table.deviceId;
      } else if (_name.isNotEmpty && table.name == _name) {
        found ??= table.deviceId;
      }
    });
    try {
      await _port.startScan(tableServiceId);
    } on Exception catch (error) {
      _log?.call('no scan for the table: $error');
      await results.cancel();
      return null;
    }
    if (!_closed) await _wait(scanTime);
    await results.cancel();
    try {
      await _port.stopScan();
    } on Exception catch (error) {
      _log?.call('the scan did not stop: $error');
    }
    if (_closed) return null;
    if (found == null) {
      _log?.call('the scan did not find the table');
    } else if (found != _deviceId) {
      _log?.call('the scan found the table with the new device id $found');
    }
    return found;
  }

  /// Completes after [duration], or when the end is closed.
  Future<void> _wait(Duration duration) {
    final waiting = _waiting = Completer<void>();
    _timer = _createTimer(duration, _stopWaiting);
    return waiting.future;
  }

  void _stopWaiting() {
    _timer?.cancel();
    _timer = null;
    _waiting?.complete();
    _waiting = null;
  }

  // -------------------------------------------------------------------------
  // The connection

  void _onFrame(_HostConnection connection, Uint8List frame) {
    if (!identical(_connection, connection)) return;
    if (isCloseFrame(frame)) {
      _log?.call('the host closed the link');
      unawaited(_break(connection, disconnect: true));
      return;
    }
    switch (connection.reassembler.add(frame)) {
      case FrameTaken():
        break;
      case WholeMessage(:final message):
        _events.add(MessageReceived(hostId, message));
      case BrokenStream(:final reason):
        _log?.call('link to the host closed: $reason');
        unawaited(_break(connection, disconnect: true));
    }
  }

  /// Sends [message] to the host as the frames of the next message of
  /// [connection].
  Future<void> _sendFrames(
    _HostConnection connection,
    Uint8List message,
  ) async {
    if (connection.ended) throw _notConnected(hostId);
    final frames = splitIntoFrames(
      message,
      messageId: connection.nextMessageId++,
      maxFrameLength: connection.frameLength,
    );
    for (final frame in frames) {
      if (connection.ended) throw _notConnected(hostId);
      try {
        await _port.write(connection.deviceId, frame);
      } on Exception catch (error) {
        if (!connection.ended) {
          _log?.call('link to the host closed: $error');
          unawaited(_break(connection, disconnect: true));
        }
        throw _notConnected(hostId);
      }
    }
  }

  /// Ends [connection] at this end. The table joiner learns it inside the
  /// call, and the attempts to connect again start. With [disconnect] the
  /// end also ends the connection of the radio: the radio has not reported
  /// its end.
  Future<void> _break(
    _HostConnection connection, {
    required bool disconnect,
  }) async {
    if (!identical(_connection, connection)) return;
    _connection = null;
    connection.ended = true;
    _events.add(const PeerDisconnected(hostId));
    await _release(connection, disconnect: disconnect);
    unawaited(_reconnect(pause: true));
  }

  /// Stops listening to [connection] and ends the connection of the radio.
  Future<void> _release(
    _HostConnection connection, {
    bool disconnect = true,
  }) async {
    connection.ended = true;
    await connection.frames?.cancel();
    await connection.states?.cancel();
    if (disconnect) await _disconnect(connection.deviceId);
  }

  Future<void> _disconnect(String deviceId) async {
    try {
      await _port.disconnect(deviceId);
    } on Exception catch (error) {
      _log?.call('no disconnect from $deviceId: $error');
    }
  }

  static StateError _notConnected(String peerId) =>
      StateError('the peer $peerId is not connected');
}

/// One connection to the host, or the attempt to make one.
final class _HostConnection {
  _HostConnection(this.deviceId);

  final String deviceId;
  final Reassembler reassembler = Reassembler();

  /// The most bytes of one frame to the host.
  int frameLength = smallestFrameLength;

  /// The id of the next message to the host.
  int nextMessageId = 0;

  StreamSubscription<Uint8List>? frames;
  StreamSubscription<bool>? states;

  /// True when no frame goes out on the connection any more.
  bool ended = false;

  /// Completes when every send so far has ended.
  Future<void> sent = Future.value();

  /// Runs [task] when every task before it has ended.
  Future<void> run(Future<void> Function() task) {
    final result = sent.then((_) => task());
    sent = result.then((_) {}, onError: (Object _) {});
    return result;
  }
}

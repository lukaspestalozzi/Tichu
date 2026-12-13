import 'dart:async';
import 'dart:math';
import 'dart:typed_data';

import 'package:universal_ble/universal_ble.dart';

import 'framing.dart';
import 'link.dart';

/// The joiner end: a BLE central that finds a host, connects to it and
/// subscribes to its notifications. It has at most one peer, the host.
class BleJoiner implements Link {
  final Log log;
  final _events = StreamController<LinkEvent>.broadcast();
  final _sendQueue = SerialQueue();
  String? _hostId;
  int _maxWriteLength = minimumPacketLength;
  int _messageId = 0;
  StreamSubscription<Uint8List>? _values;
  StreamSubscription<bool>? _connection;

  BleJoiner(this.log);

  @override
  Stream<LinkEvent> get events => _events.stream;

  @override
  Set<String> get peers => {?_hostId};

  /// Hosts that advertise the prototype's service, as the scan reports them.
  Stream<BleDevice> get foundHosts => UniversalBle.scanStream;

  Future<void> startScan() => UniversalBle.startScan(
        scanFilter: ScanFilter(withServices: [serviceUuid]),
      );

  Future<void> stopScan() => UniversalBle.stopScan();

  /// Connects to the host and makes the link ready in both directions.
  Future<void> connect(
    String deviceId, {
    Duration timeout = const Duration(seconds: 15),
  }) async {
    if (_hostId != null) throw StateError('Already connected to $_hostId');
    try {
      await UniversalBle.connect(deviceId, timeout: timeout);
      await UniversalBle.discoverServices(deviceId);
      final mtu = await UniversalBle.requestMtu(deviceId, 517);
      _maxWriteLength = max(mtu - 3, minimumPacketLength);
      log('Connected to $deviceId, MTU $mtu');

      final reassembler = Reassembler();
      _values = UniversalBle.characteristicValueStream(
        deviceId,
        toJoinerCharacteristic,
        serviceId: serviceUuid,
      ).listen((frame) {
        final message = reassembler.add(frame);
        if (message != null) _events.add(MessageReceived(deviceId, message));
      });
      await UniversalBle.subscribeNotifications(
        deviceId,
        serviceUuid,
        toJoinerCharacteristic,
      );
      _connection = UniversalBle.connectionStream(deviceId).listen((connected) {
        if (!connected) _onDisconnected(deviceId);
      });
    } catch (_) {
      await _cancelSubscriptions();
      await UniversalBle.disconnect(deviceId).catchError((Object _) {});
      rethrow;
    }
    _hostId = deviceId;
    _events.add(PeerConnected(deviceId));
  }

  void _onDisconnected(String deviceId) {
    if (_hostId != deviceId) return;
    _hostId = null;
    _cancelSubscriptions();
    _events.add(PeerDisconnected(deviceId));
  }

  Future<void> _cancelSubscriptions() async {
    await _values?.cancel();
    await _connection?.cancel();
    _values = null;
    _connection = null;
  }

  @override
  Future<void> send(String peerId, Uint8List message) =>
      _sendQueue.run(() async {
        if (peerId != _hostId) throw StateError('Not connected to $peerId');
        final frames = splitIntoFrames(
          message,
          messageId: _messageId++,
          maxFrameLength: _maxWriteLength,
        );
        for (final frame in frames) {
          await UniversalBle.write(peerId, serviceUuid, toHostCharacteristic, frame);
        }
      });

  /// Closes the link on purpose.
  Future<void> disconnect() async {
    final hostId = _hostId;
    if (hostId == null) return;
    _onDisconnected(hostId);
    await UniversalBle.disconnect(hostId);
  }
}

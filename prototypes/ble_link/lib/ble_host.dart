import 'dart:async';
import 'dart:typed_data';

import 'package:universal_ble/universal_ble.dart';

import 'framing.dart';
import 'link.dart';

/// The host end: a BLE peripheral that advertises the table and serves the
/// joiners. A joiner counts as connected once it subscribes to the
/// to-joiner characteristic, because that is the one signal both iOS and
/// Android report.
class BleHost implements Link {
  final Log log;
  final _events = StreamController<LinkEvent>.broadcast();
  final _reassemblers = <String, Reassembler>{};
  final _sendQueues = <String, SerialQueue>{};
  final _subscriptions = <StreamSubscription<Object?>>[];
  int _messageId = 0;

  BleHost(this.log);

  @override
  Stream<LinkEvent> get events => _events.stream;

  @override
  Set<String> get peers => _reassemblers.keys.toSet();

  /// Starts advertising under [advertisedName] (8 characters at most, so that
  /// it fits in the advertisement next to the service UUID).
  Future<void> start(String advertisedName) async {
    final capabilities = await UniversalBlePeripheral.getCapabilities();
    if (!capabilities.supportsPeripheralMode) {
      throw StateError('This device cannot act as a BLE peripheral');
    }
    if (!capabilities.supportsTargetedCharacteristicUpdate) {
      log('WARNING: this device cannot notify one joiner alone. '
          'Results with 2 or more joiners are not valid.');
    }

    UniversalBlePeripheral.setWriteRequestHandlers(_onWrite);
    _subscriptions
      ..add(UniversalBlePeripheral.characteristicSubscriptionStream.listen(_onSubscription))
      ..add(UniversalBlePeripheral.connectionStateStream.listen((change) {
        log('Link layer: ${change.deviceId} ${change.connected ? 'connected' : 'disconnected'}');
        if (!change.connected) _removePeer(change.deviceId);
      }))
      ..add(UniversalBlePeripheral.mtuChangedStream.listen((change) {
        log('MTU of ${change.deviceId} is ${change.mtu}');
      }))
      ..add(UniversalBlePeripheral.advertisingStateStream.listen((change) {
        log('Advertising: ${change.state.name}${change.error == null ? '' : ' (${change.error})'}');
      }));

    await UniversalBlePeripheral.clearServices();
    await UniversalBlePeripheral.addService(
      BlePeripheralService(
        uuid: serviceUuid,
        characteristics: [
          BlePeripheralCharacteristic(
            uuid: toHostCharacteristic,
            properties: [CharacteristicProperty.write],
            permissions: [PeripheralAttributePermission.writeable],
          ),
          BlePeripheralCharacteristic(
            uuid: toJoinerCharacteristic,
            properties: [CharacteristicProperty.notify],
            permissions: [PeripheralAttributePermission.readable],
          ),
        ],
      ),
    );
    await UniversalBlePeripheral.startAdvertising(
      services: [serviceUuid],
      localName: advertisedName,
    );
  }

  void _onSubscription(BlePeripheralCharacteristicSubscriptionChanged change) {
    if (BleUuidParser.string(change.characteristicId) != toJoinerCharacteristic) return;
    if (!change.isSubscribed) {
      _removePeer(change.deviceId);
    } else if (!_reassemblers.containsKey(change.deviceId)) {
      _reassemblers[change.deviceId] = Reassembler();
      _events.add(PeerConnected(change.deviceId));
    }
  }

  void _removePeer(String deviceId) {
    _sendQueues.remove(deviceId);
    if (_reassemblers.remove(deviceId) != null) {
      _events.add(PeerDisconnected(deviceId));
    }
  }

  PeripheralWriteRequestResult? _onWrite(
    String deviceId,
    String characteristicId,
    int offset,
    Uint8List? value,
  ) {
    final reassembler = _reassemblers[deviceId];
    if (value == null || reassembler == null) {
      log('Write from $deviceId ignored (not subscribed yet, or empty)');
      return PeripheralWriteRequestResult();
    }
    final message = reassembler.add(value);
    if (message != null) _events.add(MessageReceived(deviceId, message));
    return PeripheralWriteRequestResult();
  }

  @override
  Future<void> send(String peerId, Uint8List message) =>
      (_sendQueues[peerId] ??= SerialQueue()).run(() => _sendNow(peerId, message));

  Future<void> _sendNow(String peerId, Uint8List message) async {
    final maxLength =
        await UniversalBlePeripheral.getMaximumNotifyLength(peerId) ?? minimumPacketLength;
    final frames = splitIntoFrames(
      message,
      messageId: _messageId++,
      maxFrameLength: maxLength,
    );
    for (final frame in frames) {
      await UniversalBlePeripheral.updateCharacteristicValue(
        characteristicId: toJoinerCharacteristic,
        value: frame,
        deviceId: peerId,
      );
    }
  }

  Future<void> stop() async {
    for (final subscription in _subscriptions) {
      await subscription.cancel();
    }
    _subscriptions.clear();
    UniversalBlePeripheral.setWriteRequestHandlers(null);
    await UniversalBlePeripheral.stopAdvertising();
    await UniversalBlePeripheral.clearServices();
    for (final deviceId in _reassemblers.keys.toList()) {
      _removePeer(deviceId);
    }
  }
}

/// The 2 Bluetooth ports on the plugin `universal_ble`: each member is one
/// call or one stream of the plugin, with its values in plain Dart types.
/// No test runs this file, so it holds as little as it can: a wrong line
/// here shows only on a phone.
///
/// A call of the plugin fails with an [Exception] (`UniversalBleException`,
/// `PlatformException` or `TimeoutException`), as the ports promise.
library;

import 'dart:async';
import 'dart:typed_data';

import 'package:universal_ble/universal_ble.dart';

import 'ble_ports.dart';

/// The peripheral port on `UniversalBlePeripheral`.
final class UniversalBlePeripheralPort implements BlePeripheralPort {
  final StreamController<CentralWrite> _writes = StreamController.broadcast();

  /// The notify characteristic of the last [start].
  String _toJoinerCharacteristicId = toJoinerCharacteristicId;

  /// How long the radio may take to say that it advertises.
  static const Duration _startTimeout = Duration(seconds: 10);

  /// True from a [start] that worked until [stop]: an advertising that
  /// ends in that time ended by itself.
  bool _advertising = false;

  @override
  Future<HostingState> hostingState() async =>
      switch (await UniversalBlePeripheral.getAvailabilityState()) {
        PeripheralReadinessState.ready => HostingState.ready,
        PeripheralReadinessState.unknown => HostingState.unknown,
        PeripheralReadinessState.bluetoothOff => HostingState.bluetoothOff,
        PeripheralReadinessState.unauthorized => HostingState.noPermission,
        PeripheralReadinessState.unsupported => HostingState.noPeripheralMode,
      };

  @override
  Future<void> start({
    required String serviceId,
    required String toHostCharacteristicId,
    required String toJoinerCharacteristicId,
    required String localName,
  }) async {
    _toJoinerCharacteristicId = toJoinerCharacteristicId;
    // The service has one characteristic that takes writes.
    UniversalBlePeripheral.setWriteRequestHandlers((
      deviceId,
      characteristicId,
      offset,
      value,
    ) {
      if (value != null) _writes.add((deviceId: deviceId, bytes: value));
      return PeripheralWriteRequestResult();
    });
    await UniversalBlePeripheral.clearServices();
    await UniversalBlePeripheral.addService(
      BlePeripheralService(
        uuid: serviceId,
        characteristics: [
          BlePeripheralCharacteristic(
            uuid: toHostCharacteristicId,
            properties: [CharacteristicProperty.write],
            permissions: [PeripheralAttributePermission.writeable],
          ),
          BlePeripheralCharacteristic(
            uuid: toJoinerCharacteristicId,
            properties: [CharacteristicProperty.notify],
            permissions: [PeripheralAttributePermission.readable],
          ),
        ],
      ),
    );
    // The call returns before the radio advertises, and a radio that
    // refuses says so on the stream only.
    final started = Completer<BlePeripheralAdvertisingStateChanged>();
    final states = UniversalBlePeripheral.advertisingStateStream.listen((
      change,
    ) {
      if (!started.isCompleted &&
          (change.state == PeripheralAdvertisingState.advertising ||
              change.state == PeripheralAdvertisingState.error)) {
        started.complete(change);
      }
    });
    try {
      await UniversalBlePeripheral.startAdvertising(
        services: [serviceId],
        localName: localName,
      );
      final change = await started.future.timeout(_startTimeout);
      if (change.state == PeripheralAdvertisingState.error) {
        throw Exception('advertising failed: ${change.error}');
      }
    } finally {
      await states.cancel();
    }
    _advertising = true;
  }

  @override
  Future<void> stop() async {
    _advertising = false;
    UniversalBlePeripheral.setWriteRequestHandlers(null);
    await UniversalBlePeripheral.stopAdvertising();
    await UniversalBlePeripheral.clearServices();
  }

  /// The service has one characteristic that a central can subscribe to.
  @override
  Stream<SubscriptionChange> get subscriptions =>
      UniversalBlePeripheral.characteristicSubscriptionStream.map(
        (change) =>
            (deviceId: change.deviceId, subscribed: change.isSubscribed),
      );

  @override
  Stream<String> get disconnects => UniversalBlePeripheral.connectionStateStream
      .where((change) => !change.connected)
      .map((change) => change.deviceId);

  /// An error of the radio, and an advertising that ends with no [stop]:
  /// an Android phone whose Bluetooth goes off closes its service too and
  /// does not start again.
  @override
  Stream<String> get advertisingFailures => UniversalBlePeripheral
      .advertisingStateStream
      .where(
        (change) =>
            change.state == PeripheralAdvertisingState.error ||
            (change.state == PeripheralAdvertisingState.idle && _advertising),
      )
      .map(
        (change) => change.state == PeripheralAdvertisingState.error
            ? change.error ?? 'no reason given'
            : 'the advertising ended by itself'
                  '${change.error == null ? '' : ': ${change.error}'}',
      );

  @override
  Stream<CentralWrite> get writes => _writes.stream;

  @override
  Future<void> notify(String deviceId, Uint8List bytes) =>
      UniversalBlePeripheral.updateCharacteristicValue(
        characteristicId: _toJoinerCharacteristicId,
        value: bytes,
        deviceId: deviceId,
      );

  @override
  Future<int?> maxNotifyLength(String deviceId) =>
      UniversalBlePeripheral.getMaximumNotifyLength(deviceId);
}

/// The central port on `UniversalBle`.
final class UniversalBleCentralPort implements BleCentralPort {
  /// The MTU that a central asks for: the largest one of Android.
  static const int _wantedMtu = 517;

  @override
  Future<void> requestPermissions() => UniversalBle.requestPermissions();

  @override
  Stream<bool> get radioOn => UniversalBle.availabilityStream.map(
    (state) => state == AvailabilityState.poweredOn,
  );

  @override
  Future<void> startScan(String serviceId) =>
      UniversalBle.startScan(scanFilter: ScanFilter(withServices: [serviceId]));

  @override
  Stream<FoundTable> get scanResults => UniversalBle.scanStream.map(
    // `name` of the plugin drops every character that is not ASCII.
    (device) => (deviceId: device.deviceId, name: device.rawName ?? ''),
  );

  @override
  Future<void> stopScan() => UniversalBle.stopScan();

  @override
  Future<void> connect(String deviceId, {required Duration timeout}) =>
      UniversalBle.connect(deviceId, timeout: timeout);

  @override
  Future<void> discoverServices(String deviceId) =>
      UniversalBle.discoverServices(deviceId);

  @override
  Future<int> requestMtu(String deviceId) =>
      UniversalBle.requestMtu(deviceId, _wantedMtu);

  @override
  Future<void> subscribe(String deviceId) =>
      UniversalBle.subscribeNotifications(
        deviceId,
        tableServiceId,
        toJoinerCharacteristicId,
      );

  @override
  Stream<Uint8List> frames(String deviceId) =>
      UniversalBle.characteristicValueStream(
        deviceId,
        toJoinerCharacteristicId,
        serviceId: tableServiceId,
      );

  @override
  Stream<bool> connectionState(String deviceId) =>
      UniversalBle.connectionStream(deviceId);

  @override
  Future<void> write(String deviceId, Uint8List bytes) => UniversalBle.write(
    deviceId,
    tableServiceId,
    toHostCharacteristicId,
    bytes,
  );

  @override
  Future<void> disconnect(String deviceId) => UniversalBle.disconnect(deviceId);
}

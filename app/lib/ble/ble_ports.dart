/// The 2 ports of the Bluetooth transport: every call of the Bluetooth
/// plugin lies behind one of them, so the transport runs in a test on a
/// fake radio. The app passes the ports of `universal_ble_ports.dart`.
///
/// A call that the radio or the phone does not carry out completes with an
/// [Exception] of any kind. That is expected input of the transport: it
/// writes a log line and goes on.
library;

import 'dart:typed_data';

/// The GATT service of a Tichu table (AD-9). A joiner writes its frames to
/// [toHostCharacteristicId], and the host notifies its frames on
/// [toJoinerCharacteristicId].
const String tableServiceId = 'c6af1624-d8b2-4e12-aea0-806ab4785f99';
const String toHostCharacteristicId = '9c79bb1f-1c19-4b6c-91f6-a899f4231a63';
const String toJoinerCharacteristicId = 'ef8082e3-345b-410d-a663-a8297c45725e';

/// Whether a phone can host a table now.
enum HostingState {
  /// The phone can advertise.
  ready,

  /// The radio has not said yet. An iPhone answers this for a moment after
  /// the first call of the port.
  unknown,

  /// Bluetooth is off.
  bluetoothOff,

  /// The app may not advertise. On Android this is also the answer before
  /// the first [BlePeripheralPort.start], which asks the player.
  noPermission,

  /// The phone cannot be a Bluetooth peripheral.
  noPeripheralMode,
}

/// A central subscribed to the notifications of the host, or ended its
/// subscription.
typedef SubscriptionChange = ({String deviceId, bool subscribed});

/// The bytes that the central [deviceId] wrote to the host.
typedef CentralWrite = ({String deviceId, Uint8List bytes});

/// The Bluetooth peripheral of this phone: the radio of a host.
abstract interface class BlePeripheralPort {
  /// Whether the phone can host a table now.
  Future<HostingState> hostingState();

  /// Offers the service [serviceId] with a characteristic that a central
  /// writes and one that notifies, and advertises it with the name
  /// [localName]. Completes when the phone advertises, and with an
  /// [Exception] when it does not. A failure of the advertising can also
  /// come later, see [advertisingFailures].
  Future<void> start({
    required String serviceId,
    required String toHostCharacteristicId,
    required String toJoinerCharacteristicId,
    required String localName,
  });

  /// Ends the advertising and removes the service.
  Future<void> stop();

  /// Each change of a subscription to the notify characteristic.
  Stream<SubscriptionChange> get subscriptions;

  /// The device id of each central whose connection has ended. Not every
  /// platform reports it: iOS reports the end of the subscription only.
  Stream<String> get disconnects;

  /// The reason of each failure of the advertising.
  Stream<String> get advertisingFailures;

  /// Each write of a central to the write characteristic.
  Stream<CentralWrite> get writes;

  /// Sends [bytes] to the central [deviceId] as one notification. The
  /// future completes when the radio has taken it.
  Future<void> notify(String deviceId, Uint8List bytes);

  /// The most bytes of one notification to [deviceId], or null when the
  /// radio does not know it.
  Future<int?> maxNotifyLength(String deviceId);
}

/// A table that a scan found: the device id of the host on this phone and
/// the name in its advertisement, which is empty when it has none.
typedef FoundTable = ({String deviceId, String name});

/// The Bluetooth central of this phone: the radio of a joiner. A central
/// uses the characteristics [toHostCharacteristicId] and
/// [toJoinerCharacteristicId] of the service [tableServiceId].
abstract interface class BleCentralPort {
  /// Asks the player for the Bluetooth permissions when the app does not
  /// have them. Completes with an [Exception] when the player says no.
  Future<void> requestPermissions();

  /// False each time Bluetooth of this phone stops being on, and true each
  /// time it is on again. Not every platform reports the end of a
  /// connection in [connectionState] when Bluetooth goes off.
  Stream<bool> get radioOn;

  /// Starts a scan for the devices that advertise [serviceId]. The results
  /// come in [scanResults].
  Future<void> startScan(String serviceId);

  /// What the running scan finds. A device can come more than once.
  Stream<FoundTable> get scanResults;

  Future<void> stopScan();

  /// Connects to [deviceId]. Completes with an [Exception] when the
  /// connection is not there after [timeout].
  Future<void> connect(String deviceId, {required Duration timeout});

  Future<void> discoverServices(String deviceId);

  /// Asks for the largest MTU and returns the MTU of the connection.
  Future<int> requestMtu(String deviceId);

  /// Subscribes to the notifications of the host.
  Future<void> subscribe(String deviceId);

  /// The bytes of each notification of the host [deviceId].
  Stream<Uint8List> frames(String deviceId);

  /// True for each new connection to [deviceId] and false for each end of
  /// one.
  Stream<bool> connectionState(String deviceId);

  /// Writes [bytes] to the host [deviceId]. The future completes when the
  /// host has confirmed the write.
  Future<void> write(String deviceId, Uint8List bytes);

  /// Ends the connection to [deviceId], or the attempt to connect.
  Future<void> disconnect(String deviceId);
}

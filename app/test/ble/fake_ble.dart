import 'dart:async';
import 'dart:typed_data';

import 'package:tichu_app/ble/ble_ports.dart';

/// What a port of the fake radio throws when the radio does not carry out
/// a call.
class FakeBleFailure implements Exception {
  const FakeBleFailure(this.message);

  final String message;

  @override
  String toString() => 'FakeBleFailure: $message';
}

/// The radio of the tests: it joins fake peripheral ports and fake central
/// ports, which find each other by service id.
///
/// Like a radio, it delivers nothing inside a call: what one port sends
/// reaches the other one in a later microtask. A test breaks a connection
/// with [breakConnection] and makes a phone unreachable with
/// [FakePeripheralPort.reachable].
class FakeRadio {
  final List<FakePeripheralPort> _peripherals = [];
  final List<FakeCentralPort> _centrals = [];

  /// Every connection that was made, oldest first.
  final List<FakeConnection> connections = [];

  /// The peripheral port of the phone [deviceId].
  FakePeripheralPort peripheral(String deviceId) {
    final port = FakePeripheralPort._(this, deviceId);
    _peripherals.add(port);
    return port;
  }

  /// The central port of the phone [deviceId]. Each of its connections has
  /// the MTU [mtu].
  FakeCentralPort central(String deviceId, {int mtu = 185}) {
    final port = FakeCentralPort._(this, deviceId, mtu);
    _centrals.add(port);
    return port;
  }

  /// The open connection of the central [centralId], or null.
  FakeConnection? connectionOf(String centralId) {
    for (final connection in connections) {
      if (connection.open && connection.central.deviceId == centralId) {
        return connection;
      }
    }
    return null;
  }

  /// Breaks the connection of [central], as a radio does: both ends learn
  /// of it in a later microtask, and what is on its way is lost.
  void breakConnection(FakeCentralPort central) {
    final connection = connectionOf(central.deviceId);
    if (connection == null) {
      throw StateError('${central.deviceId} has no connection');
    }
    connection._end();
  }

  /// Runs [action] in a later microtask and completes then.
  Future<void> _later(void Function() action) {
    final done = Completer<void>();
    scheduleMicrotask(() {
      action();
      done.complete();
    });
    return done.future;
  }

  /// Tells each scanning central about [peripheral].
  void _advertise(FakePeripheralPort peripheral) {
    for (final central in _centrals) {
      central._see(peripheral);
    }
  }

  FakePeripheralPort? _find(String deviceId) {
    for (final peripheral in _peripherals) {
      if (peripheral.deviceId == deviceId) return peripheral;
    }
    return null;
  }
}

/// One connection of a central to a peripheral on the [FakeRadio].
class FakeConnection {
  FakeConnection._(this.central, this.peripheral, this.mtu);

  final FakeCentralPort central;
  final FakePeripheralPort peripheral;

  /// The most bytes of one frame are [mtu] minus 3.
  final int mtu;

  bool open = true;
  bool subscribed = false;

  /// The frames that the peripheral sent on this connection, also those
  /// that were lost.
  final List<Uint8List> notified = [];

  /// The frames that the central sent on this connection.
  final List<Uint8List> written = [];

  /// Ends the connection and tells both ends in a later microtask. With
  /// [tellCentral] false the central gets no event, like a phone whose
  /// Bluetooth went off.
  void _end({bool tellCentral = true}) {
    if (!open) return;
    open = false;
    final wasSubscribed = subscribed;
    subscribed = false;
    final radio = central._radio;
    final host = peripheral.deviceId;
    final phone = central.deviceId;
    if (tellCentral) {
      radio._later(
        () => central._states.add((deviceId: host, connected: false)),
      );
    }
    if (wasSubscribed && peripheral.reportsUnsubscribe) {
      radio._later(
        () =>
            peripheral._subscriptions.add((deviceId: phone, subscribed: false)),
      );
    }
    if (peripheral.reportsDisconnects) {
      radio._later(() => peripheral._disconnects.add(phone));
    }
  }

  void _checkLength(Uint8List bytes) {
    if (bytes.length > mtu - 3) {
      throw StateError(
        'a frame of ${bytes.length} bytes on a connection with the MTU $mtu',
      );
    }
  }
}

/// The peripheral port of one phone on the [FakeRadio].
class FakePeripheralPort implements BlePeripheralPort {
  FakePeripheralPort._(this._radio, this.deviceId);

  final FakeRadio _radio;

  /// The id of this phone at a central. A test changes it like an Android
  /// phone that takes a new address.
  String deviceId;

  /// What [hostingState] answers.
  HostingState state = HostingState.ready;

  /// When set, [start] fails with it.
  Exception? startFailure;

  /// When set, a [start] waits until it completes.
  Future<void>? holdStart;

  /// False while no central can reach this phone: a connect fails, and a
  /// scan does not find it.
  bool reachable = true;

  /// False for a radio that does not know the notify length of a central.
  bool knowsNotifyLength = true;

  /// When true, each [notify] fails.
  bool failNotify = false;

  /// When set, a [notify] waits until it completes.
  Future<void>? holdNotify;

  /// True for a radio that reports the end of a subscription when a
  /// connection ends, and for one that reports the end of the connection.
  bool reportsUnsubscribe = true;
  bool reportsDisconnects = true;

  /// The service and the name of the running advertising, or null.
  ({String serviceId, String name})? advertising;

  /// The characteristic ids of the last [start].
  String? toHostId;
  String? toJoinerId;

  /// How often [start] and [stop] were called.
  int starts = 0;
  int stops = 0;

  final _subscriptions = StreamController<SubscriptionChange>.broadcast(
    sync: true,
  );
  final _disconnects = StreamController<String>.broadcast(sync: true);
  final _failures = StreamController<String>.broadcast(sync: true);
  final _writes = StreamController<CentralWrite>.broadcast(sync: true);

  @override
  Future<HostingState> hostingState() async => state;

  @override
  Future<void> start({
    required String serviceId,
    required String toHostCharacteristicId,
    required String toJoinerCharacteristicId,
    required String localName,
  }) async {
    starts++;
    if (holdStart case final hold?) await hold;
    if (startFailure case final failure?) throw failure;
    toHostId = toHostCharacteristicId;
    toJoinerId = toJoinerCharacteristicId;
    advertising = (serviceId: serviceId, name: localName);
    advertiseAgain();
  }

  /// One more advertisement of this phone reaches the scanning centrals.
  void advertiseAgain() => _radio._later(() => _radio._advertise(this));

  /// The advertising fails with [reason], after [start] has completed.
  void failAdvertising(String reason) {
    advertising = null;
    _radio._later(() => _failures.add(reason));
  }

  @override
  Future<void> stop() async {
    stops++;
    advertising = null;
  }

  @override
  Stream<SubscriptionChange> get subscriptions => _subscriptions.stream;

  @override
  Stream<String> get disconnects => _disconnects.stream;

  @override
  Stream<String> get advertisingFailures => _failures.stream;

  @override
  Stream<CentralWrite> get writes => _writes.stream;

  @override
  Future<void> notify(String deviceId, Uint8List bytes) async {
    final connection = _radio.connectionOf(deviceId);
    if (failNotify || connection == null || !connection.subscribed) {
      throw FakeBleFailure('no notification to $deviceId');
    }
    connection._checkLength(bytes);
    final copy = Uint8List.fromList(bytes);
    connection.notified.add(copy);
    if (holdNotify case final hold?) await hold;
    await _radio._later(() {
      if (connection.open) {
        connection.central._frames.add((deviceId: this.deviceId, bytes: copy));
      }
    });
  }

  @override
  Future<int?> maxNotifyLength(String deviceId) async {
    final connection = _radio.connectionOf(deviceId);
    if (connection == null || !knowsNotifyLength) return null;
    return connection.mtu - 3;
  }
}

/// The central port of one phone on the [FakeRadio].
class FakeCentralPort implements BleCentralPort {
  FakeCentralPort._(this._radio, this.deviceId, this.mtu);

  final FakeRadio _radio;

  /// The id of this phone at a peripheral.
  final String deviceId;

  /// The MTU of each new connection of this phone.
  int mtu;

  /// When true, [requestPermissions] fails.
  bool permissionDenied = false;

  /// When true, [startScan] fails.
  bool failScan = false;

  /// The calls that fail one time: `discoverServices`, `requestMtu` or
  /// `subscribe`. A failed call takes its name out.
  final Set<String> failOnce = {};

  /// A connection breaks in the call with this name, which then fails.
  String? breakIn;

  /// When true, each [write] fails.
  bool failWrites = false;

  /// The service of the running scan, or null.
  String? scanning;

  /// False while Bluetooth of this phone is off: no connect works.
  bool bluetoothOn = true;

  /// Switches Bluetooth of this phone off or on. Off ends its connection
  /// with no event for it in [connectionState], as an iPhone does: the
  /// one sign is [radioOn].
  void switchBluetooth({required bool on}) {
    bluetoothOn = on;
    if (!on) _radio.connectionOf(deviceId)?._end(tellCentral: false);
    _radio._later(() => _radioOn.add(on));
  }

  /// The calls of this port, oldest first, as `connect <id>`,
  /// `discoverServices`, `requestMtu`, `subscribe`, `disconnect <id>`,
  /// `startScan` and `stopScan`. No write is in the list.
  final List<String> calls = [];

  final _found = StreamController<FoundTable>.broadcast(sync: true);
  final _frames = StreamController<CentralWrite>.broadcast(sync: true);
  final _states =
      StreamController<({String deviceId, bool connected})>.broadcast(
        sync: true,
      );
  final _radioOn = StreamController<bool>.broadcast(sync: true);

  @override
  Stream<bool> get radioOn => _radioOn.stream;

  /// When set, a [requestPermissions] waits until it completes, like a
  /// phone that shows its question. A second request in that time fails,
  /// as the plugin does it on Android.
  Future<void>? holdPermissions;
  bool _asking = false;

  @override
  Future<void> requestPermissions() async {
    if (_asking) {
      throw const FakeBleFailure('permission request already in progress');
    }
    if (holdPermissions case final hold?) {
      _asking = true;
      await hold;
      _asking = false;
    }
    if (permissionDenied) throw const FakeBleFailure('permission denied');
  }

  @override
  Future<void> startScan(String serviceId) async {
    calls.add('startScan');
    if (failScan) throw const FakeBleFailure('the scan does not start');
    scanning = serviceId;
    for (final peripheral in _radio._peripherals) {
      _radio._later(() => _see(peripheral));
    }
  }

  void _see(FakePeripheralPort peripheral) {
    final advertising = peripheral.advertising;
    if (scanning == null ||
        advertising == null ||
        advertising.serviceId != scanning ||
        !peripheral.reachable) {
      return;
    }
    _found.add((deviceId: peripheral.deviceId, name: advertising.name));
  }

  @override
  Stream<FoundTable> get scanResults => _found.stream;

  @override
  Future<void> stopScan() async {
    calls.add('stopScan');
    scanning = null;
  }

  @override
  Future<void> connect(String deviceId, {required Duration timeout}) async {
    calls.add('connect $deviceId');
    // The answer of a radio comes later.
    await _radio._later(() {});
    final peripheral = _radio._find(deviceId);
    if (!bluetoothOn ||
        peripheral == null ||
        !peripheral.reachable ||
        peripheral.advertising == null) {
      throw FakeBleFailure('no connection to $deviceId');
    }
    _radio.connectionOf(this.deviceId)?._end();
    _radio.connections.add(FakeConnection._(this, peripheral, mtu));
    _states.add((deviceId: deviceId, connected: true));
  }

  /// The open connection to [deviceId], after the step [name] of a connect.
  FakeConnection _step(String name, String deviceId) {
    calls.add(name);
    final connection = _radio.connectionOf(this.deviceId);
    if (connection == null || connection.peripheral.deviceId != deviceId) {
      throw FakeBleFailure('$name: no connection to $deviceId');
    }
    if (failOnce.remove(name)) throw FakeBleFailure('$name failed');
    if (breakIn == name) {
      breakIn = null;
      connection._end();
      throw FakeBleFailure('$name: the connection broke');
    }
    return connection;
  }

  @override
  Future<void> discoverServices(String deviceId) async {
    _step('discoverServices', deviceId);
  }

  @override
  Future<int> requestMtu(String deviceId) async =>
      _step('requestMtu', deviceId).mtu;

  @override
  Future<void> subscribe(String deviceId) async {
    final connection = _step('subscribe', deviceId)..subscribed = true;
    await _radio._later(() {
      if (!connection.open) return;
      connection.peripheral._subscriptions.add((
        deviceId: this.deviceId,
        subscribed: true,
      ));
    });
  }

  /// Ends the subscription and keeps the connection. No call of the port:
  /// the joiner end never does it.
  void unsubscribe(String deviceId) {
    final connection = _radio.connectionOf(this.deviceId)!..subscribed = false;
    _radio._later(
      () => connection.peripheral._subscriptions.add((
        deviceId: this.deviceId,
        subscribed: false,
      )),
    );
  }

  @override
  Stream<Uint8List> frames(String deviceId) => _frames.stream
      .where((frame) => frame.deviceId == deviceId)
      .map((frame) => frame.bytes);

  @override
  Stream<bool> connectionState(String deviceId) => _states.stream
      .where((state) => state.deviceId == deviceId)
      .map((state) => state.connected);

  @override
  Future<void> write(String deviceId, Uint8List bytes) async {
    final connection = _radio.connectionOf(this.deviceId);
    if (failWrites ||
        connection == null ||
        connection.peripheral.deviceId != deviceId) {
      throw FakeBleFailure('no write to $deviceId');
    }
    connection._checkLength(bytes);
    final copy = Uint8List.fromList(bytes);
    connection.written.add(copy);
    await _radio._later(() {
      if (connection.open) {
        connection.peripheral._writes.add((
          deviceId: this.deviceId,
          bytes: copy,
        ));
      }
    });
  }

  @override
  Future<void> disconnect(String deviceId) async {
    calls.add('disconnect $deviceId');
    final connection = _radio.connectionOf(this.deviceId);
    if (connection != null && connection.peripheral.deviceId == deviceId) {
      connection._end();
    }
  }
}

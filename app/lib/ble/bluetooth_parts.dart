import 'ble_ports.dart';

/// What the app needs from the phone for a Bluetooth table: its Bluetooth
/// radio and its wake lock. `main.dart` makes the real ones, a test passes
/// fakes. The link test and the table of the players use the same set.
final class BluetoothParts {
  const BluetoothParts({
    required this.peripheral,
    required this.central,
    required this.keepScreenOn,
  });

  final BlePeripheralPort peripheral;
  final BleCentralPort central;

  /// Turns the wake lock of the phone on and off (E03-REQ-34).
  final Future<void> Function(bool on) keepScreenOn;
}

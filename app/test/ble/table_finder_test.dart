import 'package:flutter_test/flutter_test.dart';
import 'package:tichu_app/ble/ble_ports.dart';
import 'package:tichu_app/ble/table_finder.dart';

import 'fake_ble.dart';

Future<void> advertise(
  FakePeripheralPort port,
  String name, {
  String serviceId = tableServiceId,
}) => port.start(
  serviceId: serviceId,
  toHostCharacteristicId: toHostCharacteristicId,
  toJoinerCharacteristicId: toJoinerCharacteristicId,
  localName: name,
);

void main() {
  late FakeRadio radio;
  late FakeCentralPort port;
  late TableFinder finder;
  late int changes;

  setUp(() {
    radio = FakeRadio();
    port = radio.central('phone-1');
    changes = 0;
    finder = TableFinder(port, onChange: () => changes++);
  });

  group('E03-REQ-32 tables nearby', () {
    test('2 hosts advertise the table service and one device another '
        'service: the list has the 2 tables with device id and name', () async {
      await advertise(radio.peripheral('host-a'), 'Maximili');
      await advertise(radio.peripheral('host-b'), 'Q');
      await advertise(
        radio.peripheral('watch'),
        'Watch',
        serviceId: '0000180d-0000-1000-8000-00805f9b34fb',
      );
      expect(finder.tables, isEmpty);
      await finder.start();
      await pumpEventQueue();
      expect(finder.tables, [
        (deviceId: 'host-a', name: 'Maximili'),
        (deviceId: 'host-b', name: 'Q'),
      ]);
      expect(changes, 2);
    });

    test('a second advertisement of the same device does not double '
        'it', () async {
      final host = radio.peripheral('host-a');
      await advertise(host, 'Q');
      await finder.start();
      await pumpEventQueue();
      host.advertiseAgain();
      await pumpEventQueue();
      expect(finder.tables, [(deviceId: 'host-a', name: 'Q')]);
      expect(changes, 1);
    });

    test('a host with no name is listed with an empty name, and gets its '
        'name when a later advertisement has one', () async {
      final nameless = radio.peripheral('host-a');
      await advertise(nameless, '');
      await advertise(radio.peripheral('host-b'), 'Q');
      await finder.start();
      await pumpEventQueue();
      expect(finder.tables, [
        (deviceId: 'host-a', name: ''),
        (deviceId: 'host-b', name: 'Q'),
      ]);
      await advertise(nameless, 'Zoë');
      await pumpEventQueue();
      expect(finder.tables, [
        (deviceId: 'host-a', name: 'Zoë'),
        (deviceId: 'host-b', name: 'Q'),
      ]);
      expect(changes, 3);
    });

    test('a table that comes later is added', () async {
      await finder.start();
      await pumpEventQueue();
      expect(finder.tables, isEmpty);
      await advertise(radio.peripheral('host-a'), 'Q');
      await pumpEventQueue();
      expect(finder.tables, [(deviceId: 'host-a', name: 'Q')]);
    });

    test('stop ends the scan and keeps the list; the next start begins with '
        'an empty list', () async {
      final host = radio.peripheral('host-a');
      await advertise(host, 'Q');
      await finder.start();
      await pumpEventQueue();
      await finder.stop();
      expect(port.scanning, isNull);
      expect(port.calls, ['startScan', 'stopScan']);
      await advertise(radio.peripheral('host-b'), 'Late');
      await pumpEventQueue();
      expect(finder.tables, [(deviceId: 'host-a', name: 'Q')]);

      // A second stop does nothing.
      await finder.stop();
      expect(port.calls, ['startScan', 'stopScan']);

      // The table "host-a" is gone when the player looks again.
      await host.stop();
      await finder.start();
      await pumpEventQueue();
      expect(finder.tables, [(deviceId: 'host-b', name: 'Late')]);
      await finder.stop();
    });

    test('a scan that does not start: the Exception of the radio', () async {
      port.failScan = true;
      await expectLater(finder.start(), throwsA(isA<FakeBleFailure>()));
      expect(finder.tables, isEmpty);
      // Nothing to stop.
      await finder.stop();
      expect(port.calls, ['startScan']);
    });
  });
}

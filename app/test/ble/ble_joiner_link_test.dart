import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:tichu_app/ble/ble_joiner_link.dart';
import 'package:tichu_app/ble/ble_ports.dart';
import 'package:tichu_app/ble/framing.dart';
import 'package:tichu_table/tichu_table.dart';

import 'fake_ble.dart';
import 'fake_time.dart';

const hostPhone = 'host-phone';
const phone = 'phone-1';
const table = (deviceId: hostPhone, name: 'Q');
const second = Duration(seconds: 1);

Uint8List bytes(int n, [int salt = 7]) =>
    Uint8List.fromList(List.generate(n, (i) => (i * 31 + salt) & 0xff));

/// A joiner end on a fake radio, and a host that the test plays through
/// its peripheral port.
class JoinerEnd {
  JoinerEnd({int mtu = 185}) {
    host = radio.peripheral(hostPhone);
    port = radio.central(phone, mtu: mtu);
    link = BleJoinerLink(port, createTimer: time.createTimer, log: log.add);
    link.events.listen((event) {
      events.add('$event');
      if (event is MessageReceived) messages.add(event.message);
    }, onDone: () => done = true);
  }

  final radio = FakeRadio();
  final time = FakeTime();
  late final FakePeripheralPort host;
  late final FakeCentralPort port;
  late final BleJoinerLink link;
  final log = <String>[];
  final events = <String>[];
  final messages = <Uint8List>[];
  bool done = false;

  Future<void> advertise(FakePeripheralPort port, String name) => port.start(
    serviceId: tableServiceId,
    toHostCharacteristicId: toHostCharacteristicId,
    toJoinerCharacteristicId: toJoinerCharacteristicId,
    localName: name,
  );

  /// The host advertises, and the joiner end is connected to it.
  Future<void> connect() async {
    await advertise(host, table.name);
    link.connect(table);
    await pumpEventQueue();
    expect(events, ['PeerConnected(host)']);
  }

  /// The host sends [message] as the frames of the message [id].
  Future<void> hostSends(Uint8List message, {required int id}) async {
    for (final frame in splitIntoFrames(
      message,
      messageId: id,
      maxFrameLength: 20,
    )) {
      await host.notify(phone, frame);
    }
  }

  /// The frames that the joiner end wrote on its newest connection.
  List<Uint8List> get written => radio.connections.last.written;
}

/// The messages in [frames], which must hold no other frame.
List<Uint8List> messagesIn(Iterable<Uint8List> frames) {
  final reassembler = Reassembler();
  return [
    for (final frame in frames)
      switch (reassembler.add(frame)) {
        WholeMessage(:final message) => message,
        FrameTaken() => null,
        BrokenStream(:final reason) => fail(reason),
      },
  ].nonNulls.toList();
}

void main() {
  late JoinerEnd end;

  setUp(() => end = JoinerEnd());

  tearDown(() => end.link.close());

  group('E03-REQ-31 joiner link', () {
    test('connect, service discovery, MTU request and subscription; then '
        'PeerConnected of the peer "host"', () async {
      final subscriptions = <SubscriptionChange>[];
      end.host.subscriptions.listen(subscriptions.add);
      await end.advertise(end.host, 'Q');
      expect(end.link.peers, isEmpty);
      end.link.connect(table);
      await pumpEventQueue();
      expect(end.port.calls, [
        'connect host-phone',
        'discoverServices',
        'requestMtu',
        'subscribe',
      ]);
      expect(end.events, ['PeerConnected(host)']);
      expect(end.link.peers, {'host'});
      expect(BleJoinerLink.hostId, 'host');
      expect(subscriptions, [(deviceId: phone, subscribed: true)]);
      expect(end.log, contains('connected to host-phone: MTU 185'));
    });

    for (final (mtu, longest) in [(23, 20), (185, 182), (517, 512)]) {
      test('an MTU of $mtu: frames of at most $longest bytes', () async {
        end = JoinerEnd(mtu: mtu);
        await end.connect();
        await end.link.send('host', bytes(1000));
        expect(end.written.first.length, longest);
        expect(messagesIn(end.written), [bytes(1000)]);
      });
    }

    test('each whole message of the host arrives', () async {
      await end.connect();
      await end.hostSends(bytes(50), id: 0);
      await end.hostSends(Uint8List(0), id: 1);
      expect(end.events.sublist(1), [
        'MessageReceived(host, 50 bytes)',
        'MessageReceived(host, 0 bytes)',
      ]);
      expect(end.messages, [bytes(50), Uint8List(0)]);
    });

    test('2 messages in the same moment: their frames are not '
        'mixed', () async {
      end = JoinerEnd(mtu: 23);
      await end.connect();
      await Future.wait([
        end.link.send('host', bytes(100)),
        end.link.send('host', bytes(100, 1)),
      ]);
      expect(messagesIn(end.written), [bytes(100), bytes(100, 1)]);
    });

    test('the message is the bytes of the moment of the call', () async {
      await end.connect();
      final message = bytes(30);
      final sent = end.link.send('host', message);
      message.fillRange(0, message.length, 0);
      await sent;
      expect(messagesIn(end.written), [bytes(30)]);
    });

    test('send with no connection, and to another peer: StateError', () async {
      await expectLater(end.link.send('host', bytes(5)), throwsStateError);
      await end.connect();
      await expectLater(end.link.send(hostPhone, bytes(5)), throwsStateError);
    });

    test('a second connect throws a StateError', () async {
      await end.connect();
      expect(() => end.link.connect(table), throwsStateError);
    });

    for (final step in ['discoverServices', 'requestMtu', 'subscribe']) {
      test('$step fails: the attempt and the connection end, and the next '
          'attempt follows', () async {
        await end.advertise(end.host, 'Q');
        end.port.failOnce.add(step);
        end.link.connect(table);
        await pumpEventQueue();
        expect(end.events, isEmpty);
        expect(end.port.calls.last, 'startScan');
        expect(
          end.port.calls[end.port.calls.length - 2],
          'disconnect host-phone',
        );
        expect(end.radio.connections.single.open, isFalse);
        expect(end.log, contains(contains('$step failed')));

        await end.time.elapse(BleJoinerLink.scanTime);
        expect(end.events, ['PeerConnected(host)']);
        expect(end.radio.connections.last.open, isTrue);
      });
    }

    test('the connection breaks in the last step of an attempt: no '
        'PeerConnected for it, and the next attempt follows', () async {
      await end.advertise(end.host, 'Q');
      end.port.breakIn = 'subscribe';
      end.link.connect(table);
      await pumpEventQueue();
      expect(end.events, isEmpty);
      await end.time.elapse(BleJoinerLink.scanTime);
      expect(end.events, ['PeerConnected(host)']);
    });

    test('the host is not there at the first connect: the attempts go on '
        'until it is', () async {
      end.link.connect(table);
      await end.time.elapse(const Duration(seconds: 20));
      expect(end.events, isEmpty);
      await end.advertise(end.host, 'Q');
      await end.time.elapse(const Duration(seconds: 10));
      expect(end.events, ['PeerConnected(host)']);
    });
  });

  group('E03-REQ-37 at the joiner end', () {
    test('a frame that does not fit ends the connection, with a log '
        'line', () async {
      await end.connect();
      await end.hostSends(bytes(5), id: 0);
      await end.hostSends(bytes(5), id: 2);
      await pumpEventQueue();
      expect(end.events.sublist(1), [
        'MessageReceived(host, 5 bytes)',
        'PeerDisconnected(host)',
      ]);
      expect(end.link.peers, isEmpty);
      expect(end.port.calls.last, 'disconnect host-phone');
      expect(end.log.last, contains('message 2'));
    });

    test('no message of an old connection comes after its '
        'PeerDisconnected', () async {
      await end.connect();
      // The first of 4 frames of a message.
      await end.host.notify(
        phone,
        splitIntoFrames(bytes(50), messageId: 0, maxFrameLength: 20).first,
      );
      end.radio.breakConnection(end.port);
      await end.time.elapse(BleJoinerLink.retryPause);
      await end.hostSends(bytes(8), id: 0);
      expect(end.events, [
        'PeerConnected(host)',
        'PeerDisconnected(host)',
        'PeerConnected(host)',
        'MessageReceived(host, 8 bytes)',
      ]);
    });
  });

  group('E03-REQ-33 reconnect', () {
    test('the radio breaks the connection, and the host is reachable again '
        'after 3 failed attempts: PeerDisconnected one time, attempts with a '
        'pause between them, then PeerConnected', () async {
      await end.connect();
      end.port.calls.clear();
      end.host.reachable = false;
      end.radio.breakConnection(end.port);
      await pumpEventQueue();
      expect(end.events, ['PeerConnected(host)', 'PeerDisconnected(host)']);
      expect(end.link.peers, isEmpty);
      // The pause comes first.
      expect(end.port.calls, isEmpty);

      const round = [
        // First the known device,
        'connect host-phone',
        'disconnect host-phone',
        // then a scan for the table.
        'startScan',
        'stopScan',
      ];
      await end.time.elapse(BleJoinerLink.retryPause);
      expect(end.port.calls, round.sublist(0, 3));
      await end.time.elapse(BleJoinerLink.scanTime);
      expect(end.port.calls, round);
      await end.time.elapse(BleJoinerLink.retryPause);
      await end.time.elapse(BleJoinerLink.scanTime);
      await end.time.elapse(BleJoinerLink.retryPause);
      await end.time.elapse(BleJoinerLink.scanTime);
      expect(end.port.calls, [...round, ...round, ...round]);
      expect(end.events, hasLength(2));

      end.host.reachable = true;
      await end.time.elapse(BleJoinerLink.retryPause);
      expect(end.port.calls.sublist(12), [
        'connect host-phone',
        'discoverServices',
        'requestMtu',
        'subscribe',
      ]);
      expect(end.events, [
        'PeerConnected(host)',
        'PeerDisconnected(host)',
        'PeerConnected(host)',
      ]);
      expect(end.link.peers, {'host'});

      // The new connection carries messages in both directions, and its
      // message ids start at 0.
      await end.link.send('host', bytes(9));
      expect(messagesIn(end.written), [bytes(9)]);
      await end.hostSends(bytes(4), id: 0);
      expect(end.messages, [bytes(4)]);
    });

    test('Bluetooth of the phone goes off, and the radio reports no end of '
        'the connection: PeerDisconnected with a log line, and the end '
        'connects again when Bluetooth is back', () async {
      await end.connect();
      end.port.switchBluetooth(on: false);
      await pumpEventQueue();
      expect(end.events, ['PeerConnected(host)', 'PeerDisconnected(host)']);
      expect(end.link.peers, isEmpty);
      expect(end.log.last, 'link to the host closed: Bluetooth is off');
      end.port.switchBluetooth(on: true);
      await end.time.elapse(BleJoinerLink.retryPause);
      expect(end.events, [
        'PeerConnected(host)',
        'PeerDisconnected(host)',
        'PeerConnected(host)',
      ]);
      // Off with no connection changes nothing.
      end.radio.breakConnection(end.port);
      await pumpEventQueue();
      end.port.switchBluetooth(on: false);
      await pumpEventQueue();
      expect(end.events, hasLength(4));
      await end.link.close();
      end.port.switchBluetooth(on: true);
      await pumpEventQueue();
      expect(end.events, hasLength(4));
    });

    test('one scan lasts 7 s, also when the table is found at '
        'once', () async {
      expect(BleJoinerLink.scanTime, const Duration(seconds: 7));
      await end.connect();
      end.port.calls.clear();
      end.radio.breakConnection(end.port);
      end.host.reachable = false;
      await end.time.elapse(BleJoinerLink.retryPause);
      end.host
        ..reachable = true
        ..advertiseAgain();
      await end.time.elapse(const Duration(milliseconds: 6999));
      expect(end.port.calls.last, 'startScan');
      await end.time.elapse(const Duration(milliseconds: 1));
      expect(end.port.calls.sublist(3), [
        'stopScan',
        'connect host-phone',
        'discoverServices',
        'requestMtu',
        'subscribe',
      ]);
      expect(end.events.last, 'PeerConnected(host)');
    });

    test('the phone of the host has a new address: the scan finds the table '
        'by its name', () async {
      await end.connect();
      final other = end.radio.peripheral('other-phone');
      await end.advertise(other, 'Other');
      end.radio.breakConnection(end.port);
      end.host.deviceId = 'host-new';
      await end.time.elapse(BleJoinerLink.retryPause);
      await end.time.elapse(BleJoinerLink.scanTime);
      expect(end.events.last, 'PeerConnected(host)');
      expect(end.radio.connections.last.peripheral, end.host);
      expect(end.port.calls, isNot(contains('connect other-phone')));
      expect(end.log, contains(contains('host-new')));

      // The next break tries the new address first.
      end.port.calls.clear();
      end.radio.breakConnection(end.port);
      await end.time.elapse(BleJoinerLink.retryPause);
      expect(end.port.calls.first, 'connect host-new');
      expect(end.events.last, 'PeerConnected(host)');
    });

    test('a table with no name is found by its device id only', () async {
      const nameless = (deviceId: hostPhone, name: '');
      await end.advertise(end.host, '');
      final other = end.radio.peripheral('other-phone');
      await end.advertise(other, '');
      end.link.connect(nameless);
      await pumpEventQueue();
      end.radio.breakConnection(end.port);
      end.host.deviceId = 'host-new';
      await end.time.elapse(const Duration(seconds: 30));
      expect(end.events, ['PeerConnected(host)', 'PeerDisconnected(host)']);
      expect(end.port.calls, isNot(contains('connect other-phone')));
      expect(end.port.calls, isNot(contains('connect host-new')));
    });

    test('a scan that does not start is a log line, and the next attempt '
        'follows after the pause', () async {
      await end.connect();
      end.port.calls.clear();
      end.port.failScan = true;
      end.host.reachable = false;
      end.radio.breakConnection(end.port);
      await end.time.elapse(BleJoinerLink.retryPause);
      expect(end.log.last, contains('the scan does not start'));
      expect(end.port.calls.last, 'startScan');
      end.host.reachable = true;
      await end.time.elapse(BleJoinerLink.retryPause);
      expect(end.events.last, 'PeerConnected(host)');
    });

    test('close in the pause ends the attempts: no call and no event after '
        'it', () async {
      await end.connect();
      end.radio.breakConnection(end.port);
      await pumpEventQueue();
      end.port.calls.clear();
      await end.link.close();
      expect(end.time.pending, 0);
      await end.time.elapse(const Duration(seconds: 30));
      expect(end.port.calls, isEmpty);
      expect(end.events, ['PeerConnected(host)', 'PeerDisconnected(host)']);
      expect(end.done, isTrue);
    });

    test('close in a scan ends the scan and the attempts', () async {
      await end.connect();
      end.host.reachable = false;
      end.radio.breakConnection(end.port);
      await end.time.elapse(BleJoinerLink.retryPause);
      expect(end.port.scanning, tableServiceId);
      end.port.calls.clear();
      await end.link.close();
      await pumpEventQueue();
      expect(end.port.calls, ['stopScan']);
      expect(end.port.scanning, isNull);
      expect(end.time.pending, 0);
      end.host.reachable = true;
      await end.time.elapse(const Duration(seconds: 30));
      expect(end.port.calls, ['stopScan']);
      expect(end.events, ['PeerConnected(host)', 'PeerDisconnected(host)']);
    });

    test('close while an attempt runs: the connection of the attempt ends, '
        'and no event comes', () async {
      await end.advertise(end.host, 'Q');
      end.link.connect(table);
      // The connect of the radio is on its way.
      await end.link.close();
      await pumpEventQueue();
      expect(end.events, isEmpty);
      expect(end.done, isTrue);
      expect(end.radio.connectionOf(phone), isNull);
      // The first call gives up the attempt of the radio.
      expect(end.port.calls, [
        'connect host-phone',
        'disconnect host-phone',
        'discoverServices',
        'requestMtu',
        'subscribe',
        'disconnect host-phone',
      ]);
    });
  });

  group('E03-REQ-33 break on purpose', () {
    test('dropNow ends the connection like a break of the radio, and the '
        'reconnect brings it back', () async {
      final gone = <String>[];
      end.host.disconnects.listen(gone.add);
      await end.connect();
      end.port.calls.clear();
      end.link.dropNow();
      // The table joiner learns it in the call.
      expect(end.events, ['PeerConnected(host)', 'PeerDisconnected(host)']);
      expect(end.link.peers, isEmpty);
      await pumpEventQueue();
      expect(end.port.calls, ['disconnect host-phone']);
      expect(gone, [phone]);

      await end.time.elapse(BleJoinerLink.retryPause);
      expect(end.events.last, 'PeerConnected(host)');
      expect(end.events, hasLength(3));
    });

    test('dropNow with no connection does nothing', () async {
      end.link.dropNow();
      await end.connect();
      end.radio.breakConnection(end.port);
      await pumpEventQueue();
      end.link.dropNow();
      await pumpEventQueue();
      expect(end.events, ['PeerConnected(host)', 'PeerDisconnected(host)']);
    });

    test('the end of the connection that the radio reports after a dropNow '
        'is nothing new', () async {
      await end.connect();
      end.link.dropNow();
      await end.time.elapse(BleJoinerLink.retryPause);
      expect(end.events, [
        'PeerConnected(host)',
        'PeerDisconnected(host)',
        'PeerConnected(host)',
      ]);
    });
  });

  group('E03-REQ-31 the ends of a connection', () {
    test('the close frame of the host ends the connection like a break: the '
        'joiner end ends the connection of the radio', () async {
      await end.connect();
      end.port.calls.clear();
      await end.host.notify(phone, closeFrame());
      await pumpEventQueue();
      expect(end.events, ['PeerConnected(host)', 'PeerDisconnected(host)']);
      expect(end.port.calls, ['disconnect host-phone']);
      expect(end.radio.connectionOf(phone), isNull);
      expect(end.log.last, contains('the host closed the link'));

      // Whether the end comes back is the decision of the caller: it does
      // until the caller closes it.
      await end.time.elapse(BleJoinerLink.retryPause);
      expect(end.events.last, 'PeerConnected(host)');
    });

    test('a write that the radio fails ends the connection: StateError, '
        'PeerDisconnected and a log line', () async {
      await end.connect();
      end.port.failWrites = true;
      final first = end.link.send('host', bytes(100));
      final second = end.link.send('host', bytes(5));
      await expectLater(first, throwsStateError);
      await expectLater(second, throwsStateError);
      expect(end.events, ['PeerConnected(host)', 'PeerDisconnected(host)']);
      expect(end.log, contains(contains('no write to host-phone')));
      end.port.failWrites = false;
      await end.time.elapse(BleJoinerLink.retryPause);
      expect(end.events.last, 'PeerConnected(host)');
    });

    test('disconnect: the messages that wait go out, then the connection '
        'ends and comes back', () async {
      end = JoinerEnd(mtu: 23);
      await end.connect();
      final sent = end.link.send('host', bytes(100));
      await end.link.disconnect('host');
      await sent;
      expect(messagesIn(end.radio.connections.single.written), [bytes(100)]);
      expect(end.radio.connections.single.open, isFalse);
      expect(end.link.peers, isEmpty);
      await end.time.elapse(BleJoinerLink.retryPause);
      expect(end.link.peers, {'host'});

      // Another peer id, and a peer that is not connected: nothing.
      await end.link.disconnect(hostPhone);
      expect(end.link.peers, {'host'});
    });

    test('close: the messages that wait go out, the connection and the '
        'events end; a second call does nothing', () async {
      end = JoinerEnd(mtu: 23);
      await end.connect();
      end.port.calls.clear();
      final sent = end.link.send('host', bytes(100));
      await end.link.close();
      await sent;
      await pumpEventQueue();
      expect(messagesIn(end.radio.connections.single.written), [bytes(100)]);
      expect(end.radio.connections.single.open, isFalse);
      expect(end.port.calls, ['disconnect host-phone']);
      expect(end.link.peers, isEmpty);
      // The end that closes gets no PeerDisconnected for it.
      expect(end.events, ['PeerConnected(host)']);
      expect(end.done, isTrue);

      await end.link.close();
      expect(end.port.calls, ['disconnect host-phone']);
      await expectLater(end.link.send('host', bytes(5)), throwsStateError);
      await end.time.elapse(const Duration(seconds: 30));
      expect(end.port.calls, ['disconnect host-phone']);
    });
  });
}

import 'dart:async';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:tichu_app/ble/ble_host_link.dart';
import 'package:tichu_app/ble/ble_ports.dart';
import 'package:tichu_app/ble/framing.dart';
import 'package:tichu_table/tichu_table.dart';

import 'fake_ble.dart';

const hostPhone = 'host-phone';
const timeout = Duration(seconds: 15);

Uint8List bytes(int n, [int salt = 7]) =>
    Uint8List.fromList(List.generate(n, (i) => (i * 31 + salt) & 0xff));

/// A host end on a fake radio, with what it reports.
class HostEnd {
  HostEnd() {
    port = radio.peripheral(hostPhone);
    link = BleHostLink(port, log: log.add);
  }

  final radio = FakeRadio();
  late final FakePeripheralPort port;
  late final BleHostLink link;
  final log = <String>[];

  /// The events of the link as text, and the bytes of each message.
  final events = <String>[];
  final messages = <Uint8List>[];
  bool done = false;

  void listen() => link.events.listen((event) {
    events.add('$event');
    if (event is MessageReceived) messages.add(event.message);
  }, onDone: () => done = true);

  /// A phone that is connected to the host and has subscribed.
  Future<FakeCentralPort> phone(String id, {int mtu = 23}) async {
    final phone = radio.central(id, mtu: mtu);
    await phone.connect(hostPhone, timeout: timeout);
    await phone.subscribe(hostPhone);
    return phone;
  }

  /// The frames that the host sent to the phone [id] on its connection.
  List<Uint8List> framesTo(String id) => radio.connectionOf(id)!.notified;
}

/// Writes [message] to the host as the frames of the message [id].
Future<void> write(
  FakeCentralPort phone,
  Uint8List message, {
  required int id,
  int frameLength = 20,
}) async {
  for (final frame in splitIntoFrames(
    message,
    messageId: id,
    maxFrameLength: frameLength,
  )) {
    await phone.write(hostPhone, frame);
  }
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
  late HostEnd host;

  setUp(() async {
    host = HostEnd();
    await host.link.start('Q');
  });

  tearDown(() => host.link.close());

  group('E03-REQ-31 host link', () {
    test('a central is a peer from its subscription on, and each whole '
        'message of it arrives', () async {
      host.listen();
      final phone = host.radio.central('phone-1', mtu: 23);
      await phone.connect(hostPhone, timeout: timeout);
      await pumpEventQueue();
      expect(host.events, isEmpty);
      expect(host.link.peers, isEmpty);

      await phone.subscribe(hostPhone);
      expect(host.events, ['PeerConnected(phone-1)']);
      expect(host.link.peers, {'phone-1'});

      await write(phone, bytes(50), id: 0);
      await write(phone, bytes(3, 1), id: 1);
      expect(host.events.sublist(1), [
        'MessageReceived(phone-1, 50 bytes)',
        'MessageReceived(phone-1, 3 bytes)',
      ]);
      expect(host.messages, [bytes(50), bytes(3, 1)]);
    });

    test('the peer is gone when its subscription ends', () async {
      host.listen();
      final phone = await host.phone('phone-1');
      phone.unsubscribe(hostPhone);
      await pumpEventQueue();
      expect(host.events, [
        'PeerConnected(phone-1)',
        'PeerDisconnected(phone-1)',
      ]);
      expect(host.link.peers, isEmpty);
    });

    for (final (name, unsubscribe, disconnect) in [
      ('the end of the subscription and of the connection', true, true),
      ('the end of the connection only', false, true),
      ('the end of the subscription only', true, false),
    ]) {
      test('a connection breaks and the radio reports $name: one '
          'PeerDisconnected', () async {
        host.port
          ..reportsUnsubscribe = unsubscribe
          ..reportsDisconnects = disconnect;
        host.listen();
        await host.phone('phone-1');
        final other = await host.phone('phone-2');
        host.radio.breakConnection(other);
        await pumpEventQueue();
        expect(host.events, [
          'PeerConnected(phone-1)',
          'PeerConnected(phone-2)',
          'PeerDisconnected(phone-2)',
        ]);
        expect(host.link.peers, {'phone-1'});
      });
    }

    test('a write from a central that is not subscribed is ignored with a '
        'log line', () async {
      host.listen();
      final phone = host.radio.central('phone-1', mtu: 23);
      await phone.connect(hostPhone, timeout: timeout);
      await write(phone, bytes(5), id: 0);
      expect(host.events, isEmpty);
      expect(host.log.single, contains('phone-1'));
      expect(host.log.single, contains('not subscribed'));
    });

    test('a peer that comes back has a new connection: its message ids '
        'start at 0 again', () async {
      host.listen();
      var phone = await host.phone('phone-1');
      await write(phone, bytes(5), id: 0);
      host.radio.breakConnection(phone);
      await pumpEventQueue();
      phone = await host.phone('phone-1');
      await write(phone, bytes(6), id: 0);
      expect(host.events, [
        'PeerConnected(phone-1)',
        'MessageReceived(phone-1, 5 bytes)',
        'PeerDisconnected(phone-1)',
        'PeerConnected(phone-1)',
        'MessageReceived(phone-1, 6 bytes)',
      ]);
      // The host starts at 0 again too.
      await host.link.send('phone-1', bytes(4));
      expect(messagesIn(host.framesTo('phone-1')), [bytes(4)]);
    });

    test('a subscription that the radio reports 2 times is one '
        'connection', () async {
      host.listen();
      final phone = await host.phone('phone-1');
      await write(phone, bytes(5), id: 0);
      await phone.subscribe(hostPhone);
      await write(phone, bytes(6), id: 1);
      expect(host.events, [
        'PeerConnected(phone-1)',
        'MessageReceived(phone-1, 5 bytes)',
        'MessageReceived(phone-1, 6 bytes)',
      ]);
    });

    test('the events wait for the listener', () async {
      await host.phone('phone-1');
      await pumpEventQueue();
      host.listen();
      await pumpEventQueue();
      expect(host.events, ['PeerConnected(phone-1)']);
    });
  });

  group('E03-REQ-37 broken frames at the host end', () {
    test('a frame that does not fit ends the connection of that peer, with '
        'a log line', () async {
      host.listen();
      final phone = await host.phone('phone-1');
      await host.phone('phone-2');
      await write(phone, bytes(5), id: 0);
      // The message 1 is missing.
      await write(phone, bytes(5), id: 2);
      await pumpEventQueue();
      expect(host.events, [
        'PeerConnected(phone-1)',
        'PeerConnected(phone-2)',
        'MessageReceived(phone-1, 5 bytes)',
        'PeerDisconnected(phone-1)',
      ]);
      expect(host.link.peers, {'phone-2'});
      expect(host.log.single, contains('phone-1'));
      expect(host.log.single, contains('message 2'));
      // The joiner end learns it from the close frame.
      expect(isCloseFrame(host.framesTo('phone-1').single), isTrue);
      expect(host.framesTo('phone-2'), isEmpty);
    });
  });

  group('E03-REQ-31 host send', () {
    test('2 long messages to one peer in the same moment: their frames are '
        'not mixed', () async {
      final phone = await host.phone('phone-1', mtu: 23);
      final got = <Uint8List>[];
      phone.frames(hostPhone).listen(got.add);
      await Future.wait([
        host.link.send('phone-1', bytes(100)),
        host.link.send('phone-1', bytes(100, 1)),
      ]);
      expect(got.length, 16);
      expect(got.every((frame) => frame.length <= 20), isTrue);
      expect(messagesIn(got), [bytes(100), bytes(100, 1)]);
    });

    test('a message to 2 peers in the same moment: each peer gets frames of '
        'at most its own notify length', () async {
      await host.phone('phone-1', mtu: 23);
      await host.phone('phone-2', mtu: 185);
      await Future.wait([
        host.link.send('phone-1', bytes(300)),
        host.link.send('phone-2', bytes(300)),
      ]);
      int longest(String id) => host
          .framesTo(id)
          .map((frame) => frame.length)
          .reduce((a, b) => a > b ? a : b);
      expect(longest('phone-1'), 20);
      expect(longest('phone-2'), 182);
      expect(messagesIn(host.framesTo('phone-1')), [bytes(300)]);
      expect(messagesIn(host.framesTo('phone-2')), [bytes(300)]);
    });

    test('a radio that names no notify length: frames of 20 bytes', () async {
      host.port.knowsNotifyLength = false;
      await host.phone('phone-1', mtu: 185);
      await host.link.send('phone-1', bytes(100));
      expect(host.framesTo('phone-1').map((frame) => frame.length).toSet(), {
        20,
        8,
      });
    });

    test('an MTU of 517: frames of 512 bytes', () async {
      await host.phone('phone-1', mtu: 517);
      await host.link.send('phone-1', bytes(1000));
      expect(host.framesTo('phone-1').first.length, 512);
      expect(messagesIn(host.framesTo('phone-1')), [bytes(1000)]);
    });

    test('the message is the bytes of the moment of the call', () async {
      await host.phone('phone-1');
      final message = bytes(30);
      final sent = host.link.send('phone-1', message);
      message.fillRange(0, message.length, 0);
      await sent;
      expect(messagesIn(host.framesTo('phone-1')), [bytes(30)]);
    });

    test('send to a peer that is not connected: StateError', () async {
      await expectLater(host.link.send('nobody', bytes(5)), throwsStateError);
      final phone = host.radio.central('phone-1');
      await phone.connect(hostPhone, timeout: timeout);
      // Connected and not subscribed is no peer.
      await expectLater(host.link.send('phone-1', bytes(5)), throwsStateError);
    });

    test('a send that the radio fails ends that peer: StateError, '
        'PeerDisconnected and a log line', () async {
      host.listen();
      await host.phone('phone-1');
      await host.phone('phone-2');
      host.port.failNotify = true;
      final first = host.link.send('phone-1', bytes(100));
      final second = host.link.send('phone-1', bytes(5));
      await expectLater(first, throwsStateError);
      await expectLater(second, throwsStateError);
      await pumpEventQueue();
      expect(host.events.last, 'PeerDisconnected(phone-1)');
      expect(host.link.peers, {'phone-2'});
      expect(
        host.log,
        contains(allOf(contains('phone-1'), contains('FakeBleFailure'))),
      );
    });

    test('a send that fails after disconnect: the peer was ended by the '
        'caller, so no event and one close frame', () async {
      await host.link.start('Q');
      host.listen();
      await host.phone('phone-1');
      await pumpEventQueue();
      final events = host.events.length;
      host.port.failNotify = true;
      final sent = host.link.send('phone-1', bytes(100));
      final left = host.link.disconnect('phone-1');
      await expectLater(sent, throwsStateError);
      await left;
      await pumpEventQueue();
      expect(host.events, hasLength(events));
      expect(
        host.log.where((line) => line.contains('no close frame')),
        hasLength(1),
      );
      expect(host.log.where((line) => line.contains('closed')), isEmpty);
    });

    test('the log names the frame length of a peer when it changes', () async {
      await host.phone('phone-1', mtu: 23);
      await host.link.send('phone-1', bytes(5));
      await host.link.send('phone-1', bytes(5));
      expect(host.log, ['frames of 20 bytes to phone-1']);
    });

    test('the sends that wait when the peer goes complete with a '
        'StateError', () async {
      final phone = await host.phone('phone-1');
      final hold = Completer<void>();
      host.port.holdNotify = hold.future;
      final first = host.link.send('phone-1', bytes(100));
      final second = host.link.send('phone-1', bytes(5));
      expectLater(first, throwsStateError);
      expectLater(second, throwsStateError);
      await pumpEventQueue();
      host.radio.breakConnection(phone);
      await pumpEventQueue();
      hold.complete();
      await pumpEventQueue();
      // The first frame was on its way, and no frame followed.
      expect(host.radio.connections.single.notified, hasLength(1));
    });
  });

  group('E03-REQ-31 host disconnect', () {
    test('disconnect: the peer gets the frames that wait and then the close '
        'frame; the host end counts it as gone at once', () async {
      host.listen();
      final phone = await host.phone('phone-1');
      await pumpEventQueue();
      final sent = host.link.send('phone-1', bytes(100));
      final gone = host.link.disconnect('phone-1');
      expect(host.link.peers, isEmpty);
      await expectLater(host.link.send('phone-1', bytes(5)), throwsStateError);
      await sent;
      await gone;
      final frames = host.framesTo('phone-1');
      expect(isCloseFrame(frames.last), isTrue);
      expect(messagesIn(frames.sublist(0, frames.length - 1)), [bytes(100)]);

      // The link need not report the end at this end, and it does not.
      expect(host.events, ['PeerConnected(phone-1)']);

      // What the central writes later is ignored.
      await write(phone, bytes(5), id: 0);
      expect(host.events, ['PeerConnected(phone-1)']);
      expect(host.log.last, contains('not subscribed'));
    });

    test('the end of the connection after a disconnect is nothing '
        'new', () async {
      host.listen();
      final phone = await host.phone('phone-1');
      await host.link.disconnect('phone-1');
      await phone.disconnect(hostPhone);
      await pumpEventQueue();
      expect(host.events, ['PeerConnected(phone-1)']);
    });

    test('a peer comes back while the last frames of its old connection '
        'wait, and the radio did not report the break: no old frame reaches '
        'the new connection', () async {
      host.port
        ..reportsUnsubscribe = false
        ..reportsDisconnects = false;
      final phone = await host.phone('phone-1');
      final hold = Completer<void>();
      host.port.holdNotify = hold.future;
      final sent = host.link.send('phone-1', bytes(100));
      expectLater(sent, throwsStateError);
      unawaited(host.link.disconnect('phone-1'));
      await pumpEventQueue();
      host.radio.breakConnection(phone);
      await host.phone('phone-1');
      hold.complete();
      await pumpEventQueue();
      expect(host.link.peers, {'phone-1'});
      expect(host.framesTo('phone-1'), isEmpty);
    });

    test('disconnect of a peer that is not connected does nothing', () async {
      await host.link.disconnect('nobody');
      expect(host.log, isEmpty);
    });

    test('close: every peer gets the frames that wait and the close frame, '
        'the advertising stops, and the events end', () async {
      host.listen();
      await host.phone('phone-1');
      await host.phone('phone-2');
      await pumpEventQueue();
      unawaited(host.link.send('phone-2', bytes(30)));
      expect(host.port.advertising, isNotNull);
      await host.link.close();
      expect(isCloseFrame(host.framesTo('phone-1').single), isTrue);
      final frames = host.framesTo('phone-2');
      expect(isCloseFrame(frames.last), isTrue);
      expect(messagesIn(frames.sublist(0, frames.length - 1)), [bytes(30)]);
      expect(host.port.advertising, isNull);
      expect(host.port.stops, 1);
      expect(host.link.peers, isEmpty);
      await pumpEventQueue();
      expect(host.done, isTrue);
      expect(host.events, ['PeerConnected(phone-1)', 'PeerConnected(phone-2)']);

      // A second call does nothing.
      await host.link.close();
      expect(host.port.stops, 1);
    });

    test('nothing happens at a closed end', () async {
      host.listen();
      final phone = await host.phone('phone-1');
      await host.link.close();
      await write(phone, bytes(5), id: 0);
      phone.unsubscribe(hostPhone);
      await pumpEventQueue();
      expect(host.events, ['PeerConnected(phone-1)']);
      await expectLater(host.link.send('phone-1', bytes(5)), throwsStateError);
    });
  });

  group('E03-REQ-32 advertising', () {
    test('start advertises the table service with the name of the host '
        'player', () async {
      expect(host.port.advertising, (serviceId: tableServiceId, name: 'Q'));
      expect(host.port.toHostId, toHostCharacteristicId);
      expect(host.port.toJoinerId, toJoinerCharacteristicId);
    });

    test('a failure of the advertising after the start is a log '
        'line', () async {
      host.port.failAdvertising('data too large');
      await pumpEventQueue();
      expect(host.log.single, contains('data too large'));
    });

    test('the advertised name is the longest prefix of the name with at '
        'most 8 UTF-8 bytes that cuts no character', () {
      expect(advertisedName('Q'), 'Q');
      expect(advertisedName('Maximilian'), 'Maximili');
      // "ë" and "Á" have 2 bytes each.
      expect(advertisedName('Zoë-Ánna'), 'Zoë-Án');
      expect(advertisedName(''), '');
      expect(advertisedName('12345678'), '12345678');
      // The 8th byte would cut the "é".
      expect(advertisedName('abcdefgé'), 'abcdefg');
      // 4 bytes each.
      expect(advertisedName('😀😀😀'), '😀😀');
    });

    test('a long name is cut in the advertisement', () async {
      final radio = FakeRadio();
      final port = radio.peripheral('other');
      final link = BleHostLink(port);
      await link.start('Maximilian');
      expect(port.advertising!.name, 'Maximili');
      await link.close();
    });
  });
}

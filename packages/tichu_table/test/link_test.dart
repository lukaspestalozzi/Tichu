import 'dart:async';
import 'dart:typed_data';

import 'package:test/test.dart';
import 'package:tichu_table/tichu_table.dart';

/// Lets every microtask run.
Future<void> settle() => Future<void>.delayed(Duration.zero);

/// The text of an event, for a short expectation.
String describe(LinkEvent event) => switch (event) {
  PeerConnected(:final peerId) => 'connected $peerId',
  PeerDisconnected(:final peerId) => 'disconnected $peerId',
  MessageReceived(:final peerId, :final message) => 'message $peerId $message',
};

/// One end of a link with the events that it has received.
class End {
  End(this.link) {
    link.events.listen(
      (event) => events.add(describe(event)),
      onDone: () => done = true,
    );
  }

  final Link link;
  final events = <String>[];
  bool done = false;
}

Uint8List bytes(List<int> values) => Uint8List.fromList(values);

void main() {
  group('E03-REQ-01 in-memory link', () {
    test(
      'a host end and 3 joiner ends: each side gets PeerConnected',
      () async {
        final hostLink = MemoryLink();
        final host = End(hostLink);
        final joiners = [
          for (final id in ['a', 'b', 'c']) End(hostLink.join(id)),
        ];
        // Nothing happens inside `join`.
        expect(host.events, isEmpty);
        expect(hostLink.peers, isEmpty);
        expect(joiners[0].link.peers, isEmpty);

        await settle();

        expect(host.events, ['connected a', 'connected b', 'connected c']);
        expect(hostLink.peers, {'a', 'b', 'c'});
        for (final joiner in joiners) {
          expect(joiner.events, ['connected host']);
          expect(joiner.link.peers, {'host'});
        }
      },
    );

    test('the host end has the id that the caller gives', () async {
      final hostLink = MemoryLink(hostId: 'table 7');
      final joiner = End(hostLink.join('a'));
      await settle();
      expect(joiner.events, ['connected table 7']);
      expect(joiner.link.peers, {'table 7'});
    });

    test('messages arrive whole, in the order of sending, in a later '
        'microtask', () async {
      final hostLink = MemoryLink();
      final host = End(hostLink);
      final a = End(hostLink.join('a'));
      final b = End(hostLink.join('b'));
      await settle();
      host.events.clear();
      a.events.clear();
      b.events.clear();

      final long = bytes([for (var i = 0; i < 5000; i++) i % 251]);
      unawaited(hostLink.send('a', bytes([1])));
      unawaited(hostLink.send('b', bytes([2])));
      unawaited(a.link.send('host', bytes([3])));
      unawaited(hostLink.send('a', long));
      unawaited(hostLink.send('a', bytes([])));
      unawaited(b.link.send('host', bytes([4, 5])));
      // Not inside `send`.
      expect(a.events, isEmpty);
      expect(host.events, isEmpty);

      await settle();

      expect(a.events, [
        'message host [1]',
        'message host $long',
        'message host []',
      ]);
      expect(b.events, ['message host [2]']);
      expect(host.events, ['message a [3]', 'message b [4, 5]']);
    });

    test('a message is the bytes at the time of sending', () async {
      final hostLink = MemoryLink();
      final a = End(hostLink.join('a'));
      await settle();
      a.events.clear();

      final message = bytes([1, 2, 3]);
      unawaited(hostLink.send('a', message));
      message[0] = 9;
      await settle();

      expect(a.events, ['message host [1, 2, 3]']);
    });

    test('each event comes in a microtask of its own, in the order of the '
        'calls of all ends', () async {
      final hostLink = MemoryLink();
      final order = <String>[];
      hostLink.events.listen((event) => order.add('host: ${describe(event)}'));
      final a = hostLink.join('a');
      a.events.listen((event) {
        order.add('a: ${describe(event)}');
        // An answer from inside a listener comes after everything that was
        // sent before.
        if (event case MessageReceived(:final message) when message[0] == 1) {
          unawaited(a.send('host', bytes([7])));
        }
      });
      await settle();
      order.clear();

      unawaited(hostLink.send('a', bytes([1])));
      unawaited(a.send('host', bytes([2])));
      unawaited(hostLink.send('a', bytes([3])));
      await settle();

      expect(order, [
        'a: message host [1]',
        'host: message a [2]',
        'a: message host [3]',
        'host: message a [7]',
      ]);
    });

    test('send to a peer that is not connected throws a StateError', () async {
      final hostLink = MemoryLink();
      final a = hostLink.join('a');
      // Not connected yet: the event has not arrived.
      final early = [
        hostLink.send('a', bytes([1])),
        a.send('host', bytes([1])),
      ];
      for (final send in early) {
        await expectLater(send, throwsStateError);
      }
      await settle();
      await expectLater(hostLink.send('b', bytes([1])), throwsStateError);
      await expectLater(a.send('a', bytes([1])), throwsStateError);
      await hostLink.send('a', bytes([1]));
    });

    test('a joiner end that closes gives PeerDisconnected on the host '
        'side', () async {
      final hostLink = MemoryLink();
      final host = End(hostLink);
      final a = End(hostLink.join('a'));
      final b = End(hostLink.join('b'));
      await settle();
      host.events.clear();

      unawaited(a.link.send('host', bytes([1])));
      await a.link.close();
      await settle();

      // What was sent before the close still arrives.
      expect(host.events, ['message a [1]', 'disconnected a']);
      expect(hostLink.peers, {'b'});
      expect(a.done, isTrue);
      expect(a.link.peers, isEmpty);
      await expectLater(a.link.send('host', bytes([1])), throwsStateError);
      await expectLater(hostLink.send('a', bytes([1])), throwsStateError);
      // The other joiner is still there.
      await hostLink.send('b', bytes([2]));
      await settle();
      expect(b.events, ['connected host', 'message host [2]']);
      // A second close does nothing.
      await a.link.close();
    });

    test('a host end that closes gives PeerDisconnected on each joiner '
        'side', () async {
      final hostLink = MemoryLink();
      final host = End(hostLink);
      final a = End(hostLink.join('a'));
      final b = End(hostLink.join('b'));
      await settle();

      await hostLink.close();
      await settle();

      expect(a.events, ['connected host', 'disconnected host']);
      expect(b.events, ['connected host', 'disconnected host']);
      expect(a.link.peers, isEmpty);
      expect(host.done, isTrue);
      expect(hostLink.peers, isEmpty);
      expect(() => hostLink.join('c'), throwsStateError);
    });

    test('disconnect ends the link to one peer: the other side gets '
        'PeerDisconnected after the messages that were sent before', () async {
      final hostLink = MemoryLink();
      final host = End(hostLink);
      final a = End(hostLink.join('a'));
      final b = End(hostLink.join('b'));
      await settle();
      host.events.clear();
      a.events.clear();

      unawaited(hostLink.send('a', bytes([1])));
      // On its way to the host when the host ends the link: dropped.
      unawaited(a.link.send('host', bytes([8])));
      unawaited(hostLink.disconnect('a'));
      expect(hostLink.peers, {'b'});
      // The joiner does not know yet; its message is lost.
      expect(a.link.peers, {'host'});
      final lost = a.link.send('host', bytes([9]));
      await settle();
      await lost;

      expect(a.events, ['message host [1]', 'disconnected host']);
      expect(a.link.peers, isEmpty);
      // The side that ends the link gets no event for it.
      expect(host.events, isEmpty);
      expect(b.events, ['connected host']);
      // A peer that is not connected: nothing happens.
      await hostLink.disconnect('a');
      await hostLink.disconnect('nobody');
    });

    test('a joiner can disconnect from the host', () async {
      final hostLink = MemoryLink();
      final host = End(hostLink);
      final a = End(hostLink.join('a'));
      await settle();

      await a.link.disconnect('host');
      await settle();

      expect(host.events, ['connected a', 'disconnected a']);
      expect(a.events, ['connected host']);
      expect(a.done, isFalse);
    });

    test('a peer id can join again after its link ended, and no message '
        'of the old end arrives', () async {
      final hostLink = MemoryLink();
      final host = End(hostLink);
      final old = End(hostLink.join('a'));
      await settle();
      expect(() => hostLink.join('a'), throwsStateError);

      unawaited(old.link.send('host', bytes([1])));
      await hostLink.disconnect('a');
      final next = End(hostLink.join('a'));
      await settle();
      await next.link.send('host', bytes([2]));
      await settle();

      expect(host.events, ['connected a', 'connected a', 'message a [2]']);
      expect(old.events, ['connected host', 'disconnected host']);
      expect(next.events, ['connected host']);
    });

    test('a join with the id of the host throws', () {
      expect(() => MemoryLink().join('host'), throwsArgumentError);
    });

    test(
      'onIdle is called when the last waiting event was delivered',
      () async {
        var idle = 0;
        final hostLink = MemoryLink(onIdle: () => idle++);
        final host = End(hostLink);
        final a = End(hostLink.join('a'));
        expect(hostLink.isIdle, isFalse);
        await settle();
        // The 2 events of the join are one burst.
        expect(idle, 1);
        expect(hostLink.isIdle, isTrue);

        unawaited(hostLink.send('a', bytes([1])));
        unawaited(a.link.send('host', bytes([2])));
        expect(hostLink.isIdle, isFalse);
        await settle();
        expect(idle, 2);
        expect(host.events.last, 'message a [2]');
      },
    );
  });

  group('in-memory link: break and restore', () {
    test('drop: both ends get PeerDisconnected, and the messages that wait '
        'on that connection are lost', () async {
      final hostLink = MemoryLink();
      final host = End(hostLink);
      final a = End(hostLink.join('a'));
      final b = End(hostLink.join('b'));
      await settle();
      host.events.clear();
      a.events.clear();
      b.events.clear();

      unawaited(hostLink.send('a', bytes([1])));
      unawaited(a.link.send('host', bytes([2])));
      unawaited(hostLink.send('b', bytes([3])));
      hostLink.drop('a');
      // No end knows yet: a message of this moment is lost too.
      expect(hostLink.peers, {'a', 'b'});
      expect(a.link.peers, {'host'});
      unawaited(a.link.send('host', bytes([4])));
      unawaited(hostLink.send('a', bytes([5])));
      await settle();

      expect(host.events, ['disconnected a']);
      expect(a.events, ['disconnected host']);
      expect(b.events, ['message host [3]']);
      expect(hostLink.peers, {'b'});
      expect(a.link.peers, isEmpty);
      // The end of the joiner is not closed.
      expect(a.done, isFalse);
      await expectLater(hostLink.send('a', bytes([6])), throwsStateError);
      await expectLater(a.link.send('host', bytes([7])), throwsStateError);
    });

    test('reconnect: the same joiner end and the host get PeerConnected '
        'again, and messages flow', () async {
      final hostLink = MemoryLink();
      final host = End(hostLink);
      final a = End(hostLink.join('a'));
      await settle();
      hostLink.drop('a');
      await settle();
      host.events.clear();
      a.events.clear();

      hostLink.reconnect('a');
      expect(hostLink.peers, isEmpty);
      await settle();

      expect(host.events, ['connected a']);
      expect(a.events, ['connected host']);
      expect(hostLink.peers, {'a'});
      expect(a.link.peers, {'host'});
      unawaited(hostLink.send('a', bytes([1])));
      unawaited(a.link.send('host', bytes([2])));
      await settle();
      expect(host.events.last, 'message a [2]');
      expect(a.events.last, 'message host [1]');

      // A second break of the same joiner.
      hostLink.drop('a');
      await settle();
      hostLink.reconnect('a');
      await settle();
      expect(host.events.sublist(2), ['disconnected a', 'connected a']);
      expect(a.events.sublist(2), ['disconnected host', 'connected host']);
    });

    test('drop and reconnect in the same moment: each end gets the 2 '
        'events in order, and no message of the old connection '
        'arrives', () async {
      final hostLink = MemoryLink();
      final host = End(hostLink);
      final a = End(hostLink.join('a'));
      await settle();
      host.events.clear();
      a.events.clear();

      unawaited(a.link.send('host', bytes([1])));
      hostLink
        ..drop('a')
        ..reconnect('a');
      // Still on the old connection.
      unawaited(hostLink.send('a', bytes([2])));
      await settle();
      unawaited(a.link.send('host', bytes([3])));
      await settle();

      expect(host.events, ['disconnected a', 'connected a', 'message a [3]']);
      expect(a.events, ['disconnected host', 'connected host']);
    });

    test('a joiner that the host disconnected can connect again', () async {
      final hostLink = MemoryLink();
      final host = End(hostLink);
      final a = End(hostLink.join('a'));
      await settle();
      await hostLink.disconnect('a');
      await settle();

      hostLink.reconnect('a');
      await settle();

      expect(host.events, ['connected a', 'connected a']);
      expect(a.events, [
        'connected host',
        'disconnected host',
        'connected host',
      ]);
    });

    test('drop of a peer that is not connected, and reconnect of a peer '
        'that is connected, unknown or closed: StateError', () async {
      final hostLink = MemoryLink();
      End(hostLink);
      final a = End(hostLink.join('a'));
      final b = End(hostLink.join('b'));
      await settle();

      expect(() => hostLink.drop('nobody'), throwsStateError);
      expect(() => hostLink.reconnect('nobody'), throwsStateError);
      expect(() => hostLink.reconnect('a'), throwsStateError);
      hostLink.drop('a');
      expect(() => hostLink.drop('a'), throwsStateError);
      await settle();
      expect(() => hostLink.drop('a'), throwsStateError);

      // The joiner closed its end: nothing is there to connect.
      await b.link.close();
      await settle();
      expect(() => hostLink.drop('b'), throwsStateError);
      expect(() => hostLink.reconnect('b'), throwsStateError);

      await hostLink.close();
      expect(() => hostLink.reconnect('a'), throwsStateError);
      await settle();
      expect(a.events, ['connected host', 'disconnected host']);
    });
  });
}

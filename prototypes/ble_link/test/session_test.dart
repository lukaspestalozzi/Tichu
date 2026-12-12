import 'dart:async';
import 'dart:typed_data';

import 'package:ble_link/link.dart';
import 'package:ble_link/session.dart';
import 'package:flutter_test/flutter_test.dart';

/// Two ends joined in memory. What one end sends, the other end receives.
class FakeLink implements Link {
  final String id;
  late FakeLink other;
  final _events = StreamController<LinkEvent>.broadcast();
  bool connected = false;

  FakeLink(this.id);

  static (FakeLink, FakeLink) pair() {
    final a = FakeLink('a'), b = FakeLink('b');
    a.other = b;
    b.other = a;
    return (a, b);
  }

  void connect() {
    connected = other.connected = true;
    _events.add(PeerConnected(other.id));
    other._events.add(PeerConnected(id));
  }

  @override
  Stream<LinkEvent> get events => _events.stream;

  @override
  Set<String> get peers => connected ? {other.id} : {};

  @override
  Future<void> send(String peerId, Uint8List message) async {
    if (!connected) throw StateError('not connected');
    other._events.add(MessageReceived(id, message));
  }
}

void main() {
  test('two sessions learn each other\'s name and echo 4 kB', () async {
    final (hostLink, joinerLink) = FakeLink.pair();
    final host = Session(hostLink, name: 'host', log: (_) {});
    final joiner = Session(joinerLink, name: 'joiner', log: (_) {});

    hostLink.connect();
    await pumpEventQueue();

    expect(host.peerNames.value, {'b': 'joiner'});
    expect(joiner.peerNames.value, {'a': 'host'});

    await host.echo('b', size: 4096);
    await joiner.echo('a', size: 4096);
  });
}

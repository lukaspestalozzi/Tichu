import 'dart:async';
import 'dart:convert';
import 'dart:math';

import 'package:flutter/foundation.dart';

import 'link.dart';

/// Message layout: type (1 byte), sequence number (4 bytes), body.
enum MessageType { hello, echoRequest, echoResponse }

const _headerLength = 5;

Uint8List encodeMessage(MessageType type, int sequence, Uint8List body) {
  final message = Uint8List(_headerLength + body.length);
  ByteData.sublistView(message)
    ..setUint8(0, type.index)
    ..setUint32(1, sequence);
  message.setRange(_headerLength, message.length, body);
  return message;
}

class SoakResult {
  int sent = 0;
  int answered = 0;
  int failed = 0;
  Duration longestRoundTrip = Duration.zero;

  @override
  String toString() =>
      'sent $sent, answered $answered, failed $failed, '
      'longest round trip ${longestRoundTrip.inMilliseconds} ms';
}

/// What both roles do on top of a [Link]: say hello, answer echo requests and
/// run the echo tests of the prototype.
class Session {
  final Link link;
  final String name;
  final Log log;

  /// Display names of the connected peers, by peer id.
  final ValueNotifier<Map<String, String>> peerNames = ValueNotifier({});

  final _random = Random();
  final _pendingEchoes = <int, Completer<Uint8List>>{};
  late final StreamSubscription<LinkEvent> _subscription;
  int _sequence = 0;
  Timer? _soakTimer;

  Session(this.link, {required this.name, required this.log}) {
    _subscription = link.events.listen(_onEvent);
  }

  void _onEvent(LinkEvent event) {
    switch (event) {
      case PeerConnected():
        peerNames.value = {...peerNames.value, event.peerId: '?'};
        _send(event.peerId, MessageType.hello, 0, utf8.encode(name));
      case PeerDisconnected():
        peerNames.value = {...peerNames.value}..remove(event.peerId);
      case MessageReceived():
        _onMessage(event.peerId, event.message);
    }
  }

  void _onMessage(String peerId, Uint8List message) {
    if (message.length < _headerLength || message[0] >= MessageType.values.length) {
      log('Bad message of ${message.length} bytes from $peerId');
      return;
    }
    final type = MessageType.values[message[0]];
    final sequence = ByteData.sublistView(message).getUint32(1);
    final body = Uint8List.sublistView(message, _headerLength);
    switch (type) {
      case MessageType.hello:
        final peerName = utf8.decode(body, allowMalformed: true);
        peerNames.value = {...peerNames.value, peerId: peerName};
        log('Hello from $peerName');
      case MessageType.echoRequest:
        _send(peerId, MessageType.echoResponse, sequence, body);
      case MessageType.echoResponse:
        _pendingEchoes.remove(sequence)?.complete(body);
    }
  }

  void _send(String peerId, MessageType type, int sequence, Uint8List body) {
    link.send(peerId, encodeMessage(type, sequence, body)).catchError((Object e) {
      log('Send of ${type.name} to ${_nameOf(peerId)} failed: $e');
    });
  }

  String _nameOf(String peerId) => peerNames.value[peerId] ?? peerId;

  /// Sends [size] random bytes to the peer and waits until the same bytes come
  /// back. Returns the round-trip time.
  Future<Duration> echo(
    String peerId, {
    required int size,
    Duration timeout = const Duration(seconds: 30),
  }) async {
    final body = Uint8List.fromList(
      List.generate(size, (_) => _random.nextInt(256)),
    );
    final sequence = ++_sequence;
    final answer = Completer<Uint8List>();
    _pendingEchoes[sequence] = answer;
    final watch = Stopwatch()..start();
    try {
      await link.send(peerId, encodeMessage(MessageType.echoRequest, sequence, body));
      final echoed = await answer.future.timeout(timeout);
      if (!listEquals(echoed, body)) {
        throw StateError('echo of $size bytes came back changed');
      }
      return watch.elapsed;
    } finally {
      _pendingEchoes.remove(sequence);
    }
  }

  /// Runs [echo] once against every peer and logs each result.
  Future<void> echoAll({required int size}) async {
    if (link.peers.isEmpty) log('No peer connected');
    for (final peerId in link.peers.toList()) {
      try {
        final time = await echo(peerId, size: size);
        log('Echo of $size bytes with ${_nameOf(peerId)}: OK in ${time.inMilliseconds} ms');
      } catch (e) {
        log('Echo of $size bytes with ${_nameOf(peerId)}: FAILED ($e)');
      }
    }
  }

  bool get soakRunning => _soakTimer != null;

  /// Sends a small echo to every peer each [interval] until [duration] is over.
  /// A tick with no peer counts as one failure, because the table was empty.
  void startSoak({
    Duration interval = const Duration(seconds: 10),
    Duration duration = const Duration(minutes: 60),
    VoidCallback? onDone,
  }) {
    _cancelSoak();
    final result = SoakResult();
    final watch = Stopwatch()..start();
    log('Soak test started: one echo every ${interval.inSeconds} s for ${duration.inMinutes} min');
    _soakTimer = Timer.periodic(interval, (timer) async {
      if (watch.elapsed >= duration) {
        _cancelSoak();
        log('Soak test finished: $result');
        onDone?.call();
        return;
      }
      final peers = link.peers.toList();
      if (peers.isEmpty) {
        result.sent++;
        result.failed++;
        log('Soak ${_minutes(watch)}: no peer connected ($result)');
        return;
      }
      for (final peerId in peers) {
        result.sent++;
        try {
          final time = await echo(peerId, size: 32, timeout: interval);
          result.answered++;
          if (time > result.longestRoundTrip) result.longestRoundTrip = time;
        } catch (e) {
          result.failed++;
          log('Soak ${_minutes(watch)}: echo with ${_nameOf(peerId)} FAILED ($e)');
        }
      }
      if (result.sent % 30 < peers.length) {
        log('Soak ${_minutes(watch)}: $result');
      }
    });
  }

  void stopSoak() {
    if (_soakTimer != null) log('Soak test stopped by hand');
    _cancelSoak();
  }

  void _cancelSoak() {
    _soakTimer?.cancel();
    _soakTimer = null;
  }

  String _minutes(Stopwatch watch) => 'minute ${watch.elapsed.inMinutes}';

  Future<void> dispose() async {
    _cancelSoak();
    await _subscription.cancel();
  }
}

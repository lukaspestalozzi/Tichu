import 'dart:async';
import 'dart:typed_data';

import 'package:tichu_table/tichu_table.dart';

/// A [Link] around a [Link] that measures the table snapshots of the link
/// test (E03-REQ-36). Both ends of a table of the link test use it, between
/// the table and the Bluetooth link.
///
/// The end that receives a table snapshot writes a log line with its state
/// version and its size, and it sends a receipt back: a message that is no
/// table message. The end that sent the snapshot takes the receipt out of
/// the events, so the table never sees one, and writes one log line for
/// each snapshot: its state version, its size and, for each peer, the time
/// from the send to the receipt. That time holds the way of the snapshot
/// and the way back of the receipt.
///
/// Every other message and event passes as it is.
final class MeasuringLink implements Link {
  /// Measures on [link]. The times come from [clock] and the lines go to
  /// [log]. The link calls [onSnapshot] with the state version of each
  /// table snapshot that arrives, after the listener of [events] has it.
  MeasuringLink(
    this._link, {
    required this._clock,
    required this._log,
    this._onSnapshot,
  }) {
    _link.events.listen(_onEvent, onDone: _events.close);
  }

  /// The first byte of a receipt. A table message is JSON text, which does
  /// not start with this byte.
  static const int _receiptMark = 0;

  /// The mark and the state version in 4 bytes, highest first.
  static const int _receiptLength = 5;

  final Link _link;
  final DateTime Function() _clock;
  final void Function(String line) _log;
  final void Function(int stateVersion)? _onSnapshot;

  final StreamController<LinkEvent> _events = StreamController(sync: true);

  /// The snapshots with a peer that has not sent its receipt, by state
  /// version.
  final Map<int, _SentSnapshot> _sent = {};

  int _sentCount = 0;
  int _receivedCount = 0;
  int _largest = 0;
  Duration? _longestDelay;

  @override
  Stream<LinkEvent> get events => _events.stream;

  @override
  Set<String> get peers => _link.peers;

  /// One line about all snapshots of this end so far: how many, the size
  /// of the largest one and, at the sending end, the longest time to a
  /// receipt. Null before the first snapshot.
  String? get summary {
    if (_sentCount > 0) {
      final delay = _longestDelay;
      return 'snapshots sent: $_sentCount, largest $_largest B, '
          '${delay == null ? 'no receipt' : 'longest delay '
                    '${delay.inMilliseconds} ms'}';
    }
    if (_receivedCount > 0) {
      return 'snapshots received: $_receivedCount, largest $_largest B';
    }
    return null;
  }

  @override
  Future<void> send(String peerId, Uint8List message) async {
    final version = _snapshotVersion(message);
    if (version == null) return _link.send(peerId, message);
    var sent = _sent[version];
    if (sent == null) {
      sent = _sent[version] = _SentSnapshot(message.length);
      _sentCount++;
      if (message.length > _largest) _largest = message.length;
    }
    // The receipt can come before the send completes.
    sent.waiting[peerId] = _clock();
    try {
      await _link.send(peerId, message);
    } on StateError {
      _settle(version, peerId, 'gone');
      rethrow;
    }
  }

  @override
  Future<void> disconnect(String peerId) {
    // The link need not report this end of the connection.
    _gone(peerId);
    return _link.disconnect(peerId);
  }

  @override
  Future<void> close() => _link.close();

  void _onEvent(LinkEvent event) {
    switch (event) {
      case PeerConnected():
        _events.add(event);
      case PeerDisconnected(:final peerId):
        _gone(peerId);
        _events.add(event);
      case MessageReceived(:final peerId, :final message):
        if (message.length == _receiptLength && message[0] == _receiptMark) {
          _onReceipt(peerId, ByteData.sublistView(message).getUint32(1));
          return;
        }
        final version = _snapshotVersion(message);
        if (version == null) {
          _events.add(event);
          return;
        }
        _receivedCount++;
        if (message.length > _largest) _largest = message.length;
        _log('snapshot $version received: ${message.length} B');
        final receipt = ByteData(_receiptLength)
          ..setUint8(0, _receiptMark)
          ..setUint32(1, version);
        // A link that broke in this moment is no bug.
        unawaited(
          _link
              .send(peerId, receipt.buffer.asUint8List())
              .catchError(
                (Object error) =>
                    _log('no receipt for snapshot $version: $error'),
                test: (error) => error is StateError,
              ),
        );
        _events.add(event);
        _onSnapshot?.call(version);
    }
  }

  void _onReceipt(String peerId, int version) {
    final since = _sent[version]?.waiting[peerId];
    // A receipt for a snapshot that does not wait for it says nothing.
    if (since == null) return;
    final delay = _clock().difference(since);
    final longest = _longestDelay;
    if (longest == null || delay > longest) _longestDelay = delay;
    _settle(version, peerId, 'after ${delay.inMilliseconds} ms');
  }

  /// No receipt of [peerId] comes any more.
  void _gone(String peerId) {
    for (final version in _sent.keys.toList()) {
      _settle(version, peerId, 'gone');
    }
  }

  /// Notes how the snapshot [version] ended for [peerId], and writes the
  /// line of the snapshot when no peer is left.
  void _settle(int version, String peerId, String how) {
    final sent = _sent[version];
    if (sent == null || sent.waiting.remove(peerId) == null) return;
    sent.results.add('$peerId $how');
    if (sent.waiting.isNotEmpty) return;
    _sent.remove(version);
    _log('snapshot $version: ${sent.bytes} B, ${sent.results.join(', ')}');
  }

  /// The state version of the table snapshot in [message], or null when
  /// the message is something else.
  static int? _snapshotVersion(Uint8List message) {
    try {
      final decoded = TableMessage.fromBytes(message);
      return decoded is SnapshotMessage ? decoded.snapshot.stateVersion : null;
    } on FormatException {
      return null;
    }
  }
}

/// A table snapshot that this end sent.
final class _SentSnapshot {
  _SentSnapshot(this.bytes);

  /// The size of the message.
  final int bytes;

  /// When the snapshot went to each peer that has not answered.
  final Map<String, DateTime> waiting = {};

  /// How it ended for the other peers, in the order of the endings.
  final List<String> results = [];
}

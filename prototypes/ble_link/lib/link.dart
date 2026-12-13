import 'dart:typed_data';

/// One end of the phone-to-phone link. The session and the tests talk to this
/// interface only, so they do not know whether BLE or a fake carries the bytes.
abstract class Link {
  Stream<LinkEvent> get events;

  /// Ids of the peers that are connected now.
  Set<String> get peers;

  /// Sends one whole message to one peer. Throws when the link cannot send it.
  Future<void> send(String peerId, Uint8List message);
}

sealed class LinkEvent {
  final String peerId;
  const LinkEvent(this.peerId);
}

class PeerConnected extends LinkEvent {
  const PeerConnected(super.peerId);
}

class PeerDisconnected extends LinkEvent {
  const PeerDisconnected(super.peerId);
}

class MessageReceived extends LinkEvent {
  final Uint8List message;
  const MessageReceived(super.peerId, this.message);
}

typedef Log = void Function(String line);

/// The GATT service of the prototype. The joiner writes to [toHostCharacteristic];
/// the host notifies on [toJoinerCharacteristic].
const serviceUuid = 'c6af1624-d8b2-4e12-aea0-806ab4785f99';
const toHostCharacteristic = '9c79bb1f-1c19-4b6c-91f6-a899f4231a63';
const toJoinerCharacteristic = 'ef8082e3-345b-410d-a663-a8297c45725e';

/// The smallest value a BLE packet carries (ATT MTU 23 minus 3 bytes).
const minimumPacketLength = 20;

/// Runs tasks one after the other. The frames of two messages to the same peer
/// must not mix, so each peer gets one queue for its sends.
class SerialQueue {
  Future<void> _tail = Future.value();

  Future<void> run(Future<void> Function() task) {
    final result = _tail.then((_) => task());
    _tail = result.catchError((Object _) {});
    return result;
  }
}

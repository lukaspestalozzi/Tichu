import 'dart:typed_data';

/// A Bluetooth packet carries as little as 20 bytes, so a message travels
/// as frames (E03-REQ-37).
///
/// Frame layout: message id (2 bytes), frame index (2), frame count (2),
/// payload. The numbers are big-endian. The first message of a connection
/// has the id 0, and each next one has the id that is 1 higher; after
/// 65,535 comes 0.
const int frameHeaderLength = 6;

/// The smallest frame length of a connection: an ATT MTU of 23 bytes minus
/// the 3 bytes of the ATT header.
const int smallestFrameLength = 20;

/// The largest frame length: a GATT attribute value has 512 bytes at most,
/// whatever the MTU is.
const int largestFrameLength = 512;

/// The most bytes of one message. A table snapshot has a few kB.
const int maxMessageLength = 64 * 1024;

/// The frame length of a connection whose radio carries [packetLength]
/// bytes in one packet: that length, and not less than
/// [smallestFrameLength] nor more than [largestFrameLength]. Null stands
/// for a radio that names no length.
int frameLengthFor(int? packetLength) => (packetLength ?? smallestFrameLength)
    .clamp(smallestFrameLength, largestFrameLength);

/// The frames of [message] in the order of sending, each with at most
/// [maxFrameLength] bytes. A message with no bytes is one frame with no
/// payload.
///
/// Throws an [ArgumentError] when [maxFrameLength] leaves no payload, when
/// the message has more than [maxMessageLength] bytes, and when it needs
/// more than 65,535 frames.
List<Uint8List> splitIntoFrames(
  Uint8List message, {
  required int messageId,
  required int maxFrameLength,
}) {
  final payloadLength = maxFrameLength - frameHeaderLength;
  if (payloadLength < 1) {
    throw ArgumentError.value(
      maxFrameLength,
      'maxFrameLength',
      'leaves no payload',
    );
  }
  if (message.length > maxMessageLength) {
    throw ArgumentError.value(
      message.length,
      'message',
      'has more than $maxMessageLength bytes',
    );
  }
  final count = message.isEmpty ? 1 : (message.length / payloadLength).ceil();
  if (count > 0xffff) {
    throw ArgumentError.value(
      message.length,
      'message',
      'needs $count frames of $maxFrameLength bytes',
    );
  }
  return [
    for (var index = 0; index < count; index++)
      _frame(
        messageId,
        index,
        count,
        Uint8List.sublistView(
          message,
          index * payloadLength,
          (index * payloadLength + payloadLength).clamp(0, message.length),
        ),
      ),
  ];
}

/// The frame that says "the sender closes this connection". Its frame
/// count is 0, which no frame of a message has. The host end sends it: a
/// peripheral cannot end the connection of a central on every platform.
Uint8List closeFrame() => _frame(0, 0, 0, Uint8List(0));

/// True when [frame] is the [closeFrame].
bool isCloseFrame(Uint8List frame) =>
    frame.length >= frameHeaderLength &&
    ByteData.sublistView(frame).getUint16(4) == 0;

Uint8List _frame(int messageId, int index, int count, Uint8List payload) {
  final frame = Uint8List(frameHeaderLength + payload.length);
  ByteData.sublistView(frame)
    ..setUint16(0, messageId & 0xffff)
    ..setUint16(2, index)
    ..setUint16(4, count);
  frame.setRange(frameHeaderLength, frame.length, payload);
  return frame;
}

/// What a [Reassembler] says to one frame.
sealed class FrameResult {
  const FrameResult();
}

/// The frame is taken, and its message is not whole yet.
final class FrameTaken extends FrameResult {
  const FrameTaken();
}

/// The frame was the last one of [message].
final class WholeMessage extends FrameResult {
  const WholeMessage(this.message);

  /// The bytes that the sender gave.
  final Uint8List message;
}

/// The frame does not fit: a frame or a message is missing, came 2 times,
/// is cut, or the message is longer than [maxMessageLength]. The stream of the peer is broken, and no later frame gives a
/// message. The transport ends the connection; [reason] is for its log.
final class BrokenStream extends FrameResult {
  const BrokenStream(this.reason);

  final String reason;
}

/// Rebuilds the messages of one connection from its frames.
///
/// The frames of a connection arrive in the order of sending. A frame that
/// breaks the order breaks the stream: the reassembler never drops a
/// message silently, because a joiner would then miss a table snapshot that
/// nothing sends again.
final class Reassembler {
  /// The id of the next message.
  int _messageId = 0;

  /// The index of the next frame of the message, and its frame count. The
  /// count is 0 between 2 messages.
  int _index = 0;
  int _count = 0;

  final BytesBuilder _payloads = BytesBuilder(copy: true);
  String? _broken;

  /// Takes the next frame of the connection.
  FrameResult add(Uint8List frame) {
    if (_broken case final reason?) return BrokenStream(reason);
    if (frame.length < frameHeaderLength) {
      return _break('a frame of ${frame.length} bytes has no header');
    }
    final header = ByteData.sublistView(frame);
    final messageId = header.getUint16(0);
    final index = header.getUint16(2);
    final count = header.getUint16(4);
    if (messageId != _messageId || index != _index) {
      return _break(
        'frame $index of message $messageId, expected frame $_index of '
        'message $_messageId',
      );
    }
    if (index >= count || (index > 0 && count != _count)) {
      return _break(
        'frame $index of message $messageId names $count frames'
        '${index > 0 ? ', the message has $_count' : ''}',
      );
    }
    // The frames come from outside: a peer must not fill the memory.
    if (_payloads.length + frame.length - frameHeaderLength >
        maxMessageLength) {
      return _break('message $messageId has more than $maxMessageLength bytes');
    }
    _payloads.add(Uint8List.sublistView(frame, frameHeaderLength));
    _count = count;
    _index++;
    if (_index < count) return const FrameTaken();
    _messageId = (_messageId + 1) & 0xffff;
    _index = 0;
    _count = 0;
    return WholeMessage(_payloads.takeBytes());
  }

  BrokenStream _break(String reason) {
    _broken = reason;
    _payloads.clear();
    return BrokenStream(reason);
  }
}

import 'dart:typed_data';

/// A BLE packet carries as little as 20 bytes, so a message travels as frames.
/// Frame layout: message id (2 bytes), frame index (2), frame count (2), payload.
const frameHeaderLength = 6;

List<Uint8List> splitIntoFrames(
  Uint8List message, {
  required int messageId,
  required int maxFrameLength,
}) {
  final payloadLength = maxFrameLength - frameHeaderLength;
  if (payloadLength < 1) {
    throw ArgumentError('maxFrameLength $maxFrameLength leaves no payload');
  }
  final count = message.isEmpty ? 1 : (message.length / payloadLength).ceil();
  if (count > 0xffff) {
    throw ArgumentError('message of ${message.length} bytes needs $count frames');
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

Uint8List _frame(int messageId, int index, int count, Uint8List payload) {
  final frame = Uint8List(frameHeaderLength + payload.length);
  ByteData.sublistView(frame)
    ..setUint16(0, messageId & 0xffff)
    ..setUint16(2, index)
    ..setUint16(4, count);
  frame.setRange(frameHeaderLength, frame.length, payload);
  return frame;
}

/// Rebuilds messages from the frames of one peer. Frames of one message arrive
/// in order on a BLE link; a frame that breaks the order drops the message.
class Reassembler {
  int? _messageId;
  int _nextIndex = 0;
  final _payloads = BytesBuilder(copy: false);

  /// Number of messages dropped because a frame was missing or out of order.
  int dropped = 0;

  /// Returns the complete message when [frame] is its last frame.
  Uint8List? add(Uint8List frame) {
    if (frame.length < frameHeaderLength) {
      dropped++;
      return null;
    }
    final header = ByteData.sublistView(frame);
    final messageId = header.getUint16(0);
    final index = header.getUint16(2);
    final count = header.getUint16(4);

    if (index == 0) {
      if (_messageId != null) dropped++;
      _messageId = messageId;
      _nextIndex = 0;
      _payloads.clear();
    }
    if (messageId != _messageId || index != _nextIndex) {
      if (_messageId != null) dropped++;
      _messageId = null;
      _payloads.clear();
      return null;
    }
    _payloads.add(Uint8List.sublistView(frame, frameHeaderLength));
    _nextIndex++;
    if (_nextIndex < count) return null;

    _messageId = null;
    return _payloads.takeBytes();
  }
}

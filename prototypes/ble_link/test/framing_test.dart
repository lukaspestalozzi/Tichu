import 'dart:typed_data';

import 'package:ble_link/framing.dart';
import 'package:flutter_test/flutter_test.dart';

Uint8List bytes(int n) =>
    Uint8List.fromList(List.generate(n, (i) => (i * 31 + 7) & 0xff));

void main() {
  test('a 4 kB message survives the smallest BLE packet size', () {
    final message = bytes(4096);
    final frames = splitIntoFrames(message, messageId: 1, maxFrameLength: 20);

    expect(frames.every((f) => f.length <= 20), isTrue);

    final reassembler = Reassembler();
    Uint8List? result;
    for (final frame in frames) {
      result = reassembler.add(frame) ?? result;
    }
    expect(result, equals(message));
  });

  test('a lost frame drops its message and the next message still arrives', () {
    final first = splitIntoFrames(bytes(100), messageId: 1, maxFrameLength: 20);
    final second = splitIntoFrames(bytes(50), messageId: 2, maxFrameLength: 20);
    first.removeAt(2);

    final reassembler = Reassembler();
    final results = [
      for (final frame in [...first, ...second]) reassembler.add(frame),
    ].nonNulls.toList();

    expect(results, [bytes(50)]);
    expect(reassembler.dropped, 1);
  });
}

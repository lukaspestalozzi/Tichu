import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:tichu_app/ble/framing.dart';

Uint8List bytes(int n, [int salt = 7]) =>
    Uint8List.fromList(List.generate(n, (i) => (i * 31 + salt) & 0xff));

/// Feeds [frames] to [reassembler] and returns the whole messages. Fails on
/// a broken stream.
List<Uint8List> feed(Reassembler reassembler, Iterable<Uint8List> frames) {
  final messages = <Uint8List>[];
  for (final frame in frames) {
    switch (reassembler.add(frame)) {
      case FrameTaken():
        break;
      case WholeMessage(:final message):
        messages.add(message);
      case BrokenStream(:final reason):
        fail('broken stream: $reason');
    }
  }
  return messages;
}

/// What the reassembler says to each frame of [frames], as text.
List<String> results(Reassembler reassembler, Iterable<Uint8List> frames) => [
  for (final frame in frames)
    switch (reassembler.add(frame)) {
      FrameTaken() => 'taken',
      WholeMessage(:final message) => 'message of ${message.length}',
      BrokenStream() => 'broken',
    },
];

void main() {
  group('E03-REQ-37 framing', () {
    for (final frameLength in [20, 23, 185, 509]) {
      final payload = frameLength - frameHeaderLength;
      for (final length in [0, 1, payload - 1, payload, 4096, 20000]) {
        test('a message of $length bytes in frames of $frameLength bytes '
            'arrives with the same bytes', () {
          final message = bytes(length);
          final frames = splitIntoFrames(
            message,
            messageId: 0,
            maxFrameLength: frameLength,
          );
          expect(frames.every((frame) => frame.length <= frameLength), isTrue);
          expect(
            frames.length,
            length <= payload ? 1 : (length / payload).ceil(),
          );
          final reassembler = Reassembler();
          final taken = results(reassembler, frames);
          expect(taken.sublist(0, taken.length - 1), everyElement('taken'));
          expect(taken.last, 'message of $length');
          expect(feed(Reassembler(), frames), [message]);
        });
      }
    }

    test('2 messages in a row stay 2 messages', () {
      final first = bytes(50);
      final second = bytes(14, 99);
      final frames = [
        ...splitIntoFrames(first, messageId: 0, maxFrameLength: 20),
        ...splitIntoFrames(second, messageId: 1, maxFrameLength: 20),
        ...splitIntoFrames(Uint8List(0), messageId: 2, maxFrameLength: 20),
      ];
      expect(feed(Reassembler(), frames), [first, second, Uint8List(0)]);
    });

    test('the message ids go on after 65,535 with 0', () {
      final reassembler = Reassembler();
      // The receiver has seen the messages 0 to 65,535.
      for (var id = 0; id <= 0xffff; id++) {
        feed(
          reassembler,
          splitIntoFrames(Uint8List(0), messageId: id, maxFrameLength: 20),
        );
      }
      final frames = splitIntoFrames(
        bytes(30),
        messageId: 0x10000,
        maxFrameLength: 20,
      );
      expect(feed(reassembler, frames), [bytes(30)]);
    });

    test('a message is a copy: a later change of the frames does not change '
        'it', () {
      final frames = splitIntoFrames(
        bytes(5),
        messageId: 0,
        maxFrameLength: 20,
      );
      final message = feed(Reassembler(), frames).single;
      frames.single.fillRange(0, frames.single.length, 0);
      expect(message, bytes(5));
    });

    test('a frame length that leaves no payload throws an ArgumentError', () {
      for (final frameLength in [0, 5, frameHeaderLength]) {
        expect(
          () => splitIntoFrames(
            bytes(10),
            messageId: 0,
            maxFrameLength: frameLength,
          ),
          throwsArgumentError,
          reason: '$frameLength',
        );
      }
      expect(
        splitIntoFrames(
          bytes(10),
          messageId: 0,
          maxFrameLength: frameHeaderLength + 1,
        ),
        hasLength(10),
      );
    });

    test('a message that needs more than 65,535 frames throws an '
        'ArgumentError', () {
      expect(
        () => splitIntoFrames(
          Uint8List(0x10000),
          messageId: 0,
          maxFrameLength: frameHeaderLength + 1,
        ),
        throwsArgumentError,
      );
    });
  });

  group('E03-REQ-37 broken frames', () {
    List<Uint8List> framesOf(int length, int id) =>
        splitIntoFrames(bytes(length, id), messageId: id, maxFrameLength: 20);

    test('a message that is longer than the longest one: the stream is '
        'broken before the reassembler holds more bytes', () {
      // Frames of 512 bytes that name 65,535 frames: anyone in range can
      // write them.
      final frames = [
        for (var index = 0; index < 200; index++)
          Uint8List(largestFrameLength)
            ..buffer.asByteData().setUint16(2, index)
            ..buffer.asByteData().setUint16(4, 0xffff),
      ];
      final reassembler = Reassembler();
      var taken = 0;
      FrameResult? last;
      for (final frame in frames) {
        last = reassembler.add(frame);
        if (last is! FrameTaken) break;
        taken++;
      }
      expect(last, isA<BrokenStream>());
      expect(
        taken * (largestFrameLength - frameHeaderLength),
        lessThanOrEqualTo(maxMessageLength),
      );
      expect(
        (last! as BrokenStream).reason,
        'message 0 has more than $maxMessageLength bytes',
      );
    });

    test('a message of the longest length passes, and split refuses a '
        'longer one', () {
      final longest = Uint8List(maxMessageLength);
      final reassembler = Reassembler();
      FrameResult? last;
      for (final frame in splitIntoFrames(
        longest,
        messageId: 0,
        maxFrameLength: largestFrameLength,
      )) {
        last = reassembler.add(frame);
      }
      expect((last! as WholeMessage).message, hasLength(maxMessageLength));
      expect(
        () => splitIntoFrames(
          Uint8List(maxMessageLength + 1),
          messageId: 0,
          maxFrameLength: largestFrameLength,
        ),
        throwsArgumentError,
      );
    });

    test('a frame that is shorter than its header', () {
      expect(results(Reassembler(), [Uint8List(5)]), ['broken']);
      expect(results(Reassembler(), [Uint8List(0)]), ['broken']);
    });

    test('a frame of a message is missing', () {
      final frames = framesOf(50, 0)..removeAt(1);
      expect(results(Reassembler(), frames).last, 'broken');
      expect(results(Reassembler(), frames), isNot(contains(startsWith('m'))));
    });

    test('the last frame of a message is missing: the first frame of the '
        'next message breaks the stream', () {
      final frames = [...framesOf(50, 0)..removeLast(), ...framesOf(10, 1)];
      expect(results(Reassembler(), frames), [
        'taken',
        'taken',
        'taken',
        'broken',
      ]);
    });

    test('a frame comes 2 times', () {
      final frames = framesOf(50, 0);
      frames.insert(1, frames[1]);
      expect(results(Reassembler(), frames).sublist(0, 3), [
        'taken',
        'taken',
        'broken',
      ]);
    });

    test('a whole message of one frame comes 2 times', () {
      final frames = [...framesOf(5, 0), ...framesOf(5, 0)];
      expect(results(Reassembler(), frames), ['message of 5', 'broken']);
    });

    test('a whole message of one frame is missing', () {
      final frames = [...framesOf(5, 0), ...framesOf(5, 2)];
      expect(results(Reassembler(), frames), ['message of 5', 'broken']);
    });

    test('the first message of a connection is missing', () {
      expect(results(Reassembler(), framesOf(5, 1)), ['broken']);
    });

    test('a frame from the middle of a message comes first', () {
      final frames = framesOf(50, 0).sublist(2);
      expect(results(Reassembler(), frames).first, 'broken');
    });

    test('a frame whose count differs from the count of its message', () {
      final frames = framesOf(50, 0);
      ByteData.sublistView(frames[1]).setUint16(4, 9);
      expect(results(Reassembler(), frames).sublist(0, 2), ['taken', 'broken']);
    });

    test('a frame with an index behind its count', () {
      final frame = framesOf(5, 0).single;
      ByteData.sublistView(frame)
        ..setUint16(2, 1)
        ..setUint16(4, 1);
      expect(results(Reassembler(), [frame]), ['broken']);
    });

    test('a broken stream stays broken: a good frame gives no message', () {
      final reassembler = Reassembler();
      expect(results(reassembler, [Uint8List(3)]), ['broken']);
      expect(results(reassembler, framesOf(5, 0)), ['broken']);
    });

    test('the reason of a broken stream is a text for the log', () {
      final result = Reassembler().add(Uint8List(3));
      expect((result as BrokenStream).reason, isNotEmpty);
    });
  });

  group('frame length of a connection', () {
    test('the packet length of the connection, from 20 to 512 bytes', () {
      expect(frameLengthFor(20), 20);
      expect(frameLengthFor(182), 182);
      expect(frameLengthFor(512), 512);
    });

    test('20 bytes when the radio names no length or a shorter one', () {
      expect(frameLengthFor(null), 20);
      expect(frameLengthFor(0), 20);
    });

    test('512 bytes for an MTU of 517: an attribute value has no more', () {
      expect(frameLengthFor(517 - 3), 512);
    });
  });

  group('close frame', () {
    test('the close frame fits in the smallest packet and is no frame of a '
        'message', () {
      final frame = closeFrame();
      expect(frame.length, lessThanOrEqualTo(20));
      expect(isCloseFrame(frame), isTrue);
      expect(results(Reassembler(), [frame]), ['broken']);
    });

    test('no frame of a message is a close frame', () {
      for (final length in [0, 1, 14, 15, 4096]) {
        final frames = splitIntoFrames(
          bytes(length),
          messageId: 0,
          maxFrameLength: 20,
        );
        expect(frames.where(isCloseFrame), isEmpty, reason: '$length');
      }
      expect(isCloseFrame(Uint8List(3)), isFalse);
    });
  });
}

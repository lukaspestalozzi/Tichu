import 'dart:typed_data';

import 'features.dart';

/// The move network: it reads a seat view and one move of its seat (see
/// [Features]) and gives one number, the score of the round that it expects
/// for the team of the seat less the score of the other team, in hundreds
/// of points.
///
/// The network is a stack of full layers with the function "negative
/// values become 0" between them. The training (tools/train) writes the
/// weights to a file, and [MoveNet.fromBytes] reads it:
///
/// - 4 bytes `TQN1`,
/// - 5 whole numbers of 32 bits: the layout version of the features, the
///   bits of a view, the bits of a move, the width of the layers and the
///   number of layers of that width,
/// - the weights as numbers of 32 bits, all little-endian: for each input
///   bit the column of the first layer, then its bias; for each next layer
///   its rows and its bias; then the row of the last layer and its bias.
///
/// The width is a multiple of 4: the layers are added up 4 numbers at a
/// time.
final class MoveNet {
  MoveNet._(
    this.width,
    this.layers,
    this._first,
    this._firstBias,
    this._columns,
    this._biases,
    this._last,
    this._lastBias,
  );

  /// Reads the weight file [bytes]. Throws a [FormatException] for a file
  /// of another kind or of another layout of the features.
  factory MoveNet.fromBytes(Uint8List bytes) {
    final data = ByteData.sublistView(bytes);
    if (bytes.length < 24 ||
        String.fromCharCodes(bytes.sublist(0, 4)) != 'TQN1') {
      throw const FormatException('no weight file of the move network');
    }
    int header(int i) => data.getInt32(4 + i * 4, Endian.little);
    final width = header(3);
    final layers = header(4);
    if (header(0) != Features.layoutVersion ||
        header(1) != Features.stateBits ||
        header(2) != Features.actionBits ||
        width < 4 ||
        width % 4 != 0 ||
        layers < 1) {
      throw const FormatException('weights for another layout of features');
    }
    const inputs = Features.stateBits + Features.actionBits;
    final count =
        inputs * width +
        width +
        (layers - 1) * (width * width + width) +
        width +
        1;
    if (bytes.length != 24 + count * 4) {
      throw const FormatException('the weight file has the wrong length');
    }
    var offset = 24;
    Float32x4List read(int length) {
      final list = Float32x4List(length ~/ 4);
      for (var i = 0; i < list.length; i++) {
        list[i] = Float32x4(
          data.getFloat32(offset, Endian.little),
          data.getFloat32(offset + 4, Endian.little),
          data.getFloat32(offset + 8, Endian.little),
          data.getFloat32(offset + 12, Endian.little),
        );
        offset += 16;
      }
      return list;
    }

    final first = read(inputs * width);
    final firstBias = read(width);
    final columns = <Float32x4List>[];
    final biases = <Float32x4List>[];
    for (var layer = 1; layer < layers; layer++) {
      // The file has the layer by output, the network keeps it by input.
      final rows = read(width * width).buffer.asFloat32List();
      final turned = Float32List(width * width);
      for (var j = 0; j < width; j++) {
        for (var i = 0; i < width; i++) {
          turned[i * width + j] = rows[j * width + i];
        }
      }
      columns.add(turned.buffer.asFloat32x4List());
      biases.add(read(width));
    }
    final last = read(width);
    final lastBias = data.getFloat32(offset, Endian.little);
    return MoveNet._(
      width,
      layers,
      first,
      firstBias,
      columns,
      biases,
      last,
      lastBias,
    );
  }

  /// The width of the layers.
  final int width;

  /// The number of layers of that width.
  final int layers;

  final Float32x4List _first;
  final Float32x4List _firstBias;
  // Each next layer by input: most inputs of a layer are 0, and the column
  // of such an input is skipped.
  final List<Float32x4List> _columns;
  final List<Float32x4List> _biases;
  final Float32x4List _last;
  final double _lastBias;

  late final int _quarter = width ~/ 4;
  late final Float32x4List _state = Float32x4List(_quarter);
  late final Float32x4List _a = Float32x4List(_quarter);
  late final Float32x4List _b = Float32x4List(_quarter);
  static final Float32x4 _zero = Float32x4.zero();

  /// Takes the view whose [count] set bits are in [bits], see
  /// [Features.encodeState]. The next calls of [value] are about moves in
  /// this view.
  void setState(Uint16List bits, int count) {
    final quarter = _quarter;
    final state = _state;
    for (var i = 0; i < quarter; i++) {
      state[i] = _firstBias[i];
    }
    for (var k = 0; k < count; k++) {
      final column = bits[k] * quarter;
      for (var i = 0; i < quarter; i++) {
        state[i] += _first[column + i];
      }
    }
  }

  /// The value of the move whose [count] set bits are in [bits], see
  /// [Features.encodeAction], in the view of the last [setState].
  double value(Uint16List bits, int count) {
    final quarter = _quarter;
    var input = _a;
    var output = _b;
    for (var i = 0; i < quarter; i++) {
      input[i] = _state[i];
    }
    for (var k = 0; k < count; k++) {
      final column = (Features.stateBits + bits[k]) * quarter;
      for (var i = 0; i < quarter; i++) {
        input[i] += _first[column + i];
      }
    }
    for (var i = 0; i < quarter; i++) {
      input[i] = input[i].max(_zero);
    }
    for (var layer = 0; layer < _columns.length; layer++) {
      final columns = _columns[layer];
      final bias = _biases[layer];
      for (var i = 0; i < quarter; i++) {
        output[i] = bias[i];
      }
      final values = input.buffer.asFloat32List();
      for (var j = 0; j < width; j++) {
        final value = values[j];
        if (value == 0) continue;
        final factor = Float32x4.splat(value);
        final column = j * quarter;
        for (var i = 0; i < quarter; i++) {
          output[i] += columns[column + i] * factor;
        }
      }
      for (var i = 0; i < quarter; i++) {
        output[i] = output[i].max(_zero);
      }
      final swap = input;
      input = output;
      output = swap;
    }
    var sum = _zero;
    for (var i = 0; i < quarter; i++) {
      sum += _last[i] * input[i];
    }
    return sum.x + sum.y + sum.z + sum.w + _lastBias;
  }
}

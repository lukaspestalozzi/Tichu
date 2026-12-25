import 'dart:math' as math;
import 'dart:typed_data';

import 'package:test/test.dart';
import 'package:tichu_bots/src/neural/features.dart';
import 'package:tichu_bots/src/neural/move_net.dart';
import 'package:tichu_bots/src/neural/neural_bot.dart';
import 'package:tichu_bots/tichu_bots.dart';
import 'package:tichu_engine/tichu_engine.dart';

import '../tool/duel.dart' show playRoundToEnd;
import 'support.dart';

const int inputs = Features.stateBits + Features.actionBits;

/// The weights of a network with [layers] layers of [width] numbers, in
/// the order of the weight file: the first layer by input bit, its bias,
/// each next layer by row and its bias, the last row and its bias.
final class Weights {
  Weights(this.width, this.layers, double Function() next)
    : first = [
        for (var bit = 0; bit < inputs; bit++)
          [for (var j = 0; j < width; j++) next()],
      ],
      firstBias = [for (var j = 0; j < width; j++) next()],
      rows = [
        for (var layer = 1; layer < layers; layer++)
          [
            for (var j = 0; j < width; j++)
              [for (var i = 0; i < width; i++) next()],
          ],
      ],
      biases = [
        for (var layer = 1; layer < layers; layer++)
          [for (var j = 0; j < width; j++) next()],
      ],
      last = [for (var j = 0; j < width; j++) next()],
      lastBias = next();

  final int width;
  final int layers;
  final List<List<double>> first;
  final List<double> firstBias;
  final List<List<List<double>>> rows;
  final List<List<double>> biases;
  final List<double> last;
  final double lastBias;

  /// The weight file.
  Uint8List bytes({int version = Features.layoutVersion}) {
    final numbers = <double>[
      for (final column in first) ...column,
      ...firstBias,
      for (var layer = 0; layer < rows.length; layer++) ...[
        for (final row in rows[layer]) ...row,
        ...biases[layer],
      ],
      ...last,
      lastBias,
    ];
    final data = ByteData(24 + numbers.length * 4);
    data.buffer.asUint8List().setAll(0, 'TQN1'.codeUnits);
    final header = [
      version,
      Features.stateBits,
      Features.actionBits,
      width,
      layers,
    ];
    for (var i = 0; i < header.length; i++) {
      data.setInt32(4 + i * 4, header[i], Endian.little);
    }
    for (var i = 0; i < numbers.length; i++) {
      data.setFloat32(24 + i * 4, numbers[i], Endian.little);
    }
    return data.buffer.asUint8List();
  }

  /// The value of the network for the set input bits [bits], added up one
  /// number at a time.
  double value(List<int> bits) {
    var values = [
      for (var j = 0; j < width; j++)
        math.max(
          0.0,
          firstBias[j] + bits.fold(0.0, (sum, bit) => sum + first[bit][j]),
        ),
    ];
    for (var layer = 0; layer < rows.length; layer++) {
      values = [
        for (var j = 0; j < width; j++)
          math.max(
            0.0,
            biases[layer][j] +
                Iterable<int>.generate(width)
                    .fold(0.0, (sum, i) => sum + rows[layer][j][i] * values[i]),
          ),
      ];
    }
    return lastBias +
        Iterable<int>.generate(width)
            .fold(0.0, (sum, j) => sum + last[j] * values[j]);
  }
}

/// Numbers between -0.5 and 0.5 that 32 bits hold exactly.
double Function() exactNumbers(int seed) {
  final random = math.Random(seed);
  return () => (random.nextInt(1025) - 512) / 1024;
}

void main() {
  group('the move network', () {
    test('gives the value of its layers for the bits of a view and of a '
        'move', () {
      final weights = Weights(8, 3, exactNumbers(1));
      final net = MoveNet.fromBytes(weights.bytes());
      expect(net.width, 8);
      expect(net.layers, 3);
      const state = [0, 3, 57, 500, Features.stateBits - 1];
      const moves = [
        [0, 9],
        [5, 133, Features.actionBits - 1],
        <int>[],
      ];
      final bits = Uint16List(16)..setAll(0, state);
      net.setState(bits, state.length);
      for (final move in moves) {
        bits.setAll(0, move);
        expect(
          net.value(bits, move.length),
          closeTo(
            weights.value([
              ...state,
              for (final bit in move) Features.stateBits + bit,
            ]),
            1e-5,
          ),
        );
      }
    });

    test('refuses a file of another kind, of another layout or of the wrong '
        'length', () {
      final weights = Weights(4, 1, exactNumbers(2));
      final bytes = weights.bytes();
      expect(MoveNet.fromBytes(bytes).width, 4);
      expect(
        () => MoveNet.fromBytes(Uint8List.fromList(bytes)..[0] = 0x58),
        throwsFormatException,
      );
      expect(
        () => MoveNet.fromBytes(
          weights.bytes(version: Features.layoutVersion - 1),
        ),
        throwsFormatException,
      );
      expect(
        () => MoveNet.fromBytes(bytes.sublist(0, bytes.length - 4)),
        throwsFormatException,
      );
    });
  });

  group('the network bot in recorded matches', () {
    final recording = Recording();
    const spec = BotSpec(botId: NeuralBot.id, level: 3, seed: 0);

    setUpAll(() async {
      const h = HeuristicBot.id;
      for (var seed = 1; seed <= 2; seed++) {
        await record(
          recording,
          seed: seed,
          botIds: [h, h, h, h],
          targetPoints: 500,
        );
      }
    });

    test('with a network that values every move the same it answers as the '
        'heuristic bot of its choices', () {
      final bot = NeuralBot(
        spec,
        MoveNet.fromBytes(Weights(4, 2, () => 0).bytes()),
      );
      var choices = 0;
      for (final (:request, move: _) in recording.asked) {
        final choice = bot.choices.of(request);
        if (choice != null) choices++;
        expect(bot.choose(request), bot.choices.heuristicMove(request));
      }
      expect(choices, greaterThan(500));
    });

    test('with any network it plays rounds to their end: the engine takes '
        'every move', () async {
      final net = MoveNet.fromBytes(Weights(8, 2, exactNumbers(3)).bytes());
      var differs = 0;
      for (var seed = 1; seed <= 20; seed++) {
        // `playRoundToEnd` fails when the engine rejects a move.
        final state = await playRoundToEnd(seed, [
          for (var seat = 0; seat < seatCount; seat++) NeuralBot(spec, net),
        ]);
        final rule = await playRoundToEnd(seed, [
          for (var seat = 0; seat < seatCount; seat++)
            HeuristicBot(heuristicSpec(seat)),
        ]);
        expect(state.result, isNotNull);
        if (state.result!.score.toString() != rule.result!.score.toString()) {
          differs++;
        }
      }
      // The network is not the heuristic bot: it plays other moves.
      expect(differs, greaterThan(10));
    });

    test('as adviser of the expert bot: with no weight the search decides, '
        'with a very large weight the network does', () {
      const searchSpec = BotSpec(
        botId: ExpertBot.id,
        level: ExpertBot.level,
        seed: 7,
        playouts: 4,
      );
      final network = NeuralBot(
        spec,
        MoveNet.fromBytes(Weights(8, 2, exactNumbers(4)).bytes()),
      );
      final plain = ExpertBot(searchSpec);
      final unheard = ExpertBot(searchSpec, adviser: network);
      final obeyed = ExpertBot(searchSpec, adviser: network, adviserDeals: 1e9);
      final search = SearchBot(searchSpec);
      var searched = 0;
      var differs = 0;
      for (var i = 0; i < recording.asked.length; i += 7) {
        final request = recording.asked[i].request;
        final view = request.view;
        // With 14 cards a Tichu call is open, and the adviser decides on it.
        if (view.phase != Phase.playing || view.hand.length == 14) continue;
        final candidates = search.candidatesOf(request, calls: false);
        if (candidates == null) continue;
        searched++;
        final answer = plain.choose(request);
        expect(unheard.choose(request), answer);
        final values = network.valuesOf(request, candidates, 0);
        var best = 0;
        for (var k = 1; k < values.length; k++) {
          if (values[k] > values[best]) best = k;
        }
        expect(obeyed.choose(request), candidates[best]);
        if (candidates[best] != answer) differs++;
      }
      expect(searched, greaterThan(40));
      expect(differs, greaterThan(10));
    });

    test('as the player of the playouts of the expert bot: a network that '
        'values every move the same changes no answer, another network '
        'does', () {
      const searchSpec = BotSpec(
        botId: ExpertBot.id,
        level: ExpertBot.level,
        seed: 7,
        playouts: 4,
      );
      final plain = ExpertBot(searchSpec);
      final same = ExpertBot(
        searchSpec,
        player: NeuralBot(
          spec,
          MoveNet.fromBytes(Weights(4, 2, () => 0).bytes()),
        ),
      );
      final other = ExpertBot(
        searchSpec,
        player: NeuralBot(
          spec,
          MoveNet.fromBytes(Weights(8, 2, exactNumbers(5)).bytes()),
        ),
      );
      var searched = 0;
      var differs = 0;
      for (var i = 0; i < recording.asked.length; i += 7) {
        final request = recording.asked[i].request;
        final view = request.view;
        // With 14 cards a Tichu call is open, and the two players call at
        // other moments.
        if (view.phase != Phase.playing || view.hand.length == 14) continue;
        searched++;
        final answer = plain.choose(request);
        expect(same.choose(request), answer);
        if (other.choose(request) != answer) differs++;
      }
      expect(searched, greaterThan(40));
      expect(differs, greaterThan(5));
    });
  });
}

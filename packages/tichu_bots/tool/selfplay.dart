// Plays rounds of 4 bots against themselves and writes, for some of their
// decisions, what each possible move was worth: the training data of the
// move network (see tools/train/README.md).
//
//   dart run packages/tichu_bots/tool/selfplay.dart --out-dir data \
//       --shards 10 --rounds 2000 --seed 1 --weights model.bin
//
// The player of all 4 seats is the move network of --weights, or the
// heuristic bot with no weight file. At a decision that the tool labels
// (each one with the chance --label-share) it plays the round to its end
// one time for each move of the seat, with the player in every seat and
// the real cards in the hands. The value of a move is the score of the
// round for the team of the seat less the score of the other team, less
// the same number for the move of the heuristic bot: what the move wins
// over that move. So the move of the heuristic bot has the value 0, and
// the luck of the deal is not in the numbers.
//
// The network sees the view of the seat only. Over many rounds it learns
// the mean value of a move over all hands that the other seats may hold: a
// player that plays the move with the highest value is one step better
// than the player of the data. Trained on its data again, it gets better
// step by step.
//
// The player of a weight file plays another move than the heuristic bot
// when the network values it more than --margin points above that move.
//
// Tichu calls and the play beside a call decide many points in few
// decisions, so the tool labels them more often: the Grand Tichu decision
// and the call request before the exchange with the chance --call-share,
// and a decision in the play with the chance --live-share while a call is
// open (a seat has called and no seat has finished) or the seat can still
// call.
//
// With the chance --epsilon a seat makes a random one of its moves in the
// round itself, so that the data also holds positions that the player
// does not reach.
//
// Each shard is one file `<out-dir>/<first seed>.tqd` of --rounds rounds
// for each of the --jobs isolates. The tool reads the weight file again
// before each shard, so a training that runs at the same time is followed.
// With --shards 0 it runs until it is stopped.
//
// A data file starts with `TQD1` and 4 whole numbers of 32 bits: the layout
// version of the features, the bits of a view, the bits of a move and the
// bytes of a sample. A sample is the bits of the view and of the move,
// packed with the first bit in the lowest place of the first byte, and the
// value of the move in points as a whole number of 16 bits. All numbers
// are little-endian.
import 'dart:io';
import 'dart:isolate';
import 'dart:typed_data';

import 'package:tichu_bots/src/neural/features.dart';
import 'package:tichu_bots/src/neural/move_net.dart';
import 'package:tichu_bots/src/neural/neural_bot.dart';
import 'package:tichu_bots/tichu_bots.dart';
import 'package:tichu_engine/tichu_engine.dart';

const int sampleBits = Features.stateBits + Features.actionBits;
const int sampleBytes = (sampleBits + 7) ~/ 8 + 2;

Future<void> main(List<String> arguments) async {
  var outDir = 'data';
  var shards = 1;
  var rounds = 1000;
  var seed = 1;
  var jobs = Platform.numberOfProcessors;
  var epsilon = 0.05;
  var labelShare = 0.25;
  var callShare = 1.0;
  var liveShare = 0.5;
  var tuned = false;
  var margin = 0.0;
  String? weights;
  for (var i = 0; i < arguments.length; i++) {
    switch (arguments[i]) {
      case '--out-dir':
        outDir = arguments[++i];
      case '--shards':
        shards = int.parse(arguments[++i]);
      case '--rounds':
        rounds = int.parse(arguments[++i]);
      case '--seed':
        seed = int.parse(arguments[++i]);
      case '--jobs':
        jobs = int.parse(arguments[++i]);
      case '--epsilon':
        epsilon = double.parse(arguments[++i]);
      case '--label-share':
        labelShare = double.parse(arguments[++i]);
      case '--call-share':
        callShare = double.parse(arguments[++i]);
      case '--live-share':
        liveShare = double.parse(arguments[++i]);
      case '--weights':
        weights = arguments[++i];
      case '--tuned':
        tuned = true;
      case '--margin':
        margin = double.parse(arguments[++i]);
      default:
        stderr.writeln('Unknown option ${arguments[i]}');
        exitCode = 64;
        return;
    }
  }
  Directory(outDir).createSync(recursive: true);
  for (var shard = 0; shards == 0 || shard < shards; shard++) {
    final watch = Stopwatch()..start();
    final weightFile = weights == null ? null : File(weights);
    final bytes = weightFile != null && weightFile.existsSync()
        ? weightFile.readAsBytesSync()
        : null;
    final first = seed + shard * rounds * jobs;
    final parts = await Future.wait([
      for (var job = 0; job < jobs; job++)
        Isolate.run(
          () => playShard(
            first + job * rounds,
            rounds,
            bytes,
            epsilon,
            labelShare,
            callShare,
            liveShare,
            margin,
            tuned ? HeuristicParams.tuned : const HeuristicParams(),
          ),
        ),
    ]);
    final header = ByteData(20)
      ..setUint32(0, 0x31445154, Endian.little) // TQD1
      ..setInt32(4, Features.layoutVersion, Endian.little)
      ..setInt32(8, Features.stateBits, Endian.little)
      ..setInt32(12, Features.actionBits, Endian.little)
      ..setInt32(16, sampleBytes, Endian.little);
    final temporary = File('$outDir/$first.tmp');
    final sink = temporary.openSync(mode: FileMode.write)
      ..writeFromSync(header.buffer.asUint8List());
    var samples = 0;
    var differ = 0;
    var chosen = 0;
    for (final part in parts) {
      sink.writeFromSync(part.data);
      samples += part.data.length ~/ sampleBytes;
      differ += part.differ;
      chosen += part.chosen;
    }
    sink.closeSync();
    temporary.renameSync('$outDir/$first.tqd');
    stdout.writeln(
      'shard $first: ${rounds * jobs} rounds, $samples samples, '
      '${bytes == null ? 'heuristic bot' : 'network'}, differs from the '
      'heuristic bot in ${(100 * differ / chosen).toStringAsFixed(1)} % of '
      '$chosen choices'
      ', ${watch.elapsed.inSeconds} s',
    );
  }
}

/// The samples of the rounds of one isolate.
final class ShardPart {
  ShardPart(this.data, this.differ, this.chosen);

  final Uint8List data;

  /// The labelled choices of the player that are not the move of the
  /// heuristic bot, and all labelled choices.
  final int differ;
  final int chosen;
}

/// Plays [rounds] rounds with the seeds from [seed] on.
ShardPart playShard(
  int seed,
  int rounds,
  Uint8List? weights,
  double epsilon,
  double labelShare,
  double callShare,
  double liveShare,
  double margin,
  HeuristicParams params,
) {
  final choices = MoveChoices(playerParams: params);
  final netBot = weights == null
      ? null
      : NeuralBot(
          const BotSpec(botId: NeuralBot.id, level: 3, seed: 0),
          MoveNet.fromBytes(weights),
          margin: margin / 100,
          playerParams: params,
        );
  final exchanger = HeuristicBot(
    const BotSpec(botId: HeuristicBot.id, level: 1, seed: 0),
    params: params,
  );
  final out = BytesBuilder(copy: false);
  final bits = Uint16List(512);
  final actionBits = Uint16List(128);
  var differ = 0;
  var labelled = 0;

  // The answer of the player to a request with no choice.
  Move? fixed(BotRequest request) =>
      request.view.phase == Phase.exchange && request.mustAct
      ? exchanger.choose(request)
      : choices.fixed(request);

  // The move of the player among the moves of [choice].
  int chosen(BotRequest request, MoveChoice choice) =>
      netBot == null ? choice.heuristic : netBot.best(request, choice);

  // The score of the round of [table] for [team] less the score of the
  // other team, with the player in every seat.
  int finish(RoundTable table, int team) {
    for (var request = table.next(); request != null; request = table.next()) {
      if (netBot == null) {
        table.answer(choices.heuristicMove(request));
        continue;
      }
      final choice = choices.of(request);
      table.answer(
        choice == null ? fixed(request) : choice.moves[chosen(request, choice)],
      );
    }
    final score = table.state.result!.score;
    return score[team] - score[1 - team];
  }

  for (var round = 0; round < rounds; round++) {
    final rng = Rng.forRound(seed + round, 0x5e1f);
    final table = RoundTable(seed + round);
    for (var request = table.next(); request != null; request = table.next()) {
      final choice = choices.of(request);
      if (choice == null) {
        table.answer(fixed(request));
        continue;
      }
      final view = request.view;
      final moves = choice.moves;
      final own = chosen(request, choice);
      final share = switch (view.phase) {
        Phase.grandTichu || Phase.exchange => callShare,
        Phase.playing
            when moves.any((move) => move is CallTichu) ||
                view.finishOrder.isEmpty &&
                    view.calls.any((call) => call != TichuCall.none) =>
          liveShare,
        _ => labelShare,
      };
      if (rng.nextInt(1 << 20) < share * (1 << 20)) {
        labelled++;
        if (own != choice.heuristic) differ++;
        final team = teamOf(view.seat);
        final results = [
          for (final move in moves) finish(table.copy()..answer(move), team),
        ];
        final judge = choices.judgeOf(view);
        final count = Features.encodeState(view, request.mustAct, judge, bits);
        for (var i = 0; i < moves.length; i++) {
          final sample = Uint8List(sampleBytes);
          for (var k = 0; k < count; k++) {
            sample[bits[k] >> 3] |= 1 << (bits[k] & 7);
          }
          final actionCount = Features.encodeAction(
            view,
            moves[i],
            judge,
            actionBits,
            isBase: i == choice.heuristic,
          );
          for (var k = 0; k < actionCount; k++) {
            final bit = Features.stateBits + actionBits[k];
            sample[bit >> 3] |= 1 << (bit & 7);
          }
          ByteData.sublistView(sample).setInt16(
            sampleBytes - 2,
            (results[i] - results[choice.heuristic]).clamp(-32768, 32767),
            Endian.little,
          );
          out.add(sample);
        }
      }
      table.answer(
        rng.nextInt(1 << 20) < epsilon * (1 << 20)
            ? moves[rng.nextInt(moves.length)]
            : moves[own],
      );
    }
  }
  return ShardPart(out.takeBytes(), differ, labelled);
}

/// One round at a table of 4 bots: which seat is asked next, and the game
/// state after its answer. The seats are asked in the order of the table,
/// see `duel.dart`, with one difference: out of turn a seat is asked for a
/// bomb only, since the players of this tool call Tichu at the call request
/// before the exchange or at their turn.
final class RoundTable {
  /// The first round of the match with [seed].
  RoundTable(int seed)
    : state = newGame(MatchSetup(seed: seed, targetPoints: 1 << 30)),
      _callAnswered = {};

  RoundTable._(this.state, this._callAnswered, this._scan);

  /// The game state. The round is over in the phase `roundEnd`.
  GameState state;

  // The seats that have answered the call request before the exchange.
  final Set<int> _callAnswered;

  // The first seat that is still to ask for a move out of turn.
  var _scan = 0;

  // The request that [next] gave last.
  var _seat = 0;
  var _mustAct = true;
  var _callOnly = false;

  /// A table in the same state, for a round that goes on in another way.
  /// Call it between [next] and [answer]: the copy waits for the same
  /// answer.
  RoundTable copy() => RoundTable._(state, {..._callAnswered}, _scan)
    .._seat = _seat
    .._mustAct = _mustAct
    .._callOnly = _callOnly;

  /// The next request, or null when the round is over.
  BotRequest? next() {
    if (state.phase == Phase.roundEnd) return null;
    final actors = seatsToAct(state);
    final callPhase =
        state.phase == Phase.exchange &&
        !state.exchanges.any((cards) => cards != null);
    for (; _scan < seatCount; _scan++) {
      final seat = _scan;
      final callOnly =
          callPhase &&
          state.calls[seat] == TichuCall.none &&
          !_callAnswered.contains(seat);
      if (!callOnly &&
          (actors.contains(seat) ||
              state.phase != Phase.playing ||
              state.trick.isEmpty ||
              state.hands[seat].length < 4)) {
        continue;
      }
      _seat = seat;
      _mustAct = false;
      _callOnly = callOnly;
      return _request();
    }
    _seat = actors.first;
    _mustAct = true;
    _callOnly = false;
    return _request();
  }

  BotRequest _request() => BotRequest(
    view: viewFor(state, _seat),
    mustAct: _mustAct,
    budget: Duration.zero,
  );

  /// Takes [move] as the answer to the request that [next] gave last.
  void answer(Move? move) {
    if (!_mustAct) {
      if (_callOnly) {
        _callAnswered.add(_seat);
        if (move is! CallTichu) move = null;
      }
      if (move == null) {
        _scan = _seat + 1;
        return;
      }
    }
    final result = apply(state, _seat, move!);
    if (result is! Accepted) {
      throw StateError('seat $_seat, $move: $result');
    }
    state = result.state;
    _scan = 0;
  }
}

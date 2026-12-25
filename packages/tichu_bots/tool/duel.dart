// Compares 2 bots round by round: the measuring tool of the bot work.
//
//   dart run packages/tichu_bots/tool/duel.dart search:200 search:40 \
//       --rounds 400 --seed 1 --jobs 4
//
// A match win rate needs many hundred matches of about 10 rounds each to
// show a small gain. This tool plays single rounds instead: each deal is
// played 2 times, with bot A in the seats 0 and 2 and then in the seats 1
// and 3, so the luck of the deal cancels out. Its result is the mean score
// of a round for A less the score for B, with the standard error over the
// deals. No match score is in play: every round starts at 0:0.
//
// A bot is `random`, `heuristic`, `search:<deals>`, `neural[:<margin in points>]@<weight file>`
// or `expert:<deals>`,
// the last one also with its options: `expert:<deals>:<options>`.
//
// `expert:<deals>@app` is the expert bot of the ladder as `createBot`
// builds it for the app, with the network of the package. With
// `expert:<deals>@app:<milliseconds>` it also has a time limit for a move
// and searches by time, as on a phone: such a duel does not repeat.
//
// `heuristic@<params>` and `search:<deals>@<params>` play with other numbers
// of the rules of the heuristic bot (for the search bot: of the player of
// its playouts). <params> is `tuned` for [HeuristicParams.tuned], or the
// path of a file with one line `<name> <value>` for each parameter that is
// not at its default value, as the tuner (tool/tune.dart) writes it.
//
// With `--out <file>` the tool also writes one line for each deal, and
// `duel --merge <file> ...` prints the result of all deals of such files:
// the bot lab (.github/workflows/bot-lab.yml) plays the parts of a duel on
// several machines and adds them up.
import 'dart:io';
import 'dart:isolate';
import 'dart:math' as math;

import 'package:tichu_bots/src/neural/move_net.dart';
import 'package:tichu_bots/src/neural/neural_bot.dart';
import 'package:tichu_bots/tichu_bots.dart';
import 'package:tichu_engine/tichu_engine.dart';

Future<void> main(List<String> arguments) async {
  if (arguments.isNotEmpty && arguments.first == '--merge') {
    final results = <List<int>>[];
    for (final path in arguments.skip(1)) {
      for (final line in File(path).readAsLinesSync()) {
        if (line.isEmpty) continue;
        results.add([for (final value in line.split(' ')) int.parse(value)]);
      }
    }
    report(results);
    return;
  }
  final names = <String>[];
  String? out;
  var rounds = 200;
  var seed = 1;
  var jobs = Platform.numberOfProcessors;
  for (var i = 0; i < arguments.length; i++) {
    final argument = arguments[i];
    switch (argument) {
      case '--rounds':
        rounds = int.parse(arguments[++i]);
      case '--seed':
        seed = int.parse(arguments[++i]);
      case '--jobs':
        jobs = int.parse(arguments[++i]);
      case '--out':
        out = arguments[++i];
      default:
        names.add(argument);
    }
  }
  if (names.length != 2 || rounds < 2 || jobs < 1) {
    stderr.writeln(
      'Usage: duel <bot A> <bot B> [--rounds <deals>] [--seed <first>] '
      '[--jobs <isolates>] [--out <file>]\n'
      '       duel --merge <file> ...',
    );
    exitCode = 64;
    return;
  }
  // Checks both names before any round is played.
  botOf(names[0], 0);
  botOf(names[1], 0);

  final watch = Stopwatch()..start();
  final parts = await Future.wait([
    for (var job = 0; job < jobs; job++)
      Isolate.run(() async {
        final results = <List<int>>[];
        for (var deal = job; deal < rounds; deal += jobs) {
          results.add(await playDeal(seed + deal, names[0], names[1]));
        }
        return results;
      }),
  ]);
  final results = [for (final part in parts) ...part];
  if (out != null) {
    File(out).writeAsStringSync(
      [for (final result in results) '${result.join(' ')}\n'].join(),
    );
  }
  stdout.writeln(
    '${names[0]} against ${names[1]}, seeds $seed to ${seed + rounds - 1}, '
    '${watch.elapsed.inSeconds} s',
  );
  report(results);
}

/// Prints the result of the deals [results]. Each entry holds the score of
/// A less the score of B, summed over the 2 rounds of a deal, then the call
/// points of A and of B.
void report(List<List<int>> results) {
  final count = results.length;
  var sum = 0.0;
  var squares = 0.0;
  var callsA = 0;
  var callsB = 0;
  for (final result in results) {
    final perRound = result[0] / 2;
    sum += perRound;
    squares += perRound * perRound;
    callsA += result[1];
    callsB += result[2];
  }
  final mean = sum / count;
  final deviation = math.sqrt((squares / count - mean * mean) / (count - 1));
  stdout
    ..writeln('$count deals, each played 2 times')
    ..writeln(
      'points of a round, A less B: ${mean.toStringAsFixed(1)} '
      '± ${deviation.toStringAsFixed(1)} (standard error)',
    )
    ..writeln(
      'call points of a round: A ${(callsA / count / 2).toStringAsFixed(1)}, '
      'B ${(callsB / count / 2).toStringAsFixed(1)}',
    );
}

/// The specification of the bot [name] with [seed].
BotSpec specOf(String name, int seed) {
  final parts = name.split('@').first.split(':');
  // The network bot is on no ladder: it gets the level of the expert bot.
  final level = parts[0] == NeuralBot.id
      ? ExpertBot.level
      : botLevels[parts[0]];
  if (level == null || parts.length > 3) {
    throw FormatException('Unknown bot "$name"');
  }
  return BotSpec(
    botId: parts[0],
    level: level,
    seed: seed,
    playouts: parts.length >= 2 && parts[0] != NeuralBot.id
        ? int.parse(parts[1])
        : null,
  );
}

/// The bot [name] with [seed]. The expert bot takes its options as a third
/// part, see [ExpertOptions.parse]. Every bot but the random one takes the
/// numbers of the rules after an `@`, see [paramsOf].
Bot botOf(String name, int seed) {
  final spec = specOf(name, seed);
  final at = name.indexOf('@');
  if (at >= 0 && RegExp(r'^app(:[0-9]+)?$').hasMatch(name.substring(at + 1))) {
    // The expert bot of the ladder: `expert:<deals>@app[:<milliseconds>]`.
    if (spec.botId != ExpertBot.id || name.substring(0, at).contains('::')) {
      throw FormatException('Only expert:<deals>@app is a bot: "$name"');
    }
    final limit = name.substring(at + 1).split(':');
    return createBot(
      BotSpec(
        botId: spec.botId,
        level: spec.level,
        seed: spec.seed,
        playouts: spec.playouts,
        budget: limit.length == 2
            ? Duration(milliseconds: int.parse(limit[1]))
            : null,
      ),
    );
  }
  if (spec.botId == NeuralBot.id) {
    // The network bot: `neural[:<margin in points>[:p]]@<weight file>`,
    // with `p` it never ends its hand before a partner that has called. It was trained beside the
    // tuned numbers of the rules.
    if (at < 0) throw const FormatException('neural[:<margin>]@<weight file>');
    final path = name.substring(at + 1);
    final parts = name.substring(0, at).split(':');
    return NeuralBot(
      spec,
      _nets[path] ??= MoveNet.fromBytes(File(path).readAsBytesSync()),
      margin: parts.length > 1 ? double.parse(parts[1]) / 100 : 0,
      keepsPartnerCall: parts.length > 2 && parts[2] == 'p',
      playerParams: HeuristicParams.tuned,
    );
  }
  if (at >= 0 && name.startsWith('net:', at + 1)) {
    // The expert bot with the network bot as the player of its playouts:
    // `expert:<deals>:<options>@net:<weight file>`.
    if (spec.botId != ExpertBot.id) {
      throw FormatException('The bot "${spec.botId}" takes no network');
    }
    final path = name.substring(at + 5);
    final parts = name.substring(0, at).split(':');
    return ExpertBot(
      spec,
      options: parts.length == 3
          ? ExpertOptions.parse(parts[2])
          : const ExpertOptions(),
      playerParams: HeuristicParams.tuned,
      player: NeuralBot(
        spec,
        _nets[path] ??= MoveNet.fromBytes(File(path).readAsBytesSync()),
        playerParams: HeuristicParams.tuned,
      ),
    );
  }
  if (at >= 0 && name.startsWith('calls:', at + 1)) {
    // The expert bot with the tuned numbers of the rules, where the network
    // bot decides on Grand Tichu and on the Tichu call before the exchange:
    // `expert:<deals>:<options>@calls:<weight file>`.
    if (spec.botId != ExpertBot.id) {
      throw FormatException('The bot "${spec.botId}" takes no network');
    }
    final path = name.substring(at + 7);
    final parts = name.substring(0, at).split(':');
    return ExpertBot(
      spec,
      options: parts.length == 3
          ? ExpertOptions.parse(parts[2])
          : const ExpertOptions(),
      playerParams: HeuristicParams.tuned,
      caller: NeuralBot(
        spec,
        _nets[path] ??= MoveNet.fromBytes(File(path).readAsBytesSync()),
        playerParams: HeuristicParams.tuned,
      ),
    );
  }
  final mixed =
      at >= 0 &&
      (name.startsWith('mix:', at + 1) || name.startsWith('mixnet:', at + 1));
  if (mixed) {
    // The expert bot with the network bot as caller and as adviser of its
    // search: `expert:<deals>:<options>@mix:<deals of the adviser>:<file>`.
    // With `mixnet` in place of `mix` the network bot is the player of the
    // playouts as well.
    if (spec.botId != ExpertBot.id) {
      throw FormatException('The bot "${spec.botId}" takes no network');
    }
    final inPlayouts = name.startsWith('mixnet:', at + 1);
    final rest = name.substring(at + (inPlayouts ? 8 : 5));
    final colon = rest.indexOf(':');
    final path = rest.substring(colon + 1);
    final parts = name.substring(0, at).split(':');
    final network = NeuralBot(
      spec,
      _nets[path] ??= MoveNet.fromBytes(File(path).readAsBytesSync()),
      playerParams: HeuristicParams.tuned,
    );
    return ExpertBot(
      spec,
      options: parts.length == 3
          ? ExpertOptions.parse(parts[2])
          : const ExpertOptions(),
      playerParams: HeuristicParams.tuned,
      player: inPlayouts ? network : null,
      caller: network,
      adviser: network,
      adviserDeals: double.parse(rest.substring(0, colon)),
    );
  }
  final params = at < 0
      ? const HeuristicParams()
      : paramsOf(name.substring(at + 1));
  final parts = name.split('@').first.split(':');
  if (parts.length == 3 && spec.botId != ExpertBot.id) {
    throw FormatException('The bot "${spec.botId}" takes no options');
  }
  return switch (spec.botId) {
    HeuristicBot.id => HeuristicBot(spec, params: params),
    SearchBot.id => SearchBot(spec, playerParams: params),
    ExpertBot.id => ExpertBot(
      spec,
      options: parts.length == 3
          ? ExpertOptions.parse(parts[2])
          : const ExpertOptions(),
      playerParams: params,
    ),
    _ when at < 0 => createBot(spec),
    _ => throw FormatException('The bot "${spec.botId}" takes no parameters'),
  };
}

final Map<String, HeuristicParams> _params = {};
final Map<String, MoveNet> _nets = {};

/// The parameters with [name]: `tuned`, or the path of a file with one line
/// `<name> <value>` for each parameter that differs from its default value.
HeuristicParams paramsOf(String name) => _params[name] ??= switch (name) {
  'tuned' => HeuristicParams.tuned,
  _ => readParams(File(name).readAsLinesSync()),
};

/// The parameters of [lines], each `<name> <value>`. A parameter with no
/// line keeps its default value. An empty line and a line that starts with
/// `#` do not count.
HeuristicParams readParams(List<String> lines) {
  final values = const HeuristicParams().values;
  for (final line in lines) {
    final words = line.trim().split(RegExp(r'\s+'));
    if (words.first.isEmpty || words.first.startsWith('#')) continue;
    final index = HeuristicParams.names.indexOf(words.first);
    if (index < 0 || words.length != 2) {
      throw FormatException('No parameter line: "$line"');
    }
    values[index] = double.parse(words[1]);
  }
  return HeuristicParams.fromValues(values);
}

/// Plays the deal of [seed] 2 times. Returns the score of A less the score
/// of B over both rounds, the call points of A and the call points of B.
Future<List<int>> playDeal(int seed, String a, String b) async {
  var difference = 0;
  var callsA = 0;
  var callsB = 0;
  for (var teamOfA = 0; teamOfA < 2; teamOfA++) {
    final result = await playRound(seed, [
      for (var seat = 0; seat < seatCount; seat++)
        botOf(teamOf(seat) == teamOfA ? a : b, seed * 4 + seat),
    ]);
    difference += result.score[teamOfA] - result.score[1 - teamOfA];
    callsA += result.callPoints[teamOfA];
    callsB += result.callPoints[1 - teamOfA];
  }
  return [difference, callsA, callsB];
}

/// Plays the first round of the match with [seed] and returns its result.
Future<RoundResult> playRound(int seed, List<Bot> bots) async =>
    (await playRoundToEnd(seed, bots)).result!;

/// Plays the first round of the match with [seed] and returns the state at
/// its end. The seats are asked in the order of the table with 4 bots:
/// first each seat with an optional move (a Tichu call, a bomb out of
/// turn), then the first seat that must act.
Future<GameState> playRoundToEnd(int seed, List<Bot> bots) async {
  // The target is out of reach: the match does not end with the round.
  var state = newGame(MatchSetup(seed: seed, targetPoints: 1 << 30));
  final callAnswered = <int>{};
  const budget = Duration(seconds: 4);

  GameState applied(int seat, Move move) {
    final result = apply(state, seat, move);
    if (result is Accepted) return result.state;
    throw StateError('seat $seat of seed $seed, $move: $result');
  }

  step:
  while (state.phase != Phase.roundEnd) {
    final actors = seatsToAct(state);
    final callPhase =
        state.phase == Phase.exchange &&
        !state.exchanges.any((cards) => cards != null);
    for (var seat = 0; seat < seatCount; seat++) {
      final callOnly =
          callPhase &&
          state.calls[seat] == TichuCall.none &&
          !callAnswered.contains(seat);
      if (!callOnly &&
          (actors.contains(seat) || legalMoves(state, seat).isEmpty)) {
        continue;
      }
      final move = await bots[seat].chooseMove(
        BotRequest(view: viewFor(state, seat), mustAct: false, budget: budget),
      );
      if (callOnly) {
        callAnswered.add(seat);
        if (move is! CallTichu) continue;
      }
      if (move != null) {
        state = applied(seat, move);
        continue step;
      }
    }
    final seat = actors.first;
    final move = await bots[seat].chooseMove(
      BotRequest(view: viewFor(state, seat), mustAct: true, budget: budget),
    );
    state = applied(seat, move!);
  }
  return state;
}

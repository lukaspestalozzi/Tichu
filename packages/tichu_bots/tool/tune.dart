// Looks for better numbers of the rules of the heuristic bot by self-play.
//
//   dart compile exe packages/tichu_bots/tool/tune.dart -o /tmp/tune
//   /tmp/tune --minutes 60 --jobs 2 --out /tmp/tuned.txt
//
// The measure is that of the duel tool (tool/duel.dart): a deal is played
// 2 times, with the bots of the candidate in the seats 0 and 2 and then in
// the seats 1 and 3, against bots with other parameters. The value of a
// deal is the mean score of a round for the candidate less the score for
// the other team. Most deals give exactly 0 for a small change of one
// number, because the heuristic bot is deterministic: the 2 teams play the
// same moves. So a small gain shows after some ten thousand deals.
//
// The search is a pattern search with a step for each parameter. It works
// in passes, and each pass has 4 parts:
//
// 1. Race. For each parameter, the best parameters with that one number a
//    step up and a step down are 2 candidates. All candidates play against
//    the best parameters, block after block of fresh deals. A candidate
//    that falls behind is out. One that is clearly ahead (2.5 standard
//    errors, or 2 after the last block) goes on.
// 2. Validation. Each candidate that went on plays against the best
//    parameters on deals of another seed range that no race reads. It must
//    win there too, by 2.2 standard errors or more. Then it is the new
//    best, and the next candidate plays against it.
// 3. Guard. After a pass with a new best, the new best and the best of
//    before the pass both play against the default parameters, on fresh
//    validation deals. The new best must not do worse there than the old
//    one, or the pass is undone. So the search does not learn to beat one
//    opponent only.
// 4. Steps. The first pass takes the step of the table [ranges]. Each later
//    pass takes a random part or multiple of it, so that a parameter is
//    tried with small and with large steps. A step that changed no move of
//    any deal is too small: the later steps of that parameter are larger.
//
// No seed is used 2 times. Measure the result with the duel tool on seeds
// that this tool did not read: `--seed` and `--validation-seed` name the
// first seeds, and the last lines of the output name the next free ones.
// The engine reads the low 32 bits of a seed: keep all seeds below 2^32.
//
// [HeuristicParams.tuned] is the result of 2 runs of 83 minutes together,
// rounded to 3 digits: 17 minutes of an older form of this tool (one
// parameter after the other, seeds from 1000000 and 1000000000), then
//
//   tune --minutes 60 --jobs 2 --start <result of the first run> \
//       --seed 100000000 --validation-seed 1500000000
//
// The race seeds below 100320000 and the validation seeds from 1500000000
// to 1502783999 are used. The seeds 1 to 2400 and 2000000001 to 2000100000
// measured the result with the duel tool.
//
// `--start <file>` starts from the parameters of a file, and `--out <file>`
// writes the best parameters after each step, both with one line
// `<name> <value>` for each parameter that is not at its default value: the
// duel tool reads such a file as `heuristic@<file>`.
//
// `tune --measure <A> <B> [--rounds <deals>] [--seed <first>]` plays no
// search: it prints the result of the parameters A against B as the duel
// tool does, and is faster. A and B are `default`, `tuned` or a file. With
// `--out <file>` it writes the score difference of each deal, in the order
// of the seeds.
import 'dart:io';
import 'dart:isolate';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:tichu_bots/tichu_bots.dart';
import 'package:tichu_engine/tichu_engine.dart';

/// How the search moves one parameter.
final class Range {
  const Range(this.step, this.min, this.max, {this.whole = false});

  /// The first step of the search.
  final double step;

  /// The lowest and the highest value.
  final double min;
  final double max;

  /// True for a parameter that counts cards or points: whole values only.
  final bool whole;
}

/// The range of each parameter, by its name in [HeuristicParams.names].
const Map<String, Range> ranges = {
  'grandTichuLimit': Range(0.5, 3, 9),
  'grandDragon': Range(0.5, 0, 6),
  'grandPhoenix': Range(0.5, 0, 6),
  'grandBomb': Range(0.5, 0, 6),
  'grandAce': Range(0.25, 0, 4),
  'grandKing': Range(0.25, 0, 3),
  'tichuLimit': Range(0.2, -4, 2),
  'earlyTichuLimit': Range(0.2, -5, 2),
  'contestedTichuLimit': Range(0.2, -5, 2),
  'tichuFewestCards': Range(1, 1, 15, whole: true),
  'groupCost': Range(0.05, 0.5, 2),
  'bombValue': Range(0.2, 0, 4),
  'dogCost': Range(0.1, -1, 2),
  'winner': Range(0.03, 0.5, 1),
  'singleOdds': Range(0.03, 0.2, 0.9),
  'pairOdds2': Range(0.04, 0.1, 1),
  'pairOdds3': Range(0.04, 0.1, 1),
  'pairOdds4': Range(0.04, 0.05, 1),
  'tripleOdds3': Range(0.02, 0.5, 1),
  'tripleOdds4': Range(0.04, 0.3, 1),
  'phoenixPairOdds': Range(0.03, 0.5, 1),
  'phoenixStrength': Range(0.03, 0.5, 1),
  'phoenixUnderDragon': Range(0.05, 0.1, 1),
  'straight5': Range(0.05, 0, 1),
  'straight5Rank': Range(0.01, 0, 0.1),
  'straight6': Range(0.05, 0, 1),
  'straight6Rank': Range(0.01, 0, 0.1),
  'longStraight': Range(0.03, 0.3, 1),
  'pairSequence2': Range(0.05, 0, 1),
  'pairSequence2Rank': Range(0.01, 0, 0.1),
  'longPairSequence': Range(0.03, 0.3, 1),
  'fullHousePair': Range(0.07, 0, 1),
  'fullHousePairLimit': Range(0.08, 0, 1.01),
  'exchangeRankCost': Range(0.015, 0, 0.5),
  'exchangeKeepMargin': Range(0.25, -2, 4),
  'leadRankWeight': Range(0.02, 0, 2),
  'nearEndWorth': Range(0.1, 0, 3),
  'callWorth': Range(0.1, 0, 3),
  'pointWorth': Range(0.005, 0, 0.2),
  'passMargin': Range(0.05, -1, 1),
  'passWorth': Range(0.1, 0, 3),
  'dragonPointCost': Range(0.01, 0, 0.3),
  'bombPoints': Range(5, 0, 105, whole: true),
  'bombOwnerCards': Range(1, 0, 14, whole: true),
  'bombCalledCards': Range(1, 0, 14, whole: true),
};

Future<void> main(List<String> arguments) async {
  final names = <String>[];
  String? start;
  String? out;
  var measure = false;
  var minutes = 60.0;
  var jobs = 2;
  var seed = 1000000;
  var validationSeed = 1000000000;
  var rounds = 20000;
  var block = 4000;
  var blocks = 8;
  var validation = 24000;
  var guard = 48000;
  var stepSeed = 1;
  for (var i = 0; i < arguments.length; i++) {
    final argument = arguments[i];
    switch (argument) {
      case '--measure':
        measure = true;
      case '--start':
        start = arguments[++i];
      case '--out':
        out = arguments[++i];
      case '--minutes':
        minutes = double.parse(arguments[++i]);
      case '--jobs':
        jobs = int.parse(arguments[++i]);
      case '--seed':
        seed = int.parse(arguments[++i]);
      case '--validation-seed':
        validationSeed = int.parse(arguments[++i]);
      case '--rounds':
        rounds = int.parse(arguments[++i]);
      case '--block':
        block = int.parse(arguments[++i]);
      case '--blocks':
        blocks = int.parse(arguments[++i]);
      case '--validation':
        validation = int.parse(arguments[++i]);
      case '--guard':
        guard = int.parse(arguments[++i]);
      case '--step-seed':
        stepSeed = int.parse(arguments[++i]);
      default:
        names.add(argument);
    }
  }
  if (measure ? names.length != 2 : names.isNotEmpty) {
    stderr.writeln(
      'Usage: tune [--minutes <time>] [--jobs <isolates>] [--start <file>] '
      '[--out <file>]\n'
      '            [--seed <first>] [--validation-seed <first>] '
      '[--block <deals>]\n'
      '            [--blocks <most>] [--validation <deals>] '
      '[--guard <deals>]\n'
      '            [--step-seed <seed>]\n'
      '       tune --measure <A> <B> [--rounds <deals>] [--seed <first>] '
      '[--jobs <isolates>]',
    );
    exitCode = 64;
    return;
  }
  if (measure) {
    final watch = Stopwatch()..start();
    final values = await play(
      [valuesOf(names[0])],
      [valuesOf(names[1])],
      seed,
      rounds,
      jobs,
    );
    if (out != null) {
      // The first number of each line of the duel tool: the score of A less
      // the score of B, summed over the 2 rounds of a deal.
      File(out).writeAsStringSync(
        [for (final value in values[0]) '${(value * 2).round()}\n'].join(),
      );
    }
    stdout
      ..writeln(
        '${names[0]} against ${names[1]}, seeds $seed to '
        '${seed + rounds - 1}, ${watch.elapsed.inSeconds} s',
      )
      ..writeln('$rounds deals, each played 2 times')
      ..writeln('points of a round, A less B: ${Stats.of(values[0])}');
    return;
  }
  await Tuner(
    best: start == null ? const HeuristicParams().values : valuesOf(start),
    out: out,
    jobs: jobs,
    searchSeed: seed,
    validationSeed: validationSeed,
    block: block,
    blocks: blocks,
    validation: validation,
    guard: guard,
    random: math.Random(stepSeed),
  ).run(Duration(milliseconds: (minutes * 60000).round()));
}

/// The values of the parameters [name]: `default`, `tuned` or a file.
List<double> valuesOf(String name) => switch (name) {
  'default' => const HeuristicParams().values,
  'tuned' => HeuristicParams.tuned.values,
  _ => readValues(File(name).readAsLinesSync()),
};

/// The values of the parameter lines [lines], each `<name> <value>`. A
/// parameter with no line keeps its default value.
List<double> readValues(List<String> lines) {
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
  return values;
}

/// The parameter lines of [values]: one for each value that is not the
/// default value.
String linesOf(List<double> values) {
  final defaults = const HeuristicParams().values;
  return [
    for (var i = 0; i < values.length; i++)
      if (values[i] != defaults[i])
        '${HeuristicParams.names[i]} ${values[i]}\n',
  ].join();
}

/// The mean of the values of some deals and its standard error.
final class Stats {
  Stats.of(List<double> values) : count = values.length {
    var sum = 0.0;
    var squares = 0.0;
    for (final value in values) {
      sum += value;
      squares += value * value;
    }
    mean = sum / count;
    final variance = squares / count - mean * mean;
    error = variance <= 0 ? 0 : math.sqrt(variance / (count - 1));
    changed = squares > 0;
  }

  final int count;
  late final double mean;
  late final double error;

  /// False when every deal gave 0: the 2 teams played the same moves.
  late final bool changed;

  /// The mean in standard errors.
  double get z => error == 0 ? 0 : mean / error;

  @override
  String toString() =>
      '${mean.toStringAsFixed(2)} ± ${error.toStringAsFixed(2)}';
}

/// One candidate of a race: the best parameters with one number moved.
final class Candidate {
  Candidate(this.index, this.values);

  /// The parameter that the candidate moves.
  final int index;

  final List<double> values;

  /// The values of the deals that the candidate has played.
  final List<double> deals = [];

  late Stats stats;
}

/// The search for better parameters.
final class Tuner {
  Tuner({
    required this.best,
    required this.out,
    required this.jobs,
    required this.searchSeed,
    required this.validationSeed,
    required this.block,
    required this.blocks,
    required this.validation,
    required this.guard,
    required this.random,
  });

  /// The best parameters so far.
  List<double> best;

  final String? out;
  final int jobs;

  /// The next seed of a race, and the next seed of a validation.
  int searchSeed;
  int validationSeed;

  /// The deals of one block of a race, and the most blocks of a race.
  final int block;
  final int blocks;

  /// The deals of a validation, and the deals of the guard of a pass.
  final int validation;
  final int guard;

  /// The steps of the passes after the first one.
  final math.Random random;

  final List<double> defaults = const HeuristicParams().values;
  final List<String> names = HeuristicParams.names;
  late final List<Range> _ranges = [for (final name in names) ranges[name]!];

  /// The largest step of each parameter that changed no move.
  late final List<double> _tooSmall = [for (final _ in names) 0];

  var _deals = 0;
  var _accepted = 0;

  /// Searches for [time], then prints the best parameters.
  Future<void> run(Duration time) async {
    final watch = Stopwatch()..start();
    var pass = 0;
    while (watch.elapsed < time) {
      pass++;
      stdout.writeln(
        'pass $pass, ${watch.elapsed.inMinutes} min, $_deals deals, '
        '$_accepted steps',
      );
      await _pass(first: pass == 1);
    }
    stdout
      ..writeln(
        'end: ${watch.elapsed.inMinutes} min, $_deals deals, $_accepted steps',
      )
      ..writeln('next seed $searchSeed, next validation seed $validationSeed')
      ..writeln('the best parameters:')
      ..write(linesOf(best));
  }

  /// The values of [from] with the parameter [index] moved by [delta], or
  /// null when that is no other value in the range of the parameter.
  List<double>? _moved(List<double> from, int index, double delta) {
    final range = _ranges[index];
    var value = from[index] + delta;
    if (range.whole) value = value.roundToDouble();
    value = value.clamp(range.min, range.max);
    // No digits of rounding noise in the values that the tool prints.
    value = double.parse(value.toStringAsFixed(6));
    if (value == from[index]) return null;
    return [...from]..[index] = value;
  }

  /// The step of the parameter [index] in this pass.
  double _stepOf(int index, {required bool first}) {
    final range = _ranges[index];
    // From 0.4 to 2.5 times the step of the table.
    var step = first
        ? range.step
        : range.step * math.exp((random.nextDouble() * 2 - 1) * math.log(2.5));
    if (step <= _tooSmall[index]) step = _tooSmall[index] * 1.5;
    return range.whole ? math.max(1, step.roundToDouble()) : step;
  }

  /// One pass: a race of all parameters, the validation of the candidates
  /// that are ahead, and the guard.
  Future<void> _pass({required bool first}) async {
    final before = best;
    final steps = [
      for (var index = 0; index < names.length; index++)
        _stepOf(index, first: first),
    ];
    final candidates = [
      for (var index = 0; index < names.length; index++)
        for (final direction in const [1.0, -1.0])
          if (_moved(best, index, direction * steps[index]) case final values?)
            Candidate(index, values),
    ];
    final ahead = await _race(candidates);

    // A step with no changed deal is too small.
    for (var index = 0; index < names.length; index++) {
      final own = [
        for (final candidate in candidates)
          if (candidate.index == index) candidate,
      ];
      if (own.isNotEmpty && !own.any((candidate) => candidate.stats.changed)) {
        _tooSmall[index] = math.max(_tooSmall[index], steps[index]);
        stdout.writeln(
          '  ${names[index]} ${best[index]} ± ${_short(steps[index])}: '
          'no deal changed',
        );
      }
    }

    // The candidates that are ahead, the one with the largest gain first.
    ahead.sort((a, b) => b.stats.mean.compareTo(a.stats.mean));
    final moved = <int>{};
    var accepted = 0;
    for (final candidate in ahead) {
      final index = candidate.index;
      final label =
          '${names[index]} ${before[index]} -> ${candidate.values[index]} '
          '(race ${candidate.stats} of ${candidate.stats.count})';
      if (!moved.add(index)) {
        stdout.writeln('  $label: the other direction came first');
        continue;
      }
      final next = [...best]..[index] = candidate.values[index];
      final direct = await _validate(next);
      final wins = direct.z >= 2.2;
      stdout.writeln(
        '  $label: ${wins ? 'accepted' : 'rejected'}, '
        'validation $direct of ${direct.count}',
      );
      if (!wins) continue;
      best = next;
      accepted++;
    }
    if (accepted == 0) return;

    // The guard: against the default parameters, not worse than before.
    final results = await _play(
      [best, before],
      [defaults, defaults],
      validationSeed,
      guard,
    );
    validationSeed += guard;
    final more = Stats.of([
      for (var i = 0; i < guard; i++) results[0][i] - results[1][i],
    ]);
    stdout.writeln(
      '  guard: against default ${Stats.of(results[0])} of $guard, before '
      'the pass ${Stats.of(results[1])}, more than before $more',
    );
    if (more.mean < 0) {
      stdout.writeln('  the pass is undone');
      best = before;
      return;
    }
    _accepted += accepted;
    if (out != null) File(out!).writeAsStringSync(linesOf(best));
  }

  /// Plays [candidates] against [best], block after block. Returns the
  /// candidates that are clearly ahead.
  Future<List<Candidate>> _race(List<Candidate> candidates) async {
    var running = [...candidates];
    final ahead = <Candidate>[];
    for (var round = 1; round <= blocks && running.isNotEmpty; round++) {
      final results = await _play(
        [for (final candidate in running) candidate.values],
        [for (final _ in running) best],
        searchSeed,
        block,
      );
      searchSeed += block;
      final next = <Candidate>[];
      for (var i = 0; i < running.length; i++) {
        final candidate = running[i];
        final stats = candidate.stats = Stats.of(
          candidate.deals..addAll(results[i]),
        );
        if (!stats.changed) continue;
        // The bar to stay in the race rises with each block.
        if (stats.z < math.min(-1.5 + 0.5 * round, 1.25)) continue;
        if (round == blocks ? stats.z >= 2 : round >= 2 && stats.z >= 2.5) {
          ahead.add(candidate);
        } else {
          next.add(candidate);
        }
      }
      stdout.writeln(
        '  race, block $round: ${running.length} candidates, '
        '${next.length} stay, ${ahead.length} ahead',
      );
      running = next;
    }
    return ahead;
  }

  /// Plays [candidate] against [best] on fresh validation deals. A
  /// candidate that is ahead by 0.8 to 2.2 standard errors plays
  /// [validation] more deals, 2 times at most.
  Future<Stats> _validate(List<double> candidate) async {
    final values = <double>[];
    for (var part = 1; ; part++) {
      values.addAll(
        (await _play([candidate], [best], validationSeed, validation))[0],
      );
      validationSeed += validation;
      final stats = Stats.of(values);
      if (stats.z >= 2.2 || stats.z < 0.8 || part == 3) return stats;
    }
  }

  Future<List<Float64List>> _play(
    List<List<double>> a,
    List<List<double>> b,
    int seed,
    int deals,
  ) {
    _deals += deals * a.length;
    return play(a, b, seed, deals, jobs);
  }

  static String _short(double value) =>
      double.parse(value.toStringAsFixed(4)).toString();
}

/// Plays the deals with the seeds from [seed] on, [deals] of them, for each
/// pair of parameter values of [a] and [b]. Returns the value of each deal
/// for each pair: the mean score of a round for a less the score for b.
Future<List<Float64List>> play(
  List<List<double>> a,
  List<List<double>> b,
  int seed,
  int deals,
  int jobs,
) async {
  final parts = await Future.wait([
    for (var job = 0; job < jobs; job++)
      Isolate.run(() => _playPart(a, b, seed + job, deals - job, jobs)),
  ]);
  final results = [for (final _ in a) Float64List(deals)];
  for (var job = 0; job < jobs; job++) {
    for (var pair = 0; pair < a.length; pair++) {
      final part = parts[job][pair];
      for (var i = 0; i < part.length; i++) {
        results[pair][job + i * jobs] = part[i];
      }
    }
  }
  return results;
}

/// The deals of one isolate: every [stride]th seed from [seed] on.
///
/// The pairs with the same parameters b are played together. For each deal
/// one round with b in all 4 seats is played first, and every bot of a
/// answers each request of that round too. A bot of a that gives the
/// answers of b plays the same round as b in every seat, so the value of
/// its deal is 0 with no further round. Only the other bots play the deal.
List<Float64List> _playPart(
  List<List<double>> a,
  List<List<double>> b,
  int seed,
  int deals,
  int stride,
) {
  const spec = BotSpec(
    botId: HeuristicBot.id,
    level: HeuristicBot.level,
    seed: 0,
  );
  HeuristicBot botOf(List<double> values) =>
      HeuristicBot(spec, params: HeuristicParams.fromValues(values));
  bool same(List<double> x, List<double> y) {
    for (var i = 0; i < x.length; i++) {
      if (x[i] != y[i]) return false;
    }
    return true;
  }

  final count = deals <= 0 ? 0 : (deals + stride - 1) ~/ stride;
  final results = [for (final _ in a) Float64List(count)];
  final done = List<bool>.filled(a.length, false);
  for (var first = 0; first < a.length; first++) {
    if (done[first]) continue;
    final pairs = [
      for (var pair = first; pair < a.length; pair++)
        if (!done[pair] && same(b[pair], b[first])) pair,
    ];
    for (final pair in pairs) {
      done[pair] = true;
    }
    final base = botOf(b[first]);
    final bots = [for (final pair in pairs) botOf(a[pair])];
    final open = <int>[];
    for (var i = 0; i < count; i++) {
      final dealSeed = seed + i * stride;
      open
        ..clear()
        ..addAll([for (var k = 0; k < pairs.length; k++) k]);
      playRound(
        dealSeed,
        [base, base, base, base],
        watch: (request, move) {
          for (var k = open.length - 1; k >= 0; k--) {
            if (bots[open[k]].choose(request) != move) open.removeAt(k);
          }
          return open.isNotEmpty;
        },
      );
      // The bots that are still open gave the answers of the base: 0.
      var next = 0;
      for (var k = 0; k < pairs.length; k++) {
        if (next < open.length && open[next] == k) {
          next++;
          continue;
        }
        results[pairs[k]][i] = playDeal(dealSeed, bots[k], base);
      }
    }
  }
  return results;
}

/// Plays the deal of [seed] 2 times, with [a] in the seats 0 and 2 and then
/// in the seats 1 and 3. Returns the mean score of a round for a less the
/// score for b.
double playDeal(int seed, HeuristicBot a, HeuristicBot b) {
  var difference = 0;
  for (var teamOfA = 0; teamOfA < 2; teamOfA++) {
    final result = playRound(seed, [
      for (var seat = 0; seat < seatCount; seat++)
        teamOf(seat) == teamOfA ? a : b,
    ])!;
    difference += result.score[teamOfA] - result.score[1 - teamOfA];
  }
  return difference / 2;
}

/// Plays the first round of the match with [seed] and returns its result.
/// The seats are asked in the order of the duel tool, with no futures: a
/// heuristic bot keeps nothing between two requests, so one bot plays many
/// seats.
///
/// The duel tool asks a seat that need not act when the engine lists a
/// move for it, and to list the moves costs more time than the bots need.
/// This function asks such a seat only when a heuristic bot can give a
/// move: a Tichu call with 14 cards, or a bomb on an open trick. The rounds
/// are the same ones, move for move.
///
/// [watch] gets every request of the round with its answer. When it
/// returns false the round ends there, and the function returns null.
RoundResult? playRound(
  int seed,
  List<HeuristicBot> bots, {
  bool Function(BotRequest request, Move? move)? watch,
}) {
  var state = newGame(MatchSetup(seed: seed, targetPoints: 1 << 30));
  var callAnswered = 0;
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
          callAnswered & (1 << seat) == 0;
      if (!callOnly) {
        if (actors.contains(seat) || state.phase != Phase.playing) continue;
        final hand = state.hands[seat];
        final mayCall =
            hand.length == 14 && state.calls[seat] == TichuCall.none;
        if (!mayCall && (state.trick.isEmpty || !holdsBomb(hand))) continue;
      }
      final request = BotRequest(
        view: viewFor(state, seat),
        mustAct: false,
        budget: budget,
      );
      final move = bots[seat].choose(request);
      if (watch != null && !watch(request, move)) return null;
      if (callOnly) {
        callAnswered |= 1 << seat;
        if (move is! CallTichu) continue;
      }
      if (move != null) {
        state = applied(seat, move);
        continue step;
      }
    }
    final seat = actors.first;
    final request = BotRequest(
      view: viewFor(state, seat),
      mustAct: true,
      budget: budget,
    );
    final move = bots[seat].choose(request);
    if (watch != null && !watch(request, move)) return null;
    state = applied(seat, move!);
  }
  return state.result!;
}

/// True when [hand] holds 4 cards of one rank or 5 cards of one suit in a
/// row.
bool holdsBomb(List<Card> hand) {
  if (hand.length < 4) return false;
  var twice = 0;
  var thrice = 0;
  var once = 0;
  final suits = [0, 0, 0, 0];
  for (final card in hand) {
    if (!card.isSuited) continue;
    final bit = 1 << card.rank;
    if (thrice & bit != 0) return true;
    if (twice & bit != 0) {
      thrice |= bit;
    } else if (once & bit != 0) {
      twice |= bit;
    } else {
      once |= bit;
    }
    suits[card.id % 4] |= bit;
  }
  for (final ranks in suits) {
    if (ranks & ranks >> 1 & ranks >> 2 & ranks >> 3 & ranks >> 4 != 0) {
      return true;
    }
  }
  return false;
}

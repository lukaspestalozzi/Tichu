import 'package:tichu_bots/tichu_bots.dart';
import 'package:tichu_engine/tichu_engine.dart';

import 'seat_driver.dart';
import 'table.dart';

/// Builds a bot from its specification. The simulation uses [createBot]; a
/// test passes its own function.
typedef BotFactory = Bot Function(BotSpec spec);

/// Exit code of [simulate] when no match failed.
const int exitOk = 0;

/// Exit code of [simulate] when at least one match failed.
const int exitFailed = 1;

/// Exit code of [simulate] for bad arguments (`EX_USAGE`).
const int exitUsage = 64;

/// A simulated match that is longer than this many rounds is failed.
const int defaultMaxRounds = 500;

/// The usage text of the simulation runner.
const String simulationUsage =
    '''
Usage: dart run tichu_table:simulate [--matches <n>] [--seed <n>] [--target <n>]

Plays matches of 4 random bots with no user interface and counts the
matches that finish (OKR-1).

  --matches <n>  Number of matches, 1 or more. Default: 1000.
  --seed <n>     Seed of the first match. Match i has the seed <n> + i, and
                 the bot of seat s has the seed (<n> + i) * 4 + s. Default: 1.
  --target <n>   Target points of a match, 1 or more. Default: 1000.
  --help         Prints this text.

A match is failed on an exception, on a bot fault, or when it is longer than
$defaultMaxRounds rounds.

Exit code: 0 when no match failed, 1 when a match failed, 64 for bad
arguments.''';

/// The simulation runner: plays matches of 4 random bots on a [Table] with
/// no user interface (INV-5) and returns the exit code.
///
/// [arguments] are the command-line arguments, see [simulationUsage]. The
/// runner writes one line for each match to [out], then one line for each
/// failed match with its seed and its bot specifications (AD-3), then the
/// line `finished N, failed M`. The stack trace of an exception goes to
/// [err], which defaults to [out]. The output holds no time, so the same
/// arguments give the same output.
///
/// [botFactory] builds the bots; a match is failed when it runs longer than
/// [maxRounds] rounds.
Future<int> simulate(
  List<String> arguments, {
  required StringSink out,
  StringSink? err,
  BotFactory botFactory = createBot,
  int maxRounds = defaultMaxRounds,
}) async {
  err ??= out;
  final _Options options;
  try {
    options = _Options.parse(arguments);
  } on FormatException catch (problem) {
    err
      ..writeln(problem.message)
      ..writeln()
      ..writeln(simulationUsage);
    return exitUsage;
  }
  if (options.help) {
    out.writeln(simulationUsage);
    return exitOk;
  }

  final failures = <String>[];
  for (var match = 0; match < options.matches; match++) {
    final matchSeed = options.seed + match;
    final specs = [
      for (var seat = 0; seat < seatCount; seat++)
        BotSpec(botId: RandomBot.id, seed: matchSeed * 4 + seat),
    ];
    String? failure;
    MatchReport? report;
    try {
      report = await runMatch(
        setup: MatchSetup(seed: matchSeed, targetPoints: options.target),
        drivers: [for (final spec in specs) BotDriver(botFactory(spec))],
        maxRounds: maxRounds,
      );
      if (report.faults.isNotEmpty) {
        failure =
            '${report.faults.length} bot faults, the first: '
            '${report.faults.first}';
      } else if (!report.finished) {
        failure = 'more than $maxRounds rounds';
      }
    } catch (error, stackTrace) {
      // An exception is a bug (of a bot, the table or the engine). The
      // runner records the match as failed and plays the next one.
      failure = 'exception: $error';
      err
        ..writeln('match $match seed $matchSeed: $error')
        ..writeln(stackTrace);
    }
    if (failure == null) {
      final totals = report!.state.totals;
      out.writeln(
        'match $match seed $matchSeed: ${totals[0]}:${totals[1]} '
        'in ${report.rounds} rounds',
      );
    } else {
      out.writeln('match $match seed $matchSeed: failed, $failure');
      failures.add('failed seed $matchSeed: ${specs.join(', ')}');
    }
  }
  failures.forEach(out.writeln);
  out.writeln(
    'finished ${options.matches - failures.length}, failed ${failures.length}',
  );
  return failures.isEmpty ? exitOk : exitFailed;
}

/// The options of the simulation runner.
final class _Options {
  const _Options({
    required this.matches,
    required this.seed,
    required this.target,
    required this.help,
  });

  /// Reads the command-line arguments. Both `--name value` and
  /// `--name=value` are accepted. Throws a [FormatException] with the
  /// problem for bad arguments.
  factory _Options.parse(List<String> arguments) {
    final values = <String, int>{'matches': 1000, 'seed': 1, 'target': 1000};
    final seen = <String>{};
    var help = false;
    for (var i = 0; i < arguments.length; i++) {
      final argument = arguments[i];
      if (argument == '--help' || argument == '-h') {
        help = true;
        continue;
      }
      if (!argument.startsWith('--')) {
        throw FormatException('Unexpected argument "$argument".');
      }
      final equals = argument.indexOf('=');
      final name = argument.substring(2, equals < 0 ? null : equals);
      if (!values.containsKey(name)) {
        throw FormatException('Unknown option "--$name".');
      }
      if (!seen.add(name)) {
        throw FormatException('Option "--$name" is given twice.');
      }
      final String text;
      if (equals >= 0) {
        text = argument.substring(equals + 1);
      } else if (i + 1 < arguments.length) {
        text = arguments[++i];
      } else {
        throw FormatException('Option "--$name" needs a value.');
      }
      final value = int.tryParse(text);
      if (value == null) {
        throw FormatException('"$text" is no whole number (--$name).');
      }
      if (name != 'seed' && value < 1) {
        throw FormatException('--$name must be 1 or more.');
      }
      values[name] = value;
    }
    return _Options(
      matches: values['matches']!,
      seed: values['seed']!,
      target: values['target']!,
      help: help,
    );
  }

  final int matches;
  final int seed;
  final int target;
  final bool help;
}

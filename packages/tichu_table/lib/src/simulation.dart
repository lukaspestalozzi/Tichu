import 'package:tichu_bots/tichu_bots.dart';
import 'package:tichu_engine/tichu_engine.dart';

import 'seat_driver.dart';
import 'table.dart';

/// Builds a bot from its specification. The simulation uses [createBot]; a
/// test passes its own function.
typedef BotFactory = Bot Function(BotSpec spec);

/// Exit code of [simulate] when no match failed.
const int exitOk = 0;

/// Exit code of [simulate] when at least one match failed, or when the
/// win rate of team A is below `--min-win-rate`.
const int exitFailed = 1;

/// Exit code of [simulate] for bad arguments (`EX_USAGE`).
const int exitUsage = 64;

/// A simulated match that is longer than this many rounds is failed.
const int defaultMaxRounds = 500;

/// The usage text of the simulation runner.
const String simulationUsage =
    '''
Usage: dart run tichu_table:simulate [--matches <n>] [--seed <n>] [--target <n>]
           [--team-a <bot>] [--team-b <bot>] [--min-win-rate <percent>]

Plays matches of 4 bots with no user interface and counts the matches that
finish (OKR-1). With no team option the 4 bots are random bots. With a team
option the runner compares 2 bots (OKR-2): each team has one bot in both of
its seats, and each match seed is played 2 times with the teams in swapped
seats.

  --matches <n>  Number of matches, 1 or more. Default: 1000. With a team
                 option the number must be even.
  --seed <n>     Seed of the first match. Match i has the seed <n> + i, and
                 the bot of seat s has the seed (<n> + i) * 4 + s. Default: 1.
                 With a team option match i has the seed <n> + i / 2, rounded
                 down: team A sits in the seats 0 and 2 in the first match of
                 a seed and in the seats 1 and 3 in the second one.
  --target <n>   Target points of a match, 1 or more. Default: 1000.
  --team-a <bot> The bot of team A: $_botIdList. Default: random.
                 The search bot also takes the form ${SearchBot.id}:<count> with its
                 playout count, 1 or more: the number of card distributions
                 that the bot deals for one request. It plays each of its
                 candidate moves one time on each of them. With no count it
                 uses ${SearchBot.defaultPlayouts}.
  --team-b <bot> The bot of team B, in the same form. Default: random.
  --min-win-rate <percent>
                 The gate: the run fails when team A wins less than this
                 share of the finished matches, from 0 to 100. Needs a team
                 option.
  --help         Prints this text.

A match is failed on an exception, on a bot fault, or when it is longer than
$defaultMaxRounds rounds. A failed match counts for no team.

With a team option the last line names the bot and the wins of each team and
the win rate of team A over the finished matches.

Exit code: 0 when no match failed and the gate holds, 1 when a match failed
or the win rate is below the gate, 64 for bad arguments.''';

/// The bot ids that a team option takes, for the usage text.
const String _botIdList =
    '${RandomBot.id}, ${HeuristicBot.id}, ${SearchBot.id}';

/// The simulation runner: plays matches of 4 bots on a [Table] with no user
/// interface (INV-5) and returns the exit code.
///
/// [arguments] are the command-line arguments, see [simulationUsage]. With
/// no team option the runner seats 4 random bots and plays one match for
/// each seed. With `--team-a` or `--team-b` it seats one bot for each team
/// and plays each match seed 2 times, with the teams in swapped seats.
///
/// The runner writes one line for each match to [out], then one line for
/// each failed match with its seed and its bot specifications (AD-3), then
/// the line `finished N, failed M`. With a team option one more line gives
/// the wins of each team and the win rate of team A, and a line of the gate
/// follows when `--min-win-rate` is given and the run does not pass. The
/// stack trace of an exception goes to [err], which defaults to [out]. The
/// output holds no time, so the same arguments give the same output.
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

  final teams = options.teams;
  final failures = <String>[];
  // The wins of team A and of team B.
  final wins = [0, 0];
  for (var match = 0; match < options.matches; match++) {
    // With teams each seed is played 2 times. Team A sits in the seats 0
    // and 2 the first time and in the seats 1 and 3 the second time.
    final matchSeed = options.seed + (teams == null ? match : match ~/ 2);
    final teamOfA = teams == null ? 0 : match % 2;
    final where = teams == null
        ? ''
        : ' (A in ${teamOfA == 0 ? '0+2' : '1+3'})';
    final specs = [
      for (var seat = 0; seat < seatCount; seat++)
        (teams == null ? _TeamBot.random : teams[teamOf(seat) ^ teamOfA]).spec(
          matchSeed * 4 + seat,
        ),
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
        ..writeln('match $match seed $matchSeed$where: $error')
        ..writeln(stackTrace);
    }
    if (failure == null) {
      final state = report!.state;
      final totals = state.totals;
      wins[state.winningTeam! ^ teamOfA]++;
      out.writeln(
        'match $match seed $matchSeed$where: ${totals[0]}:${totals[1]} '
        'in ${report.rounds} rounds',
      );
    } else {
      out.writeln('match $match seed $matchSeed$where: failed, $failure');
      failures.add('failed seed $matchSeed$where: ${specs.join(', ')}');
    }
  }
  failures.forEach(out.writeln);
  final finished = options.matches - failures.length;
  out.writeln('finished $finished, failed ${failures.length}');
  if (teams == null) return failures.isEmpty ? exitOk : exitFailed;

  // A failed match counts for no team.
  final rate = finished == 0 ? 0.0 : wins[0] * 100 / finished;
  out.writeln(
    'team A (${teams[0].text}) won ${wins[0]}, '
    'team B (${teams[1].text}) won ${wins[1]}, '
    'win rate of team A: ${rate.toStringAsFixed(1)} %',
  );
  final minWinRate = options.minWinRate;
  if (minWinRate != null) {
    if (failures.isNotEmpty) {
      out.writeln('gate failed: ${failures.length} failed matches');
    } else if (wins[0] * 100 < minWinRate * finished) {
      out.writeln(
        'gate failed: the win rate of team A is below '
        '${_percent(minWinRate)} %',
      );
      return exitFailed;
    }
  }
  return failures.isEmpty ? exitOk : exitFailed;
}

/// [value] with no decimal places when it has none, for example `55`.
String _percent(double value) =>
    value == value.truncateToDouble() ? '${value.truncate()}' : '$value';

/// The bot of one team: the value of `--team-a` or `--team-b`.
final class _TeamBot {
  const _TeamBot._(this.text, this.botId, this.level, [this.playouts]);

  /// Reads the value [text] of the option `--[option]`: a bot id, or
  /// `search:<count>` for the search bot with a playout count. This is the
  /// one place that knows the form of the value.
  ///
  /// The search bot with no count gets [SearchBot.defaultPlayouts]: every
  /// search bot of a simulation has a count and so reads no clock (AD-3).
  /// A specification with no count would search by time.
  ///
  /// Throws a [FormatException] for a bot id that no bot has, for a count
  /// that is no whole number of 1 or more, and for a count behind a bot
  /// that takes none.
  factory _TeamBot.parse(String text, String option) {
    final colon = text.indexOf(':');
    final botId = colon < 0 ? text : text.substring(0, colon);
    final level = botLevels[botId];
    if (level == null) {
      throw FormatException(
        'Unknown bot "$text" (--$option). The bots are: $_botIdList.',
      );
    }
    if (colon < 0) {
      return _TeamBot._(
        text,
        botId,
        level,
        botId == SearchBot.id ? SearchBot.defaultPlayouts : null,
      );
    }
    if (botId != SearchBot.id) {
      throw FormatException(
        'The bot "$botId" takes no playout count: "$text" (--$option). '
        'Only ${SearchBot.id}:<count> has one.',
      );
    }
    final count = text.substring(colon + 1);
    // Digits only: no sign, no space, no other number form.
    final playouts = _digits.hasMatch(count) ? int.tryParse(count) : null;
    if (playouts == null || playouts < 1) {
      throw FormatException(
        '"$count" is no playout count, a whole number of 1 or more: '
        '"$text" (--$option).',
      );
    }
    return _TeamBot._(text, botId, level, playouts);
  }

  static final RegExp _digits = RegExp(r'^[0-9]{1,9}$');

  /// The bot of every seat with no team option, and of a team with no
  /// option of its own.
  static const _TeamBot random = _TeamBot._(
    RandomBot.id,
    RandomBot.id,
    RandomBot.level,
  );

  /// The value as the user gave it. The line of the wins names it.
  final String text;
  final String botId;
  final int level;

  /// The playout count of the search bot: the count of `search:<count>`,
  /// or [SearchBot.defaultPlayouts] for `search`. Null for every other bot.
  final int? playouts;

  /// The specification of this bot with [seed].
  BotSpec spec(int seed) =>
      BotSpec(botId: botId, level: level, seed: seed, playouts: playouts);
}

/// The options of the simulation runner.
final class _Options {
  const _Options({
    required this.matches,
    required this.seed,
    required this.target,
    required this.teams,
    required this.minWinRate,
    required this.help,
  });

  /// Reads the command-line arguments. Both `--name value` and
  /// `--name=value` are accepted. Throws a [FormatException] with the
  /// problem for bad arguments.
  factory _Options.parse(List<String> arguments) {
    final values = <String, int>{'matches': 1000, 'seed': 1, 'target': 1000};
    const others = {'team-a', 'team-b', 'min-win-rate'};
    final seen = <String>{};
    _TeamBot? teamA;
    _TeamBot? teamB;
    double? minWinRate;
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
      if (!values.containsKey(name) && !others.contains(name)) {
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
      switch (name) {
        case 'team-a':
          teamA = _TeamBot.parse(text, name);
        case 'team-b':
          teamB = _TeamBot.parse(text, name);
        case 'min-win-rate':
          final value = double.tryParse(text);
          if (value == null || !(value >= 0 && value <= 100)) {
            throw FormatException(
              '"$text" is no number from 0 to 100 (--$name).',
            );
          }
          minWinRate = value;
        default:
          final value = int.tryParse(text);
          if (value == null) {
            throw FormatException('"$text" is no whole number (--$name).');
          }
          if (name != 'seed' && value < 1) {
            throw FormatException('--$name must be 1 or more.');
          }
          values[name] = value;
      }
    }
    final withTeams = teamA != null || teamB != null;
    final matches = values['matches']!;
    if (withTeams && matches.isOdd) {
      throw FormatException(
        '--matches must be even with a team option: each match seed is '
        'played 2 times ($matches given).',
      );
    }
    if (minWinRate != null && !withTeams) {
      throw const FormatException(
        '--min-win-rate needs a team option (--team-a or --team-b).',
      );
    }
    return _Options(
      matches: matches,
      seed: values['seed']!,
      target: values['target']!,
      teams: withTeams
          ? [teamA ?? _TeamBot.random, teamB ?? _TeamBot.random]
          : null,
      minWinRate: minWinRate,
      help: help,
    );
  }

  final int matches;
  final int seed;
  final int target;

  /// The bots of team A and team B, or null with no team option.
  final List<_TeamBot>? teams;

  /// The gate of `--min-win-rate`, or null.
  final double? minWinRate;
  final bool help;
}

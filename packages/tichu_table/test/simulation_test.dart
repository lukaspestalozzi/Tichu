import 'dart:typed_data';

import 'package:test/test.dart';
import 'package:tichu_bots/tichu_bots.dart';
import 'package:tichu_table/tichu_table.dart';

import 'helpers.dart';

/// What one run of the simulation runner gave.
class Run {
  Run(this.exitCode, this.out, this.err);

  final int exitCode;
  final String out;
  final String err;

  List<String> get lines => out.trimRight().split('\n');
}

Future<Run> run(
  List<String> arguments, {
  BotFactory botFactory = createBot,
  int maxRounds = defaultMaxRounds,
  Link Function(Link link)? joinerLink,
  Duration stallLimit = defaultStallLimit,
}) async {
  final out = StringBuffer();
  final err = StringBuffer();
  final exitCode = await simulate(
    arguments,
    out: out,
    err: err,
    botFactory: botFactory,
    maxRounds: maxRounds,
    joinerLink: joinerLink,
    stallLimit: stallLimit,
  );
  return Run(exitCode, out.toString(), err.toString());
}

final RegExp matchLine = RegExp(
  r'^match (\d+) seed (-?\d+): (-?\d+):(-?\d+) in (\d+) rounds$',
);

/// The line of a match in a run with a team option.
final RegExp teamMatchLine = RegExp(
  r'^match (\d+) seed (-?\d+) \(A in (0\+2|1\+3)\): '
  r'(-?\d+):(-?\d+) in (\d+) rounds$',
);

/// The line of the wins in a run with a team option.
final RegExp winLine = RegExp(
  r'^team A \((\w+)\) won (\d+), team B \((\w+)\) won (\d+), '
  r'win rate of team A: (\d+\.\d) %$',
);

/// The winner of each match of [lines]: `A` or `B`.
List<String> winnersOf(Iterable<String> lines) => [
  for (final line in lines)
    if (teamMatchLine.firstMatch(line) case final found?)
      (int.parse(found[4]!) > int.parse(found[5]!)) == (found[3] == '0+2')
          ? 'A'
          : 'B',
];

/// The line of a match in a run with `--drops`.
final RegExp dropMatchLine = RegExp(
  r'^match (\d+) seed (-?\d+): (-?\d+):(-?\d+) in (\d+) rounds, '
  r'drops (\d+), stand-ins (\d+), rejoins (\d+)$',
);

void main() {
  teamTests();
  searchTests();
  tableTests();
  dropTests();

  group('E01-REQ-23 simulation', () {
    test('simulate --matches 20 --seed 7 runs 20 matches', () async {
      final result = await run(['--matches', '20', '--seed', '7']);
      expect(result.exitCode, 0);
      expect(result.err, isEmpty);
      final lines = result.lines;
      expect(lines, hasLength(21));
      for (var match = 0; match < 20; match++) {
        final found = matchLine.firstMatch(lines[match]);
        expect(found, isNotNull, reason: lines[match]);
        expect(found![1], '$match');
        // Match i has the seed 7 + i.
        expect(found[2], '${7 + match}');
        // A total is at or above the default target, and the totals differ.
        final totals = [int.parse(found[3]!), int.parse(found[4]!)];
        expect(totals[0] >= 1000 || totals[1] >= 1000, isTrue);
        expect(totals[0], isNot(totals[1]));
        expect(int.parse(found[5]!), inInclusiveRange(1, 500));
      }
      expect(lines.last, 'finished 20, failed 0');
      // E02-REQ-01: with no team option the run has no line about wins.
      expect(result.out, isNot(contains('team')));
    });

    test('the options have defaults and take the form --name=value', () async {
      final result = await run(['--matches=3', '--target=200']);
      expect(result.exitCode, 0);
      expect(result.lines, hasLength(4));
      // The default seed is 1.
      expect(result.lines.first, startsWith('match 0 seed 1: '));
      expect(result.lines.last, 'finished 3, failed 0');
      expect(
        result.out,
        (await run(['--seed', '1', '--target', '200', '--matches', '3'])).out,
      );
    });

    test('--target sets the target points', () async {
      final result = await run(['--matches', '5', '--target', '100']);
      expect(result.exitCode, 0);
      for (final line in result.lines.take(5)) {
        final found = matchLine.firstMatch(line)!;
        final totals = [int.parse(found[3]!), int.parse(found[4]!)];
        expect(totals[0] >= 100 || totals[1] >= 100, isTrue, reason: line);
      }
    });

    test('--help prints the usage text', () async {
      final result = await run(['--help']);
      expect(result.exitCode, 0);
      expect(result.out, contains('Usage: dart run tichu_table:simulate'));
      expect(result.out, contains('--matches'));
      expect(result.out, contains('--seed'));
      expect(result.out, contains('--target'));
      expect(result.out, contains('--team-a'));
      expect(result.out, contains('--team-b'));
      expect(result.out, contains('--min-win-rate'));
      // The text names every bot that a team option takes.
      for (final botId in botLevels.keys) {
        expect(result.out, contains(botId));
      }
    });

    for (final arguments in [
      ['--matches'],
      ['--matches', 'many'],
      ['--matches', '0'],
      ['--matches', '-3'],
      ['--matches', '2', '--matches', '3'],
      ['--target', '0'],
      ['--seed', '1.5'],
      ['--seed='],
      ['--rounds', '3'],
      ['20'],
      ['-m', '20'],
      // E02-REQ-01: an unknown bot id.
      ['--team-a', 'genius'],
      ['--team-b', 'Heuristic'],
      ['--team-a'],
      ['--team-a', 'heuristic', '--team-a', 'random'],
      // E02-REQ-02: each seed is played 2 times.
      ['--matches', '21', '--team-a', 'heuristic'],
      ['--matches', '1', '--team-b', 'random'],
      // E02-REQ-06: the gate needs a team option and a share in percent.
      ['--min-win-rate', '55'],
      ['--team-a', 'heuristic', '--min-win-rate', 'half'],
      ['--team-a', 'heuristic', '--min-win-rate', '101'],
      ['--team-a', 'heuristic', '--min-win-rate', '-1'],
      ['--team-a', 'heuristic', '--min-win-rate', 'NaN'],
    ]) {
      test('bad arguments $arguments: usage text, exit code 64', () async {
        final result = await run(arguments);
        expect(result.exitCode, 64);
        expect(result.out, isEmpty);
        expect(result.err, contains('Usage: dart run tichu_table:simulate'));
        expect(result.err.split('\n').first, isNotEmpty);
      });
    }
  });

  group('E01-REQ-24 failed match', () {
    test('a bot that throws in match 3: the runner prints the seed of the '
        'match, runs the other matches and exits with code 1', () async {
      // Match 3 has the seed 10, so its bots have the seeds 40 to 43.
      Bot factory(BotSpec spec) =>
          spec.seed == 41 ? ThrowingBot(spec) : createBot(spec);
      final result = await run([
        '--matches',
        '6',
        '--seed',
        '7',
        '--target',
        '300',
      ], botFactory: factory);

      expect(result.exitCode, 1);
      final lines = result.lines;
      expect(lines, hasLength(8));
      for (final match in [0, 1, 2, 4, 5]) {
        expect(matchLine.hasMatch(lines[match]), isTrue, reason: lines[match]);
      }
      expect(lines[3], 'match 3 seed 10: failed, exception: Bad state: boom');
      // AD-3: the seed and the bot specifications of the failed match.
      expect(
        lines[6],
        'failed seed 10: '
        'BotSpec(random, level 0, seed 40, seatView), '
        'BotSpec(random, level 0, seed 41, seatView), '
        'BotSpec(random, level 0, seed 42, seatView), '
        'BotSpec(random, level 0, seed 43, seatView)',
      );
      expect(lines.last, 'finished 5, failed 1');
      // The stack trace goes to the error sink.
      expect(result.err, contains('match 3 seed 10: Bad state: boom'));
      expect(result.err, contains('ThrowingBot.chooseMove'));

      // The other matches are the matches of a run with no failure.
      final clean = await run([
        '--matches',
        '6',
        '--seed',
        '7',
        '--target',
        '300',
      ]);
      for (final match in [0, 1, 2, 4, 5]) {
        expect(lines[match], clean.lines[match]);
      }
    });

    test('a bot fault makes a failed match', () async {
      Bot factory(BotSpec spec) =>
          spec.seed == 2 * 4 + 3 ? IllegalBot(spec) : createBot(spec);
      final result = await run([
        '--matches',
        '3',
        '--target',
        '200',
      ], botFactory: factory);
      expect(result.exitCode, 1);
      final lines = result.lines;
      expect(lines, hasLength(5));
      expect(lines[0], matches(matchLine));
      expect(lines[1], startsWith('match 1 seed 2: failed, '));
      expect(lines[1], contains('bot faults, the first: illegalMove'));
      expect(lines[1], contains('seat 3'));
      expect(lines[2], matches(matchLine));
      expect(lines[3], startsWith('failed seed 2: BotSpec(random'));
      expect(lines[4], 'finished 2, failed 1');
    });

    test('a match that is too long is a failed match', () async {
      final result = await run(['--matches', '2'], maxRounds: 3);
      expect(result.exitCode, 1);
      expect(result.lines, [
        'match 0 seed 1: failed, more than 3 rounds',
        'match 1 seed 2: failed, more than 3 rounds',
        startsWith('failed seed 1: '),
        startsWith('failed seed 2: '),
        'finished 0, failed 2',
      ]);
    });

    test('an unknown bot makes a failed match, not a crash of the '
        'runner', () async {
      final result = await run(
        ['--matches', '1'],
        botFactory: (spec) =>
            createBot(BotSpec(botId: 'genius', seed: spec.seed)),
      );
      expect(result.exitCode, 1);
      expect(result.lines.first, startsWith('match 0 seed 1: failed, '));
      expect(result.lines.last, 'finished 0, failed 1');
    });
  });

  group('E01-REQ-25 count', () {
    // The run of 1,000 matches with the default target is a step of the CI
    // workflow (E01-REQ-27). This test checks the count on shorter matches.
    test('the last line counts the finished and the failed matches', () async {
      final result = await run([
        '--matches',
        '200',
        '--seed',
        '1',
        '--target',
        '200',
      ]);
      expect(result.exitCode, 0);
      expect(result.lines, hasLength(201));
      expect(result.lines.last, 'finished 200, failed 0');
    });
  });

  group('E01-REQ-26 repeatable', () {
    test('the same command twice gives the same output line for '
        'line', () async {
      final arguments = ['--matches', '10', '--seed', '99'];
      final first = await run(arguments);
      final second = await run(arguments);
      expect(first.exitCode, 0);
      expect(second.exitCode, 0);
      expect(second.lines, first.lines);
      expect(first.lines, hasLength(11));
      // Another seed gives other matches.
      final other = await run(['--matches', '10', '--seed', '100']);
      expect(other.lines.first, isNot(first.lines.first));
      // Match 1 of seed 99 is match 0 of seed 100.
      expect(
        other.lines.first.replaceFirst('match 0', 'match 1'),
        first.lines[1],
      );
    });
  });
}

/// The tests of the team options of the simulation runner (E02).
void teamTests() {
  group('E02-REQ-01 line-up', () {
    test('simulate --matches 20 --seed 7 --team-a heuristic --team-b random: '
        'both seats of a team have the bot of that team', () async {
      final specs = <BotSpec>[];
      final result = await run(
        [
          '--matches',
          '20',
          '--seed',
          '7',
          '--team-a',
          'heuristic',
          '--team-b',
          'random',
        ],
        botFactory: (spec) {
          specs.add(spec);
          return createBot(spec);
        },
      );
      expect(result.exitCode, 0);
      expect(result.err, isEmpty);
      final lines = result.lines;
      expect(lines, hasLength(22));
      expect(specs, hasLength(80));
      for (var match = 0; match < 20; match++) {
        final found = teamMatchLine.firstMatch(lines[match]);
        expect(found, isNotNull, reason: lines[match]);
        expect(found![1], '$match');
        // E02-REQ-02: 10 match seeds, each one 2 times.
        final matchSeed = 7 + match ~/ 2;
        expect(found[2], '$matchSeed');
        // Team A in the seats 0 and 2, then in the seats 1 and 3.
        expect(found[3], match.isEven ? '0+2' : '1+3');
        for (var seat = 0; seat < 4; seat++) {
          final spec = specs[match * 4 + seat];
          final teamA = (seat.isEven) == match.isEven;
          expect(
            spec,
            BotSpec(
              botId: teamA ? 'heuristic' : 'random',
              level: teamA ? 1 : 0,
              // The bot of a seat keeps the seed of its seat.
              seed: matchSeed * 4 + seat,
            ),
            reason: 'match $match seat $seat',
          );
        }
      }
      expect(lines[20], 'finished 20, failed 0');
      final wins = winLine.firstMatch(lines[21]);
      expect(wins, isNotNull, reason: lines[21]);
      expect(wins![1], 'heuristic');
      expect(wins[3], 'random');
    });

    test('one team option only: the other team has the random bot', () async {
      final onlyA = await run(['--matches', '4', '--team-a', 'heuristic']);
      expect(onlyA.exitCode, 0);
      expect(
        onlyA.out,
        (await run([
          '--matches',
          '4',
          '--team-a',
          'heuristic',
          '--team-b',
          'random',
        ])).out,
      );
      expect(onlyA.lines.last, startsWith('team A (heuristic) won '));
      expect(onlyA.lines.last, contains('team B (random) won '));

      final specs = <BotSpec>[];
      final onlyB = await run(
        ['--matches=2', '--target=200', '--team-b=heuristic'],
        botFactory: (spec) {
          specs.add(spec);
          return createBot(spec);
        },
      );
      expect(onlyB.exitCode, 0);
      expect(onlyB.lines.last, startsWith('team A (random) won '));
      expect(onlyB.lines.last, contains('team B (heuristic) won '));
      expect(
        [for (final spec in specs) spec.botId],
        [
          // Team A in the seats 0 and 2, then in the seats 1 and 3.
          ...['random', 'heuristic', 'random', 'heuristic'],
          ...['heuristic', 'random', 'heuristic', 'random'],
        ],
      );
    });

    test('no team option: 4 random bots, one match for each seed', () async {
      final specs = <BotSpec>[];
      final result = await run(
        ['--matches', '3', '--seed', '7', '--target', '200'],
        botFactory: (spec) {
          specs.add(spec);
          return createBot(spec);
        },
      );
      expect(result.exitCode, 0);
      expect(result.lines, hasLength(4));
      for (var match = 0; match < 3; match++) {
        expect(result.lines[match], matches(matchLine));
        expect(
          result.lines[match],
          startsWith('match $match seed ${7 + match}'),
        );
      }
      expect(result.lines.last, 'finished 3, failed 0');
      expect(specs, [
        for (var match = 0; match < 3; match++)
          for (var seat = 0; seat < 4; seat++)
            BotSpec(botId: 'random', seed: (7 + match) * 4 + seat),
      ]);
    });

    test('an unknown bot id: a message that names it', () async {
      final result = await run(['--team-a', 'genius']);
      expect(result.exitCode, 64);
      expect(result.err.split('\n').first, contains('"genius"'));
      expect(result.err.split('\n').first, contains('--team-a'));
    });
  });

  group('E02-REQ-02 seat swap', () {
    test('an odd number of matches: a message, exit code 64', () async {
      final result = await run(['--matches', '21', '--team-a', 'heuristic']);
      expect(result.exitCode, 64);
      expect(result.out, isEmpty);
      expect(result.err.split('\n').first, contains('even'));
    });

    test('the 2 matches of a seed have the same cards and swapped '
        'teams', () async {
      // 4 bots of one kind: the second match of a seed is the first one
      // again, so each team wins one of the two.
      final result = await run([
        '--matches',
        '6',
        '--seed',
        '3',
        '--target',
        '300',
        '--team-a',
        'random',
        '--team-b',
        'random',
      ]);
      expect(result.exitCode, 0);
      final lines = result.lines;
      for (var pair = 0; pair < 3; pair++) {
        final first = teamMatchLine.firstMatch(lines[pair * 2])!;
        final second = teamMatchLine.firstMatch(lines[pair * 2 + 1])!;
        expect(first[2], '${3 + pair}');
        expect(second[2], first[2]);
        expect(first[3], '0+2');
        expect(second[3], '1+3');
        expect(
          [second[4], second[5], second[6]],
          [first[4], first[5], first[6]],
        );
      }
      expect(
        lines.last,
        'team A (random) won 3, team B (random) won 3, '
        'win rate of team A: 50.0 %',
      );
    });
  });

  group('E02-REQ-03 win rate', () {
    test('the line after "finished N, failed M" names the bot and the wins '
        'of each team and the win rate of team A', () async {
      final result = await run([
        '--matches',
        '40',
        '--seed',
        '5',
        '--target',
        '300',
        '--team-a',
        'random',
        '--team-b',
        'heuristic',
      ]);
      expect(result.exitCode, 0);
      final lines = result.lines;
      expect(lines, hasLength(42));
      expect(lines[40], 'finished 40, failed 0');
      final found = winLine.firstMatch(lines[41]);
      expect(found, isNotNull, reason: lines[41]);
      final winners = winnersOf(lines);
      expect(winners, hasLength(40));
      final winsA = winners.where((winner) => winner == 'A').length;
      expect(found![1], 'random');
      expect(found[2], '$winsA');
      expect(found[3], 'heuristic');
      expect(found[4], '${40 - winsA}');
      // In percent with 1 decimal place.
      expect(found[5], (winsA * 100 / 40).toStringAsFixed(1));
      // The heuristic bot wins in both seatings.
      expect(40 - winsA, greaterThan(30));
    });

    test('a failed match counts for no team', () async {
      // Match 2 has the seed 6: its bots have the seeds 24 to 27.
      Bot factory(BotSpec spec) => spec.seed == 25 && spec.botId == 'random'
          ? ThrowingBot(spec)
          : createBot(spec);
      final arguments = [
        '--matches',
        '6',
        '--seed',
        '5',
        '--target',
        '300',
        '--team-a',
        'heuristic',
      ];
      final result = await run(arguments, botFactory: factory);
      expect(result.exitCode, 1);
      final lines = result.lines;
      expect(lines, hasLength(9));
      // Seat 1 has the random bot in match 2 (A in 0+2) and the heuristic
      // bot in match 3.
      expect(
        lines[2],
        'match 2 seed 6 (A in 0+2): failed, exception: Bad state: boom',
      );
      expect(lines[3], matches(teamMatchLine));
      expect(
        lines[6],
        'failed seed 6 (A in 0+2): '
        'BotSpec(heuristic, level 1, seed 24, seatView), '
        'BotSpec(random, level 0, seed 25, seatView), '
        'BotSpec(heuristic, level 1, seed 26, seatView), '
        'BotSpec(random, level 0, seed 27, seatView)',
      );
      expect(lines[7], 'finished 5, failed 1');
      final winners = winnersOf(lines);
      expect(winners, hasLength(5));
      final winsA = winners.where((winner) => winner == 'A').length;
      // The win rate counts the 5 finished matches only.
      expect(
        lines[8],
        'team A (heuristic) won $winsA, team B (random) won ${5 - winsA}, '
        'win rate of team A: ${(winsA * 100 / 5).toStringAsFixed(1)} %',
      );
      expect(result.err, contains('match 2 seed 6 (A in 0+2): Bad state'));
    });

    test('AD-3: the same command twice gives the same text line for '
        'line', () async {
      final arguments = [
        '--matches',
        '10',
        '--seed',
        '99',
        '--team-a',
        'heuristic',
        '--team-b',
        'random',
      ];
      final first = await run(arguments);
      final second = await run(arguments);
      expect(first.exitCode, 0);
      expect(first.lines, hasLength(12));
      expect(second.out, first.out);
      // The heuristic bot takes nothing from a clock: 4 of them repeat too.
      final allHeuristic = [
        '--matches',
        '4',
        '--team-a',
        'heuristic',
        '--team-b',
        'heuristic',
      ];
      expect((await run(allHeuristic)).out, (await run(allHeuristic)).out);
    });
  });

  group('E02-REQ-04, INV-1 no fault', () {
    test('200 matches of 4 heuristic bots: 0 failed matches', () async {
      // The heuristic bot draws no random number, so the 2 matches of a
      // seed are the same match here: 400 runs are 200 different matches.
      final result = await run([
        '--matches',
        '400',
        '--team-a',
        'heuristic',
        '--team-b',
        'heuristic',
      ]);
      expect(result.err, isEmpty);
      expect(result.exitCode, 0);
      expect(result.lines, hasLength(402));
      expect(result.lines[400], 'finished 400, failed 0');
    });

    test('200 matches heuristic against random: 0 failed matches', () async {
      final result = await run([
        '--matches',
        '200',
        '--team-a',
        'heuristic',
        '--team-b',
        'random',
      ]);
      expect(result.err, isEmpty);
      expect(result.exitCode, 0);
      expect(result.lines[200], 'finished 200, failed 0');
      // OKR-2: far above the gate of 55 %.
      final found = winLine.firstMatch(result.lines[201])!;
      expect(double.parse(found[5]!), greaterThanOrEqualTo(75));
    });
  });

  group('E02-REQ-06 gate', () {
    const heuristicFirst = [
      '--matches',
      '20',
      '--target',
      '300',
      '--team-a',
      'heuristic',
      '--team-b',
      'random',
    ];
    const randomFirst = [
      '--matches',
      '20',
      '--target',
      '300',
      '--team-a',
      'random',
      '--team-b',
      'heuristic',
    ];

    test('exit code 0 when the win rate of team A is at the gate or above '
        'and no match failed', () async {
      final result = await run([...heuristicFirst, '--min-win-rate', '55']);
      expect(result.exitCode, 0);
      expect(result.lines, hasLength(22));
      expect(result.lines.last, matches(winLine));
      expect(result.out, isNot(contains('gate failed')));
      // The gate changes no line of the run.
      expect(result.out, (await run(heuristicFirst)).out);
    });

    test('a win rate below the gate: a message and exit code 1', () async {
      final result = await run([...randomFirst, '--min-win-rate', '55']);
      expect(result.exitCode, 1);
      final lines = result.lines;
      expect(lines, hasLength(23));
      expect(lines[20], 'finished 20, failed 0');
      expect(lines[21], matches(winLine));
      expect(lines[22], 'gate failed: the win rate of team A is below 55 %');
      // With no gate the same run has the exit code 0.
      expect((await run(randomFirst)).exitCode, 0);
    });

    test('the gate compares the rate with the number that was given', () async {
      // 4 random bots: each team wins one match of each seed, 50.0 %.
      const even = [
        '--matches',
        '4',
        '--target',
        '300',
        '--team-a',
        'random',
        '--team-b',
        'random',
      ];
      expect((await run([...even, '--min-win-rate', '50'])).exitCode, 0);
      expect((await run([...even, '--min-win-rate=50.0'])).exitCode, 0);
      final above = await run([...even, '--min-win-rate', '50.5']);
      expect(above.exitCode, 1);
      expect(
        above.lines.last,
        'gate failed: the win rate of team A is below 50.5 %',
      );
      expect((await run([...even, '--min-win-rate', '0'])).exitCode, 0);
    });

    test('a failed match fails the gate also with a win rate above '
        'it', () async {
      Bot factory(BotSpec spec) => spec.seed == 5 && spec.botId == 'random'
          ? ThrowingBot(spec)
          : createBot(spec);
      final result = await run([
        ...heuristicFirst,
        '--min-win-rate',
        '55',
      ], botFactory: factory);
      expect(result.exitCode, 1);
      final lines = result.lines;
      expect(lines[lines.length - 3], 'finished 19, failed 1');
      expect(lines[lines.length - 2], matches(winLine));
      expect(lines.last, 'gate failed: 1 failed matches');
    });

    test('--min-win-rate with no team option: a message, exit code '
        '64', () async {
      final result = await run(['--matches', '2', '--min-win-rate', '55']);
      expect(result.exitCode, 64);
      expect(result.out, isEmpty);
      expect(result.err.split('\n').first, contains('--min-win-rate'));
      expect(result.err.split('\n').first, contains('team'));
    });
  });
}

/// The line of the wins when a team has the search bot with a count.
final RegExp searchWinLine = RegExp(
  r'^team A \(([\w:]+)\) won (\d+), team B \(([\w:]+)\) won (\d+), '
  r'win rate of team A: (\d+\.\d) %$',
);

void searchTests() {
  group('E02-REQ-13 the search bot in the runner', () {
    test('simulate --matches 4 --team-a search:10 --team-b heuristic, '
        'twice: the same text line for line', () async {
      final arguments = [
        '--matches',
        '4',
        '--team-a',
        'search:10',
        '--team-b',
        'heuristic',
      ];
      final specs = <BotSpec>[];
      final first = await run(
        arguments,
        botFactory: (spec) {
          specs.add(spec);
          return createBot(spec);
        },
      );
      final second = await run(arguments);
      expect(first.err, isEmpty);
      expect(first.exitCode, 0);
      expect(first.lines, hasLength(6));
      for (final line in first.lines.take(4)) {
        expect(teamMatchLine.hasMatch(line), isTrue, reason: line);
      }
      expect(first.lines[4], 'finished 4, failed 0');
      // The win line names the bot as the option gave it.
      final wins = searchWinLine.firstMatch(first.lines[5]);
      expect(wins, isNotNull, reason: first.lines[5]);
      expect(wins![1], 'search:10');
      expect(wins[3], 'heuristic');
      expect(second.out, first.out);
      // Team A is the search bot with the count 10 in both of its seats.
      expect(specs, hasLength(16));
      for (var match = 0; match < 4; match++) {
        for (var seat = 0; seat < 4; seat++) {
          final teamA = seat.isEven == match.isEven;
          final matchSeed = 1 + match ~/ 2;
          expect(
            specs[match * 4 + seat],
            teamA
                ? BotSpec(
                    botId: 'search',
                    level: 2,
                    seed: matchSeed * 4 + seat,
                    playouts: 10,
                  )
                : BotSpec(
                    botId: 'heuristic',
                    level: 1,
                    seed: matchSeed * 4 + seat,
                  ),
            reason: 'match $match seat $seat',
          );
        }
      }
    }, timeout: const Timeout(Duration(minutes: 10)));

    test('E02-REQ-13: "search" with no count: the runner gives the bot the '
        'count ${SearchBot.defaultPlayouts}, so no search bot of a run reads '
        'a clock', () async {
      final specs = <BotSpec>[];
      final result = await run(
        ['--matches', '2', '--team-a', 'search', '--team-b', 'heuristic'],
        // The specification is what the test reads: the heuristic bot
        // plays for every seat.
        botFactory: (spec) {
          specs.add(spec);
          return HeuristicBot(spec);
        },
      );
      expect(result.exitCode, 0);
      expect(result.lines.last, startsWith('team A (search) won '));
      expect(specs.where((spec) => spec.botId == 'search'), hasLength(4));
      expect(SearchBot.defaultPlayouts, 80);
      for (final spec in specs) {
        expect(spec.playouts, spec.botId == 'search' ? 80 : isNull);
        expect(spec.level, spec.botId == 'search' ? 2 : 1);
        // A simulation run gives no bot a time budget of its own.
        expect(spec.budget, isNull);
      }
    });

    for (final value in [
      'search:0',
      'search:x',
      'search:',
      'search:-3',
      'search:1.5',
      'search:+5',
      'search: 5',
      'search:5:5',
      'heuristic:5',
      'random:1',
      'genius:5',
    ]) {
      test('--team-a $value: a message, exit code 64', () async {
        for (final option in ['--team-a', '--team-b']) {
          final result = await run(['--matches', '2', option, value]);
          expect(result.exitCode, 64);
          expect(result.out, isEmpty);
          final message = result.err.split('\n').first;
          expect(message, contains('"$value"'));
          expect(message, contains(option));
          expect(result.err, contains('Usage: dart run tichu_table:simulate'));
        }
      });
    }

    test('"expert" and "expert:<count>": the expert bot of the ladder with '
        'the default count or its own, and no time budget', () async {
      for (final (value, count) in [('expert', 80), ('expert:3', 3)]) {
        final specs = <BotSpec>[];
        final result = await run(
          ['--matches', '2', '--team-a', value, '--team-b', 'heuristic'],
          // The specification is what the test reads: the heuristic bot
          // plays for every seat.
          botFactory: (spec) {
            specs.add(spec);
            return HeuristicBot(spec);
          },
        );
        expect(result.exitCode, 0);
        expect(result.lines.last, startsWith('team A ($value) won '));
        final experts = specs.where((spec) => spec.botId == 'expert');
        expect(experts, hasLength(4));
        for (final spec in experts) {
          expect(spec.level, 4);
          expect(spec.playouts, count);
          expect(spec.budget, isNull);
        }
      }
    });

    test('simulate --matches 2 --team-a expert:2 --team-b heuristic, twice: '
        '0 failed matches and the same text line for line', () async {
      final arguments = [
        '--matches',
        '2',
        '--target',
        '300',
        '--team-a',
        'expert:2',
        '--team-b',
        'heuristic',
      ];
      final first = await run(arguments);
      final second = await run(arguments);
      expect(first.err, isEmpty);
      expect(first.exitCode, 0);
      expect(first.lines[2], 'finished 2, failed 0');
      expect(first.lines[3], startsWith('team A (expert:2) won '));
      expect(second.out, first.out);
    }, timeout: const Timeout(Duration(minutes: 10)));

    test('the usage text says what the playout count is', () async {
      final result = await run(['--help']);
      expect(result.out, contains('search:<count>'));
      expect(result.out, contains('expert:<count>'));
      expect(result.out, contains('playout count'));
      expect(result.out, contains('uses ${SearchBot.defaultPlayouts}.'));
    });
  });

  group('E02-REQ-12, INV-1 no fault with the search bot', () {
    test('matches of the search bot against the heuristic bot: 0 failed '
        'matches', () async {
      final result = await run([
        '--matches',
        '6',
        '--team-a',
        'search:3',
        '--team-b',
        'heuristic',
      ]);
      expect(result.err, isEmpty);
      expect(result.exitCode, 0);
      expect(result.lines[6], 'finished 6, failed 0');
    }, timeout: const Timeout(Duration(minutes: 10)));

    test('matches of 4 search bots: 0 failed matches', () async {
      final arguments = [
        '--matches',
        '4',
        '--team-a',
        'search:2',
        '--team-b',
        'search:2',
      ];
      final result = await run(arguments);
      expect(result.err, isEmpty);
      expect(result.exitCode, 0);
      expect(result.lines[4], 'finished 4, failed 0');
      expect(result.lines[5], startsWith('team A (search:2) won '));
    }, timeout: const Timeout(Duration(minutes: 10)));
  });
}

/// A link end of a joiner that changes what the joiner receives: [change]
/// gets each message of the host with its number, counted from 0, and
/// returns the bytes for the joiner, or null to lose the message.
class TamperedLink implements Link {
  TamperedLink(this._inner, this._change, {this.failingClose = false});

  final Link _inner;
  final Uint8List? Function(int number, Uint8List message)? _change;

  /// True for a link whose [close] throws.
  final bool failingClose;

  Uint8List? change(int number, Uint8List message) {
    final change = _change;
    return change == null ? message : change(number, message);
  }

  int _count = 0;

  @override
  late final Stream<LinkEvent> events = _inner.events
      .map((event) {
        if (event is! MessageReceived) return event;
        final changed = change(_count++, event.message);
        return changed == null ? null : MessageReceived(event.peerId, changed);
      })
      .where((event) => event != null)
      .cast<LinkEvent>();

  @override
  Set<String> get peers => _inner.peers;

  @override
  Future<void> send(String peerId, Uint8List message) =>
      _inner.send(peerId, message);

  @override
  Future<void> disconnect(String peerId) => _inner.disconnect(peerId);

  @override
  Future<void> close() async {
    await _inner.close();
    if (failingClose) throw StateError('this link cannot close');
  }
}

/// E03-REQ-18: matches at a table of one host player and joiners over the
/// in-memory link.
void tableTests() {
  group('E03-REQ-18 the runner plays tables of game sessions', () {
    test('simulate --matches 4 --seed 1 --joiners 3: one line for each '
        'match and "finished 4, failed 0"; the same arguments print the '
        'same text', () async {
      const arguments = ['--matches', '4', '--seed', '1', '--joiners', '3'];
      final result = await run(arguments);

      expect(result.err, isEmpty);
      expect(result.exitCode, 0);
      final lines = result.lines;
      expect(lines, hasLength(5));
      for (var match = 0; match < 4; match++) {
        final found = matchLine.firstMatch(lines[match]);
        expect(found, isNotNull, reason: lines[match]);
        expect(found![1], '$match');
        expect(found[2], '${1 + match}');
        final totals = [int.parse(found[3]!), int.parse(found[4]!)];
        expect(totals[0] >= 1000 || totals[1] >= 1000, isTrue);
        expect(totals[0], isNot(totals[1]));
      }
      expect(lines.last, 'finished 4, failed 0');
      expect(result.out, isNot(contains('team')));

      expect((await run(arguments)).out, result.out);
    });

    for (final joiners in [1, 2]) {
      test('--joiners $joiners: a random bot plays each other seat', () async {
        final seeds = <int>[];
        final arguments = [
          '--matches=3',
          '--seed=5',
          '--target=300',
          '--joiners=$joiners',
        ];
        final result = await run(
          arguments,
          botFactory: (spec) {
            seeds.add(spec.seed);
            return createBot(spec);
          },
        );
        expect(result.err, isEmpty);
        expect(result.exitCode, 0);
        expect(result.lines, hasLength(4));
        expect(result.lines.take(3), everyElement(matches(matchLine)));
        expect(result.lines.last, 'finished 3, failed 0');
        // The bot of seat s in the match with the seed n has the seed
        // n * 4 + s; the seats 0 to [joiners] are humans.
        expect(seeds, [
          for (final seed in [5, 6, 7])
            for (var seat = joiners + 1; seat < 4; seat++) seed * 4 + seat,
        ]);
        expect((await run(arguments)).out, result.out);
      });
    }

    test('the matches of a table differ from seed to seed', () async {
      final result = await run(['--matches', '6', '--joiners', '3']);
      expect(result.exitCode, 0);
      expect(
        result.lines.take(6).map((line) => line.split(': ')[1]).toSet(),
        hasLength(greaterThan(3)),
      );
    });

    for (final arguments in [
      ['--joiners', '0'],
      ['--joiners', '4'],
      ['--joiners', '-1'],
      ['--joiners', 'three'],
      ['--joiners', '1.5'],
      ['--joiners'],
      ['--joiners', '1', '--joiners', '2'],
      ['--joiners', '3', '--team-a', 'heuristic'],
      ['--joiners', '1', '--team-b', 'random'],
      ['--joiners', '2', '--team-a', 'heuristic', '--min-win-rate', '55'],
      ['--joiners', '2', '--min-win-rate', '55'],
    ]) {
      test('bad arguments $arguments: usage text, exit code 64', () async {
        final result = await run(arguments);
        expect(result.exitCode, 64);
        expect(result.out, isEmpty);
        expect(result.err, contains('Usage: dart run tichu_table:simulate'));
        expect(result.err.split('\n').first, isNotEmpty);
      });
    }

    test('the usage text names the option', () async {
      final result = await run(['--help']);
      expect(result.exitCode, 0);
      expect(result.out, contains('--joiners <n>'));
      expect(result.out, contains('in-memory link'));
    });

    test('a joiner that loses a snapshot: the match fails, because 2 '
        'sessions differ after a move', () async {
      var wrapped = 0;
      var lost = false;
      final result = await run(
        ['--matches', '3', '--seed', '7', '--target', '300', '--joiners', '3'],
        // In the second match the third joiner loses one table snapshot.
        joinerLink: (link) => ++wrapped == 6
            ? TamperedLink(link, (number, message) {
                if (lost ||
                    number < 30 ||
                    TableMessage.fromBytes(message) is! SnapshotMessage) {
                  return message;
                }
                lost = true;
                return null;
              })
            : link,
      );

      expect(wrapped, 9);
      expect(result.exitCode, 1);
      final lines = result.lines;
      expect(lines, hasLength(5));
      expect(lines[0], matches(matchLine));
      expect(lines[1], startsWith('match 1 seed 8: failed, '));
      expect(lines[1], contains('seat 3'));
      expect(lines[1], contains('state version'));
      expect(lines[2], matches(matchLine));
      expect(lines[3], 'failed seed 8: 3 joiners');
      expect(lines[4], 'finished 2, failed 1');

      // The other matches are the matches of a run with no failure.
      final clean = await run([
        '--matches',
        '3',
        '--seed',
        '7',
        '--target',
        '300',
        '--joiners',
        '3',
      ]);
      expect(clean.exitCode, 0);
      expect(lines[0], clean.lines[0]);
      expect(lines[2], clean.lines[2]);
    });

    test('a joiner that gets a snapshot with another game state: the '
        'match fails', () async {
      var wrapped = 0;
      final seen = <TableSnapshot>[];
      final result = await run(
        ['--matches', '1', '--target', '300', '--joiners', '2'],
        // The second joiner gets its snapshot 20 with the game state of
        // its snapshot 12, under the new state version.
        joinerLink: (link) => ++wrapped == 2
            ? TamperedLink(link, (number, message) {
                final decoded = TableMessage.fromBytes(message);
                if (decoded is! SnapshotMessage) return message;
                seen.add(decoded.snapshot);
                if (seen.length != 21) return message;
                return SnapshotMessage(
                  TableSnapshot(
                    stateVersion: decoded.snapshot.stateVersion,
                    state: seen[12].state,
                    holders: decoded.snapshot.holders,
                  ),
                ).toBytes();
              })
            : link,
      );

      expect(result.exitCode, 1);
      expect(result.lines, [
        startsWith('match 0 seed 1: failed, seat 2 '),
        startsWith('failed seed 1: 2 joiners, BotSpec(random, level 0, seed 7'),
        'finished 0, failed 1',
      ]);
    });

    test('a joiner that cannot read a message: the match fails', () async {
      var wrapped = 0;
      final result = await run(
        ['--matches', '2', '--target', '300', '--joiners', '1'],
        joinerLink: (link) => ++wrapped == 1
            ? TamperedLink(
                link,
                (number, message) =>
                    number == 9 ? Uint8List.fromList([1, 2, 3]) : message,
              )
            : link,
      );
      expect(result.exitCode, 1);
      expect(result.lines, [
        startsWith('match 0 seed 1: failed, '),
        matches(matchLine),
        startsWith('failed seed 1: 1 joiner, BotSpec(random'),
        'finished 1, failed 1',
      ]);
    });

    test('an exception after the end of a match: the match fails', () async {
      var wrapped = 0;
      final result = await run(
        ['--matches', '2', '--target', '300', '--joiners', '1'],
        joinerLink: (link) => ++wrapped == 1
            ? TamperedLink(link, null, failingClose: true)
            : link,
      );
      expect(result.exitCode, 1);
      expect(result.lines, [
        'match 0 seed 1: failed, exception after the end of the match: '
            'Bad state: this link cannot close',
        matches(matchLine),
        startsWith('failed seed 1: 1 joiner, BotSpec(random'),
        'finished 1, failed 1',
      ]);
      expect(result.err, contains('this link cannot close'));
    });

    test('a joiner that loses the answer to a proposal: the table waits '
        'for a move that never comes, and the match fails', () async {
      var wrapped = 0;
      var lost = false;
      final result = await run(
        ['--matches', '2', '--target', '300', '--joiners', '3'],
        joinerLink: (link) => ++wrapped == 2
            ? TamperedLink(link, (number, message) {
                if (lost || TableMessage.fromBytes(message) is! Answer) {
                  return message;
                }
                lost = true;
                return null;
              })
            : link,
        stallLimit: const Duration(milliseconds: 200),
      );
      expect(result.exitCode, 1);
      expect(result.lines, [
        startsWith(
          'match 0 seed 1: failed, no new state version after the state '
          'version ',
        ),
        matches(matchLine),
        'failed seed 1: 3 joiners',
        'finished 1, failed 1',
      ]);
      expect(result.lines.first, contains('the table waits for the seats'));
    });

    test('a bot fault, a bot that throws and a match that is too long '
        'make a failed match of a table', () async {
      final faulty = await run(
        ['--matches', '2', '--target', '200', '--joiners', '1'],
        botFactory: (spec) =>
            spec.seed == 2 * 4 + 3 ? IllegalBot(spec) : createBot(spec),
      );
      expect(faulty.exitCode, 1);
      expect(faulty.lines[0], matches(matchLine));
      expect(faulty.lines[1], startsWith('match 1 seed 2: failed, '));
      expect(faulty.lines[1], contains('bot faults, the first: illegalMove'));
      expect(faulty.lines[1], contains('seat 3'));
      expect(faulty.lines.last, 'finished 1, failed 1');

      final thrown = await run(
        ['--matches', '2', '--target', '200', '--joiners', '2'],
        botFactory: (spec) =>
            spec.seed == 1 * 4 + 3 ? ThrowingBot(spec) : createBot(spec),
      );
      expect(thrown.exitCode, 1);
      expect(thrown.lines, [
        'match 0 seed 1: failed, exception: Bad state: boom',
        matches(matchLine),
        'failed seed 1: 2 joiners, BotSpec(random, level 0, seed 7, seatView)',
        'finished 1, failed 1',
      ]);
      expect(thrown.err, contains('match 0 seed 1: Bad state: boom'));
      expect(thrown.err, contains('ThrowingBot.chooseMove'));

      final long = await run([
        '--matches',
        '2',
        '--joiners',
        '3',
      ], maxRounds: 2);
      expect(long.exitCode, 1);
      expect(long.lines, [
        'match 0 seed 1: failed, more than 2 rounds',
        'match 1 seed 2: failed, more than 2 rounds',
        'failed seed 1: 3 joiners',
        'failed seed 2: 3 joiners',
        'finished 0, failed 2',
      ]);
    });
  });
}

/// E03-REQ-30: matches at a table whose joiners drop and rejoin at random.
void dropTests() {
  group('E03-REQ-30 the runner plays tables with random drops', () {
    /// The sums of the drops, the stand-ins and the rejoins of [lines].
    List<int> countsOf(Iterable<String> lines) {
      final counts = [0, 0, 0];
      for (final line in lines) {
        final found = dropMatchLine.firstMatch(line);
        expect(found, isNotNull, reason: line);
        for (var i = 0; i < counts.length; i++) {
          final count = int.parse(found![6 + i]!);
          counts[i] += count;
          // A dropped player gets at most one stand-in bot and comes back
          // at most one time.
          if (i > 0) expect(count, lessThanOrEqualTo(int.parse(found[6]!)));
        }
      }
      return counts;
    }

    test('simulate --matches 4 --seed 1 --joiners 3 --drops 30: one line '
        'for each match that ends with the counts, and "finished 4, '
        'failed 0"; the counts are above 0; the same arguments print the '
        'same text', () async {
      const arguments = [
        '--matches',
        '4',
        '--seed',
        '1',
        '--joiners',
        '3',
        '--drops',
        '30',
      ];
      final result = await run(arguments);

      expect(result.err, isEmpty);
      expect(result.out, isNot(contains('failed,')));
      expect(result.exitCode, 0);
      final lines = result.lines;
      expect(lines, hasLength(5));
      for (var match = 0; match < 4; match++) {
        final found = dropMatchLine.firstMatch(lines[match]);
        expect(found, isNotNull, reason: lines[match]);
        expect(found![1], '$match');
        expect(found[2], '${1 + match}');
        final totals = [int.parse(found[3]!), int.parse(found[4]!)];
        expect(totals[0] >= 1000 || totals[1] >= 1000, isTrue);
      }
      expect(lines.last, 'finished 4, failed 0');
      expect(countsOf(lines.take(4)), everyElement(greaterThan(0)));

      expect((await run(arguments)).out, result.out);
    });

    for (final joiners in [1, 2]) {
      test('--joiners $joiners --drops 100: tables with bots finish their '
          'matches', () async {
        final arguments = [
          '--matches=6',
          '--seed=5',
          '--target=300',
          '--joiners=$joiners',
          '--drops=100',
        ];
        final result = await run(arguments);
        expect(result.err, isEmpty);
        expect(result.out, isNot(contains('failed,')));
        expect(result.exitCode, 0);
        expect(result.lines.last, 'finished 6, failed 0');
        expect(countsOf(result.lines.take(6)), everyElement(greaterThan(0)));
        expect((await run(arguments)).out, result.out);
      });
    }

    test('a run with no --drops prints no counts', () async {
      final result = await run(['--matches', '2', '--joiners', '3']);
      expect(result.exitCode, 0);
      expect(result.lines.take(2), everyElement(matches(matchLine)));
      expect(result.out, isNot(contains('drops')));
    });

    for (final arguments in [
      ['--drops', '20'],
      ['--matches', '2', '--drops', '20'],
      ['--team-a', 'heuristic', '--drops', '20'],
      ['--joiners', '3', '--drops', '0'],
      ['--joiners', '3', '--drops', '1001'],
      ['--joiners', '3', '--drops', '-1'],
      ['--joiners', '3', '--drops', 'some'],
      ['--joiners', '3', '--drops', '1.5'],
      ['--joiners', '3', '--drops'],
      ['--joiners', '3', '--drops', '20', '--drops', '30'],
    ]) {
      test('bad arguments $arguments: usage text, exit code 64', () async {
        final result = await run(arguments);
        expect(result.exitCode, 64);
        expect(result.out, isEmpty);
        expect(result.err, contains('Usage: dart run tichu_table:simulate'));
        expect(result.err.split('\n').first, contains('--drops'));
      });
    }

    test('the bounds 1 and 1000 are values of --drops, and the usage text '
        'names the option', () async {
      for (final drops in ['1', '1000']) {
        final result = await run([
          '--matches',
          '1',
          '--target',
          '100',
          '--joiners',
          '2',
          '--drops',
          drops,
        ]);
        expect(result.exitCode, 0, reason: '$drops: ${result.out}');
        expect(result.lines.first, matches(dropMatchLine));
      }
      final help = await run(['--help']);
      expect(help.exitCode, 0);
      expect(help.out, contains('--drops <n>'));
    });

    test('INV-4: a connected joiner that loses a snapshot: the match '
        'fails, because its session differs from the host', () async {
      var wrapped = 0;
      var lost = false;
      const arguments = [
        '--matches',
        '2',
        '--seed',
        '7',
        '--target',
        '300',
        '--joiners',
        '3',
        '--drops',
        '10',
      ];
      final result = await run(
        arguments,
        // In the first match the second joiner loses one table snapshot
        // with no break of its link.
        joinerLink: (link) => ++wrapped == 2
            ? TamperedLink(link, (number, message) {
                if (lost ||
                    number < 30 ||
                    TableMessage.fromBytes(message) is! SnapshotMessage) {
                  return message;
                }
                lost = true;
                return null;
              })
            : link,
      );

      expect(lost, isTrue);
      expect(result.exitCode, 1);
      final lines = result.lines;
      expect(lines, hasLength(4));
      expect(
        lines[0],
        matches(
          RegExp(
            r'^match 0 seed 7: failed, seat 2 shows the state version '
            r'\d+, and the host has the state version \d+$',
          ),
        ),
      );
      expect(lines[1], matches(dropMatchLine));
      expect(lines[2], 'failed seed 7: 3 joiners');
      expect(lines[3], 'finished 1, failed 1');
      // The other match is the match of a run with no failure.
      final clean = await run(arguments);
      expect(clean.exitCode, 0);
      expect(lines[1], clean.lines[1]);
    });

    test('INV-4: a connected joiner that loses the snapshot before a '
        'change of a holder: the match fails, because its session passes '
        'over a state version with no break of its link', () async {
      var wrapped = 0;
      final result = await run(
        [
          '--matches',
          '1',
          '--seed',
          '7',
          '--target',
          '300',
          '--joiners',
          '3',
          '--drops',
          '300',
        ],
        // Another joiner drops at the state version 7. The first joiner
        // loses that snapshot and gets the next one, with the waiting seat,
        // before the link is idle.
        joinerLink: (link) => ++wrapped == 1
            ? TamperedLink(
                link,
                (number, message) => switch (TableMessage.fromBytes(message)) {
                  SnapshotMessage(:final snapshot)
                      when snapshot.stateVersion == 7 =>
                    null,
                  _ => message,
                },
              )
            : link,
      );

      expect(result.exitCode, 1);
      expect(result.lines, [
        'match 0 seed 7: failed, seat 1 shows the state version 8, and its '
            'next one is the state version 7',
        'failed seed 7: 3 joiners',
        'finished 0, failed 1',
      ]);
    });

    test('--drops 1000, a drop after each snapshot: no joiner drops while '
        'it is away, and the matches finish', () async {
      final result = await run([
        '--matches',
        '2',
        '--seed',
        '5',
        '--target',
        '300',
        '--joiners',
        '3',
        '--drops',
        '1000',
      ]);
      expect(result.err, isEmpty);
      expect(result.out, isNot(contains('failed,')));
      expect(result.exitCode, 0);
      expect(countsOf(result.lines.take(2)), everyElement(greaterThan(0)));
    });

    test('a table that does not reach the end of its match: the match '
        'fails', () async {
      var wrapped = 0;
      final result = await run(
        ['--matches', '2', '--target', '300', '--joiners', '3', '--drops', '5'],
        // The first joiner of the first match gets no answer of the host:
        // its moves wait, and the table waits for its seat.
        joinerLink: (link) => ++wrapped == 1
            ? TamperedLink(
                link,
                (number, message) =>
                    TableMessage.fromBytes(message) is Answer ? null : message,
              )
            : link,
        stallLimit: const Duration(milliseconds: 200),
      );
      expect(result.exitCode, 1);
      expect(result.lines, [
        startsWith(
          'match 0 seed 1: failed, no new state version after the state '
          'version ',
        ),
        matches(dropMatchLine),
        'failed seed 1: 3 joiners',
        'finished 1, failed 1',
      ]);
    });
  });
}

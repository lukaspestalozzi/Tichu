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
}) async {
  final out = StringBuffer();
  final err = StringBuffer();
  final exitCode = await simulate(
    arguments,
    out: out,
    err: err,
    botFactory: botFactory,
    maxRounds: maxRounds,
  );
  return Run(exitCode, out.toString(), err.toString());
}

final RegExp matchLine = RegExp(
  r'^match (\d+) seed (-?\d+): (-?\d+):(-?\d+) in (\d+) rounds$',
);

void main() {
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

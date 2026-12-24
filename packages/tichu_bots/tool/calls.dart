// Counts the Tichu calls of bots and what became of them: how often each
// seat calls, how often the call is made, how often a seat finishes first
// with no call, and who finished first when a call failed.
//
//   dart run packages/tichu_bots/tool/calls.dart heuristic search:40 \
//       --rounds 2000 --seed 1 --jobs 4
//
// With 2 bots the first one plays the seats 0 and 2. With 4 bots each one
// plays the seat of its place: `calls A P B B` shows the calls of A with P
// as its partner. Every round is the first round of a match, as in the
// duel tool, and the same seeds give the same deals for every line-up: so
// 2 runs that differ in one seat compare that seat on the same deals.
import 'dart:io';
import 'dart:isolate';

import 'package:tichu_engine/tichu_engine.dart';

import 'duel.dart';

/// The counts of one seat. See [names] for the entries.
const int _rounds = 0,
    _grand = 1,
    _grandMade = 2,
    _tichu = 3,
    _tichuMade = 4,
    _firstNoCall = 5,
    _first = 6,
    _lostToPartner = 7,
    _lostToOpponent = 8,
    _doubleWin = 9,
    _score = 10,
    _callPoints = 11,
    _partnerCalled = 12,
    _partnerMade = 13,
    _opponentCalled = 14,
    _opponentMade = 15,
    _size = 16;

Future<void> main(List<String> arguments) async {
  final names = <String>[];
  var rounds = 1000;
  var seed = 1;
  var jobs = Platform.numberOfProcessors;
  for (var i = 0; i < arguments.length; i++) {
    switch (arguments[i]) {
      case '--rounds':
        rounds = int.parse(arguments[++i]);
      case '--seed':
        seed = int.parse(arguments[++i]);
      case '--jobs':
        jobs = int.parse(arguments[++i]);
      default:
        names.add(arguments[i]);
    }
  }
  if (names.length == 2) names.addAll([names[0], names[1]]);
  if (names.length != 4 || rounds < 1 || jobs < 1) {
    stderr.writeln(
      'Usage: calls <bot of the seats 0 and 2> <bot of the seats 1 and 3> '
      '[--rounds <rounds>] [--seed <first>] [--jobs <isolates>]\n'
      '       calls <seat 0> <seat 1> <seat 2> <seat 3> ...',
    );
    exitCode = 64;
    return;
  }
  for (final name in names) {
    botOf(name, 0);
  }
  final parts = await Future.wait([
    for (var job = 0; job < jobs; job++)
      Isolate.run(() async {
        final counts = [
          for (var seat = 0; seat < seatCount; seat++)
            List<int>.filled(_size, 0),
        ];
        for (var round = job; round < rounds; round += jobs) {
          final state = await playRoundToEnd(seed + round, [
            for (var seat = 0; seat < seatCount; seat++)
              botOf(names[seat], (seed + round) * 4 + seat),
          ]);
          count(state, counts);
        }
        return counts;
      }),
  ]);
  stdout.writeln('${names.join(' / ')}, seeds $seed to ${seed + rounds - 1}');
  for (var seat = 0; seat < seatCount; seat++) {
    final sum = List<int>.filled(_size, 0);
    for (final part in parts) {
      for (var i = 0; i < _size; i++) {
        sum[i] += part[seat][i];
      }
    }
    stdout.writeln('seat $seat, ${names[seat]}:\n${lineOf(sum)}');
  }
}

/// Adds the round that ended in [state] to the [counts] of each seat.
void count(GameState state, List<List<int>> counts) {
  final result = state.result!;
  final first = state.finishOrder.first;
  for (var seat = 0; seat < seatCount; seat++) {
    final own = counts[seat];
    final call = state.calls[seat];
    final team = teamOf(seat);
    own[_rounds]++;
    own[_score] += result.score[team] - result.score[1 - team];
    own[_callPoints] += result.callPoints[team];
    if (first == seat) own[_first]++;
    if (result.doubleVictory && teamOf(first) == team) own[_doubleWin]++;
    if (call == TichuCall.none) {
      if (first == seat) own[_firstNoCall]++;
    } else {
      own[call == TichuCall.grandTichu ? _grand : _tichu]++;
      if (first == seat) {
        own[call == TichuCall.grandTichu ? _grandMade : _tichuMade]++;
      } else {
        own[first == partnerOf(seat) ? _lostToPartner : _lostToOpponent]++;
      }
    }
    for (var other = 0; other < seatCount; other++) {
      if (other == seat || state.calls[other] == TichuCall.none) continue;
      final partner = other == partnerOf(seat);
      own[partner ? _partnerCalled : _opponentCalled]++;
      if (first == other) own[partner ? _partnerMade : _opponentMade]++;
    }
  }
}

/// The counts [sum] of one seat as text.
String lineOf(List<int> sum) {
  final rounds = sum[_rounds];
  String share(int part, int whole) =>
      whole == 0 ? '-' : '${(100 * part / whole).toStringAsFixed(1)} %';
  String perRound(int value) => (value / rounds).toStringAsFixed(1);
  return '  Grand Tichu: called ${share(sum[_grand], rounds)} of the rounds, '
      'made ${share(sum[_grandMade], sum[_grand])}\n'
      '  Tichu: called ${share(sum[_tichu], rounds)}, '
      'made ${share(sum[_tichuMade], sum[_tichu])}\n'
      '  first with no call: ${share(sum[_firstNoCall], rounds)}, '
      'first: ${share(sum[_first], rounds)}\n'
      '  a call of the seat failed: '
      '${sum[_lostToPartner]} times the partner was first, '
      '${sum[_lostToOpponent]} times an opponent\n'
      '  calls of the partner made: '
      '${share(sum[_partnerMade], sum[_partnerCalled])} '
      'of ${sum[_partnerCalled]}, calls of the opponents made: '
      '${share(sum[_opponentMade], sum[_opponentCalled])} '
      'of ${sum[_opponentCalled]}\n'
      '  double wins of the team: ${share(sum[_doubleWin], rounds)}, '
      'points of a round, team less opponents: ${perRound(sum[_score])}, '
      'call points of the team: ${perRound(sum[_callPoints])}';
}

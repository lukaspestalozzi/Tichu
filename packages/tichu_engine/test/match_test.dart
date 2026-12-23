import 'package:test/test.dart';
import 'package:tichu_engine/tichu_engine.dart';

import 'helpers.dart';

/// A position one play before the end of a round, with a target of 300.
///
/// Seat 2 plays its last card and finishes third. The round then scores 15
/// points for team 0 (the King of seat 0 and the Five in the hand of the
/// last seat) and 10 points for team 1 (the King of seat 1).
GameState lastPlay({required List<int> totals, int seed = 5}) =>
    playing(
      hands: ['', '', '4j', '5j 6j'],
      turn: 2,
      finishOrder: [0, 1],
      won: ['Kj', 'Ks', '', ''],
    ).copyWith(
      setup: MatchSetup(seed: seed, targetPoints: 300),
      totals: totals,
    );

/// The state after the round of [lastPlay] is scored.
GameState scored({required List<int> totals, int seed = 5}) =>
    accept(lastPlay(totals: totals, seed: seed), 2, play('4j'));

/// Sends `StartNextRound` for every seat in [seats].
GameState ready(GameState state, List<int> seats) {
  for (final seat in seats) {
    state = accept(state, seat, const StartNextRound());
  }
  return state;
}

void main() {
  group('E01-REQ-18 match end', () {
    test('a total at the target ends the match: 310 to 250', () {
      final state = scored(totals: [295, 240]);
      expect(state.totals, [310, 250]);
      expect(state.phase, Phase.matchEnd);
      expect(state.winningTeam, 0);
      expect(state.result!.cardPoints, [15, 10]);
      expect(viewFor(state, 1).phase, Phase.matchEnd);
      expect(viewFor(state, 1).winningTeam, 0);
    });

    test('the higher total wins when both teams reach the target', () {
      final state = scored(totals: [290, 400]);
      expect(state.totals, [305, 410]);
      expect(state.phase, Phase.matchEnd);
      expect(state.winningTeam, 1);
    });

    test('a total exactly at the target is enough', () {
      final state = scored(totals: [285, 100]);
      expect(state.totals, [300, 110]);
      expect(state.phase, Phase.matchEnd);
      expect(state.winningTeam, 0);
    });

    test('equal totals at the target: the match goes on', () {
      var state = scored(totals: [285, 290]);
      expect(state.totals, [300, 300]);
      expect(state.phase, Phase.roundEnd);
      expect(state.winningTeam, isNull);
      state = ready(state, [0, 1, 2, 3]);
      expect(state.phase, Phase.grandTichu);
      expect(state.roundIndex, 1);
      expect(state.totals, [300, 300]);
    });

    test('below the target: the round ends and the match goes on', () {
      final state = scored(totals: [235, 110]);
      expect(state.totals, [250, 120]);
      expect(state.phase, Phase.roundEnd);
      expect(state.winningTeam, isNull);
      expect(seatsToAct(state), [0, 1, 2, 3]);
      for (var seat = 0; seat < seatCount; seat++) {
        expect(legalMoves(state, seat), [const StartNextRound()]);
        expect(fallbackMove(state, seat), const StartNextRound());
      }
    });

    test('the match has no legal move after its end', () {
      final state = scored(totals: [295, 240]);
      expect(seatsToAct(state), isEmpty);
      for (var seat = 0; seat < seatCount; seat++) {
        expect(legalMoves(state, seat), isEmpty);
        expect(legalMovesInView(viewFor(state, seat)), isEmpty);
        expect(() => fallbackMove(state, seat), throwsArgumentError);
        for (final move in [
          const StartNextRound(),
          const Pass(),
          const CallTichu(),
          const GrandTichuDecision(false),
          const GiveDragonTrick(1),
          play('5j'),
          ExchangeCards(cs('5j 6j 4j')),
        ]) {
          expect(reject(state, seat, move), RejectReason.wrongPhase);
        }
      }
    });
  });

  group('E01-REQ-18 next round', () {
    test('the next round starts when all 4 seats are ready', () {
      var state = scored(totals: [235, 110]);
      final result = state.result;

      state = ready(state, [2]);
      expect(state.phase, Phase.roundEnd);
      expect(state.readyForNextRound, [false, false, true, false]);
      expect(seatsToAct(state), [0, 1, 3]);
      expect(legalMoves(state, 2), isEmpty);
      expect(viewFor(state, 0).readyForNextRound, [false, false, true, false]);
      expect(viewFor(state, 0).seatsToAct, [0, 1, 3]);
      expect(() => fallbackMove(state, 2), throwsArgumentError);

      state = ready(state, [0, 3]);
      expect(state.phase, Phase.roundEnd);
      expect(state.roundIndex, 0);
      expect(seatsToAct(state), [1]);

      state = ready(state, [1]);
      expect(state.phase, Phase.grandTichu);
      expect(state.roundIndex, 1);
      expect(state.totals, [250, 120]);
      expect(state.setup, const MatchSetup(seed: 5, targetPoints: 300));
      // The result of the last round stays until the next score.
      expect(state.result, result);
      // So do the finished rounds.
      expect(state.rounds.single.score, [15, 10]);
      expect(viewFor(state, 3).rounds, state.rounds);
      // All else is as in a new round.
      expect([for (final hand in state.hands) hand.length], [8, 8, 8, 8]);
      expect(allCards(state).toSet(), hasLength(32));
      expect(state.readyForNextRound, [false, false, false, false]);
      expect(state.grandTichuDecided, [false, false, false, false]);
      expect(state.calls, everyElement(TichuCall.none));
      expect(state.exchanges, everyElement(isNull));
      expect(state.won, everyElement(isEmpty));
      expect(state.trick, isEmpty);
      expect(state.passes, isEmpty);
      expect(state.finishOrder, isEmpty);
      expect(state.turn, isNull);
      expect(state.wish, isNull);
      expect(seatsToAct(state), [0, 1, 2, 3]);
    });

    test('a seat is ready only once', () {
      final state = ready(scored(totals: [235, 110]), [1]);
      expect(
        reject(state, 1, const StartNextRound()),
        RejectReason.alreadyReady,
      );
      expect(apply(state, 4, const StartNextRound()), isA<Rejected>());
    });

    test('StartNextRound in another phase: wrongPhase', () {
      // Grand Tichu, exchange, playing.
      var state = newGame(const MatchSetup(seed: 1));
      expect(reject(state, 0, const StartNextRound()), RejectReason.wrongPhase);
      state = dealAll(state);
      expect(reject(state, 0, const StartNextRound()), RejectReason.wrongPhase);
      state = exchangeAll(state);
      expect(state.phase, Phase.playing);
      expect(reject(state, 0, const StartNextRound()), RejectReason.wrongPhase);
      // Dragon gift.
      final gift = playing(
        hands: ['2j', '3j', '4j', '5j'],
        turn: 0,
        trick: [TrickPlay(0, combo('Dra'))],
        passes: [1, 2, 3],
      ).copyWith(phase: Phase.dragonGift);
      expect(reject(gift, 0, const StartNextRound()), RejectReason.wrongPhase);
      // Match end.
      final end = scored(totals: [295, 240]);
      expect(reject(end, 0, const StartNextRound()), RejectReason.wrongPhase);
    });

    test('every round of a match has its own deal, the same for a seed', () {
      GameState roundStart(int seed, int rounds) {
        var state = scored(totals: [0, 0], seed: seed);
        for (var round = 1; round < rounds; round++) {
          state = ready(state, [0, 1, 2, 3]);
          while (state.phase != Phase.roundEnd) {
            final seat = seatsToAct(state).first;
            state = accept(state, seat, fallbackMove(state, seat));
          }
        }
        return dealAll(ready(state, [3, 2, 1, 0]));
      }

      final round1 = roundStart(5, 1);
      final round2 = roundStart(5, 2);
      expect(round1.roundIndex, 1);
      expect(round2.roundIndex, 2);
      expect(allCards(round1).toSet(), hasLength(56));
      expect(round1.hands, isNot(round2.hands));
      expect(
        round1.hands,
        isNot(dealAll(newGame(const MatchSetup(seed: 5))).hands),
      );
      expect(roundStart(5, 1).hands, round1.hands);
      expect(roundStart(6, 1).hands, isNot(round1.hands));
    });

    test('apply does not change a state at the end of a round', () {
      final state = scored(totals: [235, 110]);
      final text = state.toString();
      final next = ready(state, [0, 1, 2, 3]);
      expect(state.toString(), text);
      expect(next, isNot(state));
      expect(() => next.readyForNextRound[0] = true, throwsUnsupportedError);
      expect(
        () => ready(state, [0]).readyForNextRound[1] = true,
        throwsUnsupportedError,
      );
    });
  });

  test('a match of fallback moves runs to its end', () {
    for (final seed in [1, 2, 3]) {
      var state = newGame(MatchSetup(seed: seed));
      var expected = [0, 0];
      var rounds = 0;
      var moves = 0;
      while (state.phase != Phase.matchEnd) {
        expect(++moves, lessThan(20000), reason: 'seed $seed');
        final seat = seatsToAct(state).first;
        final next = accept(state, seat, fallbackMove(state, seat));
        final wasScored =
            state.phase != Phase.roundEnd &&
            (next.phase == Phase.roundEnd || next.phase == Phase.matchEnd);
        if (wasScored) {
          expect(next.roundIndex, rounds, reason: 'seed $seed');
          rounds++;
          final score = next.result!.score;
          expected = [expected[0] + score[0], expected[1] + score[1]];
          expect(next.totals, expected, reason: 'seed $seed');
        }
        state = next;
      }
      // Nobody calls, so each round adds 100 or 200 points.
      expect(rounds, inInclusiveRange(5, 20));
      expect(state.roundIndex, rounds - 1);
      final winner = state.winningTeam!;
      expect(state.totals[winner], greaterThanOrEqualTo(1000));
      expect(state.totals[winner], greaterThan(state.totals[1 - winner]));
    }
  });

  test('legalMovesInView equals legalMoves for every seat in every state of '
      '200 random rounds', () {
    const wanted = 200;
    var rounds = 0;
    var states = 0;
    var optionalMoves = 0;
    final phases = <Phase>{};
    for (var seed = 0; rounds < wanted; seed++) {
      final rng = Rng(seed + 4711);
      var state = newGame(MatchSetup(seed: seed, targetPoints: 300));
      while (true) {
        final legal = [
          for (var seat = 0; seat < seatCount; seat++) legalMoves(state, seat),
        ];
        for (var seat = 0; seat < seatCount; seat++) {
          final inView = legalMovesInView(viewFor(state, seat));
          // Compare the lists directly: the matcher of `expect` is slow on
          // the 2,184 moves of an exchange.
          var equal = inView.length == legal[seat].length;
          for (var i = 0; equal && i < inView.length; i++) {
            equal = inView[i] == legal[seat][i];
          }
          if (!equal) {
            fail(
              'seed $seed, round ${state.roundIndex}, seat $seat, '
              '${state.phase.name}: $inView is not ${legal[seat]}',
            );
          }
        }
        states++;
        phases.add(state.phase);
        if (state.phase == Phase.matchEnd || rounds >= wanted) break;

        // A random listed move: mostly from a seat that must act, now and
        // then an optional move. Few calls, so that the match ends.
        final actors = seatsToAct(state);
        var seat = actors[rng.nextInt(actors.length)];
        final optional = [
          for (var s = 0; s < seatCount; s++)
            if (!actors.contains(s) && legal[s].isNotEmpty) s,
        ];
        if (optional.isNotEmpty && rng.nextInt(6) == 0) {
          seat = optional[rng.nextInt(optional.length)];
          optionalMoves++;
        }
        var move = legal[seat][rng.nextInt(legal[seat].length)];
        final isCall =
            move is CallTichu || move == const GrandTichuDecision(true);
        if (isCall && rng.nextInt(8) != 0) {
          if (!actors.contains(seat)) continue;
          final others = [
            for (final other in legal[seat])
              if (other is! CallTichu &&
                  other != const GrandTichuDecision(true))
                other,
          ];
          move = others[rng.nextInt(others.length)];
        }
        final next = accept(state, seat, move);
        if (state.phase != Phase.roundEnd &&
            (next.phase == Phase.roundEnd || next.phase == Phase.matchEnd)) {
          rounds++;
        }
        state = next;
      }
    }
    expect(rounds, wanted);
    expect(states, greaterThan(10000));
    expect(optionalMoves, greaterThan(100));
    expect(phases, containsAll(Phase.values));
  });
}

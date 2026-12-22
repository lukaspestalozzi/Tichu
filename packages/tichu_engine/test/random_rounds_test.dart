import 'package:test/test.dart';
import 'package:tichu_engine/tichu_engine.dart';

import 'helpers.dart';

/// Number of random rounds (E01-REQ-15, E01-REQ-16).
const int rounds = 1000;

/// No round needs more moves: 4 answers, 4 exchanges, 4 calls, and at most
/// 56 plays with at most 3 passes and 1 gift for each play.
const int maxMoves = 400;

/// What the random rounds met, to prove that the test reaches the rare
/// rules.
class Coverage {
  final reasons = <RejectReason, int>{};
  int moves = 0;
  int illegalProposals = 0;
  int legalProposals = 0;
  int listedMovesApplied = 0;
  int exactChecks = 0;
  int doubleVictories = 0;
  int dragonGifts = 0;
  int bombsOutOfTurn = 0;
  int dogLeads = 0;
  int wishes = 0;
  int wishesFulfilled = 0;
  int callsWon = 0;
  int callsLost = 0;
  int phoenixChoices = 0;
}

void main() {
  test('1,000 random rounds: every illegal proposal is rejected, every listed '
      'move is accepted, every round reaches roundEnd', () {
    final coverage = Coverage();
    for (var seed = 0; seed < rounds; seed++) {
      // Every round applies every listed move of every seat in every state.
      playRandomRound(seed, coverage, exhaustive: true);
    }

    // Every reason code was returned at least once.
    for (final reason in RejectReason.values) {
      expect(coverage.reasons[reason] ?? 0, greaterThan(0), reason: '$reason');
    }
    expect(coverage.illegalProposals, greaterThanOrEqualTo(coverage.moves));
    expect(coverage.legalProposals, greaterThan(1000));
    expect(coverage.listedMovesApplied, greaterThan(1000000));
    expect(coverage.doubleVictories, greaterThan(10));
    expect(coverage.dragonGifts, greaterThan(10));
    expect(coverage.bombsOutOfTurn, greaterThan(10));
    expect(coverage.dogLeads, greaterThan(10));
    expect(coverage.wishes, greaterThan(10));
    expect(coverage.wishesFulfilled, greaterThan(10));
    expect(coverage.callsWon, greaterThan(10));
    expect(coverage.callsLost, greaterThan(10));
    expect(coverage.phoenixChoices, greaterThan(0));
  }, timeout: const Timeout(Duration(minutes: 10)));

  test('a random round repeats from its seed', () {
    for (final seed in [0, 1, 2, 999, 123456789]) {
      final first = playRandomRound(seed, Coverage(), exhaustive: false);
      final second = playRandomRound(seed, Coverage(), exhaustive: false);
      expect(second, first);
      expect(second.hashCode, first.hashCode);
    }
  });

  test('E01-REQ-16: 1,000 rounds of fallback moves reach roundEnd', () {
    for (var seed = 0; seed < 1000; seed++) {
      var state = newGame(MatchSetup(seed: seed));
      var moves = 0;
      while (state.phase != Phase.roundEnd) {
        expect(++moves, lessThan(maxMoves), reason: 'seed $seed');
        final seat = seatsToAct(state).first;
        final move = fallbackMove(state, seat);
        expect(legalMoves(state, seat), contains(move), reason: 'seed $seed');
        state = accept(state, seat, move);
      }
      checkRoundEnd(state, seed);
      // Nobody calls, so the totals are the card points.
      expect(state.totals, state.result!.cardPoints);
    }
  });
}

/// The moves that name no card.
const List<Move> _simpleMoves = [
  Pass(),
  CallTichu(),
  GrandTichuDecision(false),
  GrandTichuDecision(true),
  GiveDragonTrick(0),
  GiveDragonTrick(1),
  GiveDragonTrick(2),
  GiveDragonTrick(3),
  StartNextRound(),
];

/// Plays one round with random listed moves and returns the last state.
///
/// Before each move the function proposes at least one move that
/// [legalMoves] does not list, and checks the rejection and the state.
GameState playRandomRound(
  int seed,
  Coverage coverage, {
  required bool exhaustive,
}) {
  final rng = Rng(seed + 77);
  var state = newGame(MatchSetup(seed: seed));
  var moves = 0;
  while (state.phase != Phase.roundEnd) {
    final where = 'seed $seed, move $moves';
    expect(++moves, lessThan(maxMoves), reason: where);
    checkCards(state, where);
    final snapshot = state.toString();
    final legal = [
      for (var seat = 0; seat < seatCount; seat++) legalMoves(state, seat),
    ];
    final actors = seatsToAct(state);
    expect(actors, isNotEmpty, reason: where);

    // A seat that must act has a legal move, and the fallback move is one.
    for (final seat in actors) {
      final fallback = fallbackMove(state, seat);
      expect(legal[seat], contains(fallback), reason: where);
      expect(apply(state, seat, fallback), isA<Accepted>(), reason: where);
    }
    // A seat that need not act has optional moves only.
    for (var seat = 0; seat < seatCount; seat++) {
      if (actors.contains(seat)) continue;
      for (final move in legal[seat]) {
        final isBomb = move is PlayCards && classify(move.cards)!.isBomb;
        expect(move is CallTichu || isBomb, isTrue, reason: '$where: $move');
      }
    }

    // E01-REQ-15: illegal proposals. A proposal that happens to be listed
    // must be accepted instead.
    var rejections = 0;
    for (var attempt = 0; rejections == 0 || attempt < 3; attempt++) {
      var (seat, proposal) = randomProposal(rng, state);
      if (attempt > 20) {
        // Never legal: the Dragon trick to the seat itself.
        (seat, proposal) = (0, const GiveDragonTrick(0));
      }
      final listed =
          seat >= 0 && seat < seatCount && legal[seat].contains(proposal);
      final result = apply(state, seat, proposal);
      if (listed) {
        expect(result, isA<Accepted>(), reason: '$where: $seat $proposal');
        coverage.legalProposals++;
      } else {
        expect(result, isA<Rejected>(), reason: '$where: $seat $proposal');
        final reason = (result as Rejected).reason;
        coverage.reasons[reason] = (coverage.reasons[reason] ?? 0) + 1;
        coverage.illegalProposals++;
        rejections++;
      }
    }
    expect(state.toString(), snapshot, reason: '$where: state changed');

    // INV-1: the engine accepts a move exactly when the list holds it. The
    // check covers every move with no cards and, in an exhaustive round,
    // every combination that a seat holds, with and without a wish.
    for (var seat = 0; seat < seatCount; seat++) {
      final candidates = <Move>[..._simpleMoves];
      if (exhaustive && state.phase != Phase.grandTichu) {
        for (final c in combinationsIn(state.hands[seat])) {
          final wish = 2 + rng.nextInt(13);
          candidates
            ..add(PlayCards(c.cards, phoenixAs: c.phoenixAs))
            ..add(PlayCards(c.cards, phoenixAs: c.phoenixAs, wish: wish));
        }
      }
      final listed = legal[seat].toSet();
      for (final move in candidates) {
        final result = apply(state, seat, move);
        expect(
          result is Accepted,
          listed.contains(move),
          reason: '$where: $seat $move gives $result',
        );
        coverage.exactChecks++;
      }
    }

    // E01-REQ-16: listed moves are accepted.
    for (var seat = 0; seat < seatCount; seat++) {
      final listed = legal[seat];
      if (listed.isEmpty) continue;
      if (exhaustive) {
        expect(listed.toSet(), hasLength(listed.length), reason: where);
        for (final move in listed) {
          expect(
            apply(state, seat, move),
            isA<Accepted>(),
            reason: '$where: $seat $move',
          );
        }
        coverage.listedMovesApplied += listed.length;
      } else {
        for (var i = 0; i < 2; i++) {
          final move = listed[rng.nextInt(listed.length)];
          expect(
            apply(state, seat, move),
            isA<Accepted>(),
            reason: '$where: $seat $move',
          );
          coverage.listedMovesApplied++;
        }
      }
    }

    // The move of the round: mostly from a seat that must act, now and then
    // an optional move (a Tichu call, a bomb out of turn).
    var seat = actors[rng.nextInt(actors.length)];
    var move = legal[seat][rng.nextInt(legal[seat].length)];
    final optional = [
      for (var s = 0; s < seatCount; s++)
        if (!actors.contains(s) && legal[s].isNotEmpty) s,
    ];
    if (optional.isNotEmpty && rng.nextInt(6) == 0) {
      final other = optional[rng.nextInt(optional.length)];
      final choice = legal[other][rng.nextInt(legal[other].length)];
      // Keep most hands free of a call, so that both outcomes show up.
      if (choice is! CallTichu || rng.nextInt(8) == 0) {
        seat = other;
        move = choice;
      }
    } else if (move is CallTichu && rng.nextInt(4) != 0) {
      continue;
    }
    final next = accept(state, seat, move);
    expect(state.toString(), snapshot, reason: '$where: state changed');
    note(coverage, state, seat, move, next);
    state = next;
    coverage.moves++;
  }
  checkCards(state, 'seed $seed, end');
  checkRoundEnd(state, seed);
  for (var seat = 0; seat < seatCount; seat++) {
    // After the score a seat can only start the next round, and only once.
    expect(legalMoves(state, seat), [const StartNextRound()]);
    final reason = reject(
      accept(state, seat, const StartNextRound()),
      seat,
      const StartNextRound(),
    );
    coverage.reasons[reason] = (coverage.reasons[reason] ?? 0) + 1;
    final call = state.calls[seat];
    if (call != TichuCall.none) {
      state.finishOrder.first == seat
          ? coverage.callsWon++
          : coverage.callsLost++;
    }
  }
  if (state.result!.doubleVictory) coverage.doubleVictories++;
  return state;
}

/// A move that is often illegal and often close to a legal one.
(int, Move) randomProposal(Rng rng, GameState state) {
  // Now and then a seat that does not exist.
  final seat = rng.nextInt(20) == 0 ? rng.nextInt(2) * 5 - 1 : rng.nextInt(4);
  final hand = seat < 0 || seat >= seatCount
      ? const <Card>[]
      : state.hands[seat];
  Card anyCard() => Card(rng.nextInt(Card.count));
  Card handCard() => hand.isEmpty ? anyCard() : hand[rng.nextInt(hand.length)];
  int? maybeRank(int oneIn) => rng.nextInt(oneIn) == 0 ? rng.nextInt(16) : null;

  switch (rng.nextInt(12)) {
    case 0:
      return (seat, const Pass());
    case 1:
      return (seat, const CallTichu());
    case 2:
      return (seat, GrandTichuDecision(rng.nextBool()));
    case 3:
      return (seat, GiveDragonTrick(rng.nextInt(6) - 1));
    case 4:
      // 3 cards of the hand, sometimes one twice, sometimes a foreign one.
      final cards = [handCard(), handCard(), handCard()];
      if (rng.nextInt(4) == 0) cards[rng.nextInt(3)] = anyCard();
      if (rng.nextInt(8) == 0) cards.removeLast();
      return (seat, ExchangeCards(cards));
    case 5:
    case 6:
      // A random set of cards of the hand.
      final size = 1 + rng.nextInt(rng.nextBool() ? 2 : 6);
      final cards = {for (var i = 0; i < size; i++) handCard()}.toList();
      if (rng.nextInt(6) == 0) cards.add(anyCard());
      return (
        seat,
        PlayCards(cards, phoenixAs: maybeRank(8), wish: maybeRank(8)),
      );
    default:
      // A real combination of the hand: legal as a lead, and often too
      // low, of the wrong type, out of turn or against the wish.
      final combinations = combinationsIn(hand);
      if (combinations.isEmpty) return (seat, PlayCards([anyCard()]));
      final c = combinations[rng.nextInt(combinations.length)];
      return (
        seat,
        PlayCards(
          c.cards,
          phoenixAs: rng.nextInt(10) == 0 ? maybeRank(1) : c.phoenixAs,
          wish: c.cards.contains(Card.mahJong) ? maybeRank(2) : maybeRank(12),
        ),
      );
  }
}

/// Counts the rare rules that one accepted move touched.
void note(
  Coverage coverage,
  GameState before,
  int seat,
  Move move,
  GameState after,
) {
  if (after.phase == Phase.dragonGift && before.phase == Phase.playing) {
    coverage.dragonGifts++;
  }
  if (move is! PlayCards) return;
  if (seat != before.turn) coverage.bombsOutOfTurn++;
  if (move.cards.contains(Card.dog)) coverage.dogLeads++;
  if (move.wish != null) coverage.wishes++;
  if (move.phoenixAs != null) coverage.phoenixChoices++;
  if (before.wish != null && after.wish == null) coverage.wishesFulfilled++;
}

/// The cards of a state are the 56 cards of the deck, each one once. Before
/// the second deal the hands hold 32 of them.
void checkCards(GameState state, String where) {
  final cards = allCards(state);
  final expected = state.phase == Phase.grandTichu ? 32 : 56;
  expect(cards, hasLength(expected), reason: where);
  expect(cards.toSet(), hasLength(expected), reason: where);
  if (expected == 56) expect(pointsOf(cards), 100, reason: where);
  if (state.phase == Phase.playing) {
    expect(state.hands[state.turn!], isNotEmpty, reason: where);
  }
}

/// The score of a finished round, computed again from the last state.
void checkRoundEnd(GameState state, int seed) {
  final where = 'seed $seed';
  final result = state.result!;
  final order = state.finishOrder;
  expect(state.trick, isEmpty, reason: where);
  expect(state.turn, isNull, reason: where);
  // No seat is ready for the next round yet.
  expect(seatsToAct(state), [0, 1, 2, 3], reason: where);

  final first = order.first;
  if (result.doubleVictory) {
    expect(order, hasLength(2), reason: where);
    expect(teamOf(order[0]), teamOf(order[1]), reason: where);
    expect(result.cardPoints[teamOf(first)], 200, reason: where);
    expect(result.cardPoints[1 - teamOf(first)], 0, reason: where);
  } else {
    expect(order, hasLength(3), reason: where);
    expect(order.toSet(), hasLength(3), reason: where);
    final last = [0, 1, 2, 3].firstWhere((seat) => !order.contains(seat));
    for (final seat in order) {
      expect(state.hands[seat], isEmpty, reason: where);
    }
    expect(state.hands[last], isNotEmpty, reason: where);
    // 100 card points in each round.
    expect(result.cardPoints[0] + result.cardPoints[1], 100, reason: where);
    final expected = [0, 0];
    for (var seat = 0; seat < seatCount; seat++) {
      final team = teamOf(seat == last ? first : seat);
      expected[team] += pointsOf(state.won[seat]);
    }
    expected[1 - teamOf(last)] += pointsOf(state.hands[last]);
    expect(result.cardPoints, expected, reason: where);
  }
  final calls = [0, 0];
  for (var seat = 0; seat < seatCount; seat++) {
    final points = state.calls[seat].points;
    calls[teamOf(seat)] += seat == first ? points : -points;
  }
  expect(result.callPoints, calls, reason: where);
  expect(state.totals, result.score, reason: where);
}

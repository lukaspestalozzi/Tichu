import 'package:test/test.dart';
import 'package:tichu_engine/tichu_engine.dart';

import 'helpers.dart';

/// Every card that the view shows, except the cards that the seat gave away
/// itself.
Set<Card> shownCards(SeatView view) => {
  ...view.hand,
  ...?view.received,
  for (final play in view.trick) ...play.combination.cards,
  for (final pile in view.won) ...pile,
};

void main() {
  group('E01-REQ-17 seat view', () {
    // A round in its middle: every seat has played, a trick is open.
    late GameState state;

    setUp(() {
      state = exchangeAll(dealAll(newGame(const MatchSetup(seed: 1))));
      for (var step = 0; step < 200; step++) {
        final played = state.hands.where((hand) => hand.length < 12);
        if (played.length == 4 &&
            state.phase == Phase.playing &&
            state.trick.isNotEmpty) {
          break;
        }
        final seat = seatsToAct(state).single;
        // Lead and follow with the weakest legal play, so that cards go.
        final plays = legalMoves(state, seat).whereType<PlayCards>().toList();
        state = accept(
          state,
          seat,
          plays.isEmpty ? fallbackMove(state, seat) : plays.first,
        );
      }
      expect(state.phase, Phase.playing);
      expect(state.trick, isNotEmpty);
    });

    test('holds the own hand and the card counts of the others', () {
      final view = viewFor(state, 0);
      expect(view.seat, 0);
      expect(view.hand, state.hands[0]);
      expect(view.cardCounts, [for (final hand in state.hands) hand.length]);
      expect(view.phase, Phase.playing);
      expect(view.turn, state.turn);
      expect(view.seatsToAct, seatsToAct(state));
      expect(view.trick, state.trick);
      expect(view.passes, state.passes);
      expect(view.won, state.won);
      expect(view.calls, state.calls);
      expect(view.wish, state.wish);
      expect(view.finishOrder, state.finishOrder);
      expect(view.totals, state.totals);
      expect(view.targetPoints, 1000);
      expect(view.roundIndex, 0);
      expect(view.result, isNull);
    });

    test('holds no hand card of another seat', () {
      for (var seat = 0; seat < 4; seat++) {
        final shown = shownCards(viewFor(state, seat));
        for (var other = 0; other < 4; other++) {
          if (other == seat) continue;
          expect(state.hands[other], isNotEmpty);
          expect(
            shown.intersection(state.hands[other].toSet()),
            isEmpty,
            reason: 'view of seat $seat shows cards of seat $other',
          );
        }
      }
    });

    test('holds the exchange cards of the seat', () {
      final view = viewFor(state, 0);
      expect(view.given, state.exchanges[0]);
      expect(view.exchanged, [true, true, true, true]);
      // From the next seat, the partner and the previous seat.
      expect(view.received, [
        state.exchanges[1]![2],
        state.exchanges[2]![1],
        state.exchanges[3]![0],
      ]);
      // What seat 0 gave, the others got.
      expect(viewFor(state, 1).received![2], view.given![0]);
      expect(viewFor(state, 2).received![1], view.given![1]);
      expect(viewFor(state, 3).received![0], view.given![2]);
    });

    test('shows no exchange card before every seat has chosen', () {
      var early = dealAll(newGame(const MatchSetup(seed: 1)));
      early = accept(early, 1, fallbackMove(early, 1));
      final view = viewFor(early, 0);
      expect(view.phase, Phase.exchange);
      expect(view.given, isNull);
      expect(view.received, isNull);
      expect(view.exchanged, [false, true, false, false]);
      expect(view.seatsToAct, [0, 2, 3]);
      expect(view.cardCounts, [14, 14, 14, 14]);
      expect(viewFor(early, 1).given, early.exchanges[1]);
      expect(viewFor(early, 1).received, isNull);
      expect(shownCards(view), early.hands[0].toSet());
    });

    test('shows 8 cards and the answers during Grand Tichu', () {
      var early = newGame(const MatchSetup(seed: 1));
      early = accept(early, 3, const GrandTichuDecision(true));
      final view = viewFor(early, 0);
      expect(view.hand, early.hands[0]);
      expect(view.cardCounts, [8, 8, 8, 8]);
      expect(view.grandTichuDecided, [false, false, false, true]);
      expect(view.calls[3], TichuCall.grandTichu);
      expect(view.seatsToAct, [0, 1, 2]);
    });

    test('shows the result and not the hand of the last seat', () {
      var end = state;
      while (end.phase != Phase.roundEnd) {
        final seat = seatsToAct(end).single;
        end = accept(end, seat, fallbackMove(end, seat));
      }
      final last = end.hands.indexWhere((hand) => hand.isNotEmpty);
      final viewer = (last + 1) % 4;
      final view = viewFor(end, viewer);
      expect(view.result, end.result);
      expect(view.totals, end.totals);
      // Every seat must still send `StartNextRound`.
      expect(view.seatsToAct, [0, 1, 2, 3]);
      expect(view.readyForNextRound, [false, false, false, false]);
      expect(view.cardCounts[last], end.hands[last].length);
      expect(shownCards(view).intersection(end.hands[last].toSet()), isEmpty);
    });

    test('is a value: equal states give equal views', () {
      final again = viewFor(state.copyWith(), 0);
      expect(again, viewFor(state, 0));
      expect(again.hashCode, viewFor(state, 0).hashCode);
      expect(viewFor(state, 1), isNot(viewFor(state, 0)));
    });

    test('a seat outside 0 to 3 is a bug of the caller', () {
      expect(() => viewFor(state, 4), throwsArgumentError);
    });
  });
}

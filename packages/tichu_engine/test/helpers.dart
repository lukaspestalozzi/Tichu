import 'package:test/test.dart';
import 'package:tichu_engine/tichu_engine.dart';

/// One card from its text form, for example `c('Kj')`.
Card c(String text) => Card.parse(text);

/// Cards from their text form, for example `cs('Kj Ks Phx')`.
List<Card> cs(String text) => parseCards(text);

/// A play of the cards in [text].
PlayCards play(String text, {int? phoenixAs, int? wish}) =>
    PlayCards(cs(text), phoenixAs: phoenixAs, wish: wish);

/// The combination that the cards in [text] form. Fails when they form none.
Combination combo(String text, {int? phoenixAs}) {
  final combination = classify(cs(text), phoenixAs: phoenixAs);
  if (combination == null) fail('"$text" is no combination');
  return combination;
}

/// A position in the phase `playing`. [hands] and [won] hold the text form of
/// the cards of each seat.
GameState playing({
  required List<String> hands,
  int turn = 0,
  List<TrickPlay> trick = const [],
  List<int> passes = const [],
  List<String> won = const ['', '', '', ''],
  int? wish,
  List<int> finishOrder = const [],
  List<TichuCall> calls = const [
    TichuCall.none,
    TichuCall.none,
    TichuCall.none,
    TichuCall.none,
  ],
}) => GameState(
  setup: const MatchSetup(seed: 0),
  phase: Phase.playing,
  hands: [for (final hand in hands) cs(hand)],
  turn: turn,
  trick: trick,
  passes: passes,
  won: [for (final pile in won) cs(pile)],
  wish: wish,
  finishOrder: finishOrder,
  calls: calls,
);

/// Applies [move] and returns the next state. Fails on a rejection.
GameState accept(GameState state, int seat, Move move) {
  final result = apply(state, seat, move);
  if (result is! Accepted) fail('seat $seat, $move: $result');
  return result.state;
}

/// Applies [move] and returns the reason code. Fails when the engine accepts
/// the move.
RejectReason reject(GameState state, int seat, Move move) {
  final result = apply(state, seat, move);
  if (result is! Rejected) fail('seat $seat, $move: accepted');
  return result.reason;
}

/// Declines Grand Tichu for every seat: the state after the second deal.
GameState dealAll(GameState state) {
  for (var seat = 0; seat < seatCount; seat++) {
    state = accept(state, seat, const GrandTichuDecision(false));
  }
  return state;
}

/// Plays the fallback exchange for every seat: the state at the first lead.
GameState exchangeAll(GameState state) {
  for (var seat = 0; seat < seatCount; seat++) {
    state = accept(state, seat, fallbackMove(state, seat));
  }
  return state;
}

/// Every card that the state holds: hands, open trick and won tricks.
List<Card> allCards(GameState state) => [
  for (final hand in state.hands) ...hand,
  for (final play in state.trick) ...play.combination.cards,
  for (final pile in state.won) ...pile,
];

int pointsOf(Iterable<Card> cards) =>
    cards.fold(0, (sum, card) => sum + card.points);

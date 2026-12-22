import 'card.dart';
import 'game_state.dart';
import 'util.dart';

/// Something that a seat proposes to the engine. Moves are plain values:
/// two moves with the same content are equal.
sealed class Move {
  const Move();
}

/// The answer of a seat to "Grand Tichu?" after its first 8 cards.
final class GrandTichuDecision extends Move {
  const GrandTichuDecision(this.call);

  /// True to call Grand Tichu, false to decline.
  final bool call;

  @override
  bool operator ==(Object other) =>
      other is GrandTichuDecision && other.call == call;

  @override
  int get hashCode => Object.hash(GrandTichuDecision, call);

  @override
  String toString() => 'GrandTichuDecision($call)';
}

/// A Tichu call.
final class CallTichu extends Move {
  const CallTichu();

  @override
  bool operator ==(Object other) => other is CallTichu;

  @override
  int get hashCode => (CallTichu).hashCode;

  @override
  String toString() => 'CallTichu()';
}

/// The 3 cards that a seat gives away before the first trick.
final class ExchangeCards extends Move {
  ExchangeCards(Iterable<Card> cards) : cards = List<Card>.unmodifiable(cards);

  /// The card for the next seat in play order, the card for the partner and
  /// the card for the previous seat, in this order.
  final List<Card> cards;

  @override
  bool operator ==(Object other) =>
      other is ExchangeCards && listEquals(other.cards, cards);

  @override
  int get hashCode => Object.hash(ExchangeCards, listHash(cards));

  @override
  String toString() => 'ExchangeCards(${cards.join(' ')})';
}

/// A play of cards: a lead, a higher combination or a bomb.
final class PlayCards extends Move {
  PlayCards(Iterable<Card> cards, {this.phoenixAs, this.wish})
    : cards = List<Card>.unmodifiable(cards.toList()..sort());

  /// The cards, ordered by id. The order in which a caller names the cards
  /// does not matter.
  final List<Card> cards;

  /// The rank of the Phoenix for the lower reading of a card set with two
  /// readings (a full house of two pairs and the Phoenix, a straight with
  /// the Phoenix at an end). Null for the higher reading and for every card
  /// set with one reading; see `classify`.
  final int? phoenixAs;

  /// The wished rank (2 to 14). Only a play that holds the Mah Jong may
  /// carry a wish. Null for no wish.
  final int? wish;

  @override
  bool operator ==(Object other) =>
      other is PlayCards &&
      other.phoenixAs == phoenixAs &&
      other.wish == wish &&
      listEquals(other.cards, cards);

  @override
  int get hashCode => Object.hash(PlayCards, phoenixAs, wish, listHash(cards));

  @override
  String toString() {
    final phoenix = phoenixAs == null ? '' : ', phoenixAs: $phoenixAs';
    final wished = wish == null ? '' : ', wish: $wish';
    return 'PlayCards(${cards.join(' ')}$phoenix$wished)';
  }
}

/// A pass on an open trick.
final class Pass extends Move {
  const Pass();

  @override
  bool operator ==(Object other) => other is Pass;

  @override
  int get hashCode => (Pass).hashCode;

  @override
  String toString() => 'Pass()';
}

/// The choice of the seat that won a trick with the Dragon: the seat of the
/// other team that gets the trick.
final class GiveDragonTrick extends Move {
  const GiveDragonTrick(this.toSeat);

  final int toSeat;

  @override
  bool operator ==(Object other) =>
      other is GiveDragonTrick && other.toSeat == toSeat;

  @override
  int get hashCode => Object.hash(GiveDragonTrick, toSeat);

  @override
  String toString() => 'GiveDragonTrick($toSeat)';
}

/// The sign of a seat that it has read the score of a round and is ready for
/// the next round. The engine deals the next round when all 4 seats have
/// sent this move.
final class StartNextRound extends Move {
  const StartNextRound();

  @override
  bool operator ==(Object other) => other is StartNextRound;

  @override
  int get hashCode => (StartNextRound).hashCode;

  @override
  String toString() => 'StartNextRound()';
}

/// Why the engine rejected a move. The app turns the code into text.
enum RejectReason {
  /// The seat number is not 0 to 3.
  invalidSeat,

  /// The move does not belong to the phase of the round.
  wrongPhase,

  /// The seat is not at turn, and the move is not a bomb on an open trick.
  notYourTurn,

  /// The seat has already answered "Grand Tichu?".
  alreadyDecided,

  /// The seat has already given its 3 cards.
  alreadyExchanged,

  /// The exchange does not name 3 different cards.
  invalidExchange,

  /// A named card is not in the hand of the seat.
  cardNotInHand,

  /// The seat has already called Tichu or Grand Tichu.
  tichuAlreadyCalled,

  /// The seat has already played a card in this round.
  tichuTooLate,

  /// Some seats have given their exchange cards and some have not. A call
  /// is legal again when the exchange is complete.
  tichuDuringExchange,

  /// The cards form no combination. Also: a `phoenixAs` value that is not
  /// the lower reading of the cards.
  invalidCombination,

  /// The wish is not a rank from 2 to 14, or the play holds no Mah Jong.
  invalidWish,

  /// The combination has another type or another number of cards than the
  /// top of the trick.
  wrongType,

  /// The combination has the right type and is not higher than the top of
  /// the trick.
  tooLow,

  /// The Dog was played on an open trick.
  dogOnlyAsLead,

  /// The seat can fulfil the open wish and proposed something else.
  mustFulfilWish,

  /// The seat leads the trick and cannot pass.
  cannotPassOnLead,

  /// The Dragon trick must go to a seat of the other team.
  invalidGiftTarget,

  /// The seat has already sent `StartNextRound` for this round.
  alreadyReady,
}

/// What [apply] returns: the next game state or a rejection.
sealed class ApplyResult {
  const ApplyResult();
}

/// The move was legal. [state] is the next game state.
final class Accepted extends ApplyResult {
  const Accepted(this.state);

  final GameState state;

  @override
  String toString() => 'Accepted(${state.phase.name})';
}

/// The move was illegal. No new game state exists.
final class Rejected extends ApplyResult {
  const Rejected(this.reason);

  final RejectReason reason;

  @override
  String toString() => 'Rejected(${reason.name})';
}

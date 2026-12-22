import 'package:tichu_bots/tichu_bots.dart' show InformationAccess;
import 'package:tichu_engine/tichu_engine.dart';
import 'package:tichu_table/tichu_table.dart' show SeatMove;

import '../l10n/app_localizations.dart';

/// The packages return codes, never text. This file turns each code into
/// the text of the phone language (INV-7). Every switch names each value,
/// so a new code does not compile without a text.

/// Why the rules engine rejected a move (E01-REQ-31).
String rejectReasonText(AppLocalizations l10n, RejectReason reason) =>
    switch (reason) {
      RejectReason.invalidSeat => l10n.rejectInvalidSeat,
      RejectReason.wrongPhase => l10n.rejectWrongPhase,
      RejectReason.notYourTurn => l10n.rejectNotYourTurn,
      RejectReason.alreadyDecided => l10n.rejectAlreadyDecided,
      RejectReason.alreadyExchanged => l10n.rejectAlreadyExchanged,
      RejectReason.invalidExchange => l10n.rejectInvalidExchange,
      RejectReason.cardNotInHand => l10n.rejectCardNotInHand,
      RejectReason.tichuAlreadyCalled => l10n.rejectTichuAlreadyCalled,
      RejectReason.tichuTooLate => l10n.rejectTichuTooLate,
      RejectReason.tichuDuringExchange => l10n.rejectTichuDuringExchange,
      RejectReason.invalidCombination => l10n.rejectInvalidCombination,
      RejectReason.invalidWish => l10n.rejectInvalidWish,
      RejectReason.wrongType => l10n.rejectWrongType,
      RejectReason.tooLow => l10n.rejectTooLow,
      RejectReason.dogOnlyAsLead => l10n.rejectDogOnlyAsLead,
      RejectReason.mustFulfilWish => l10n.rejectMustFulfilWish,
      RejectReason.cannotPassOnLead => l10n.rejectCannotPassOnLead,
      RejectReason.invalidGiftTarget => l10n.rejectInvalidGiftTarget,
      RejectReason.alreadyReady => l10n.rejectAlreadyReady,
    };

/// What a bot may know of the game state (INV-2, E01-REQ-33).
String informationText(AppLocalizations l10n, InformationAccess access) =>
    switch (access) {
      InformationAccess.seatView => l10n.informationSeatView,
    };

/// The text for a table move that left no card on the table in [view]: a
/// led Dog, the pass that ended a trick, a Dragon trick that a seat gave
/// away. Null for any other move, which the table shows itself.
/// [positionOf] gives the place of a seat on the screen.
String? lastMoveText(
  AppLocalizations l10n,
  SeatView view,
  SeatMove? last,
  int Function(int seat) positionOf,
) {
  if (last == null || view.phase != Phase.playing || view.trick.isNotEmpty) {
    return null;
  }
  final seat = seatText(l10n, positionOf(last.seat));
  return switch (last.move) {
    Pass() => l10n.lastMovePass(seat),
    PlayCards(:final cards) when cards.contains(Card.dog) => l10n.lastMoveDog(
      seat,
    ),
    GiveDragonTrick(:final toSeat) => l10n.lastMoveDragonTrick(
      seat,
      seatText(l10n, positionOf(toSeat)),
    ),
    _ => null,
  };
}

/// The name of a seat by its place on the screen: 0 for the player, 1 for
/// the next seat in play order (on the right), 2 for the partner, 3 for the
/// seat on the left.
String seatText(AppLocalizations l10n, int position) => switch (position) {
  0 => l10n.seatYou,
  1 => l10n.seatRight,
  2 => l10n.seatPartner,
  3 => l10n.seatLeft,
  _ => throw ArgumentError.value(position, 'position', 'must be 0 to 3'),
};

/// The name of a call. [TichuCall.none] has no text.
String callText(AppLocalizations l10n, TichuCall call) => switch (call) {
  TichuCall.none => '',
  TichuCall.tichu => l10n.callTichu,
  TichuCall.grandTichu => l10n.callGrandTichu,
};

/// A rank from 2 to 14 as it stands on a card.
String rankText(AppLocalizations l10n, int rank) => switch (rank) {
  Card.jackRank => l10n.rankJack,
  Card.queenRank => l10n.rankQueen,
  Card.kingRank => l10n.rankKing,
  Card.aceRank => l10n.rankAce,
  _ => '$rank',
};

String suitText(AppLocalizations l10n, Suit suit) => switch (suit) {
  Suit.jade => l10n.suitJade,
  Suit.sword => l10n.suitSword,
  Suit.pagoda => l10n.suitPagoda,
  Suit.star => l10n.suitStar,
};

/// The full name of a card, for example "Jade 7" or "Dragon".
String cardName(AppLocalizations l10n, Card card) {
  final suit = card.suit;
  if (suit != null) {
    return l10n.cardSuited(suitText(l10n, suit), rankText(l10n, card.rank));
  }
  if (card == Card.mahJong) return l10n.cardMahJong;
  if (card == Card.dog) return l10n.cardDog;
  if (card == Card.phoenix) return l10n.cardPhoenix;
  return l10n.cardDragon;
}

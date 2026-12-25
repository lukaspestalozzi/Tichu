import 'package:tichu_bots/tichu_bots.dart' show BotSpec, InformationAccess;
import 'package:tichu_engine/tichu_engine.dart';

import '../bot_levels.dart' show budgetText;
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

/// The name of a bot level (E02-REQ-08, E02-REQ-19). The name comes from
/// the level and not from the bot: one bot can play at 2 levels. A level
/// with no name in the app shows [botId], the id of its bot.
String botLevelName(AppLocalizations l10n, int level, String botId) =>
    switch (level) {
      0 => l10n.levelRandom,
      1 => l10n.levelRules,
      2 => l10n.levelSearch,
      3 => l10n.levelSearchStrong,
      4 => l10n.levelExpert,
      _ => botId,
    };

/// The level of the bot with the specification [spec], with its deal limit
/// and its time limit: "Search (80 deals, 2 s)" (E04-REQ-27). The name of the
/// level alone for a bot that has not both limits. The number of the seconds
/// stays on one line with its unit.
String botLevelWithLimits(AppLocalizations l10n, BotSpec spec) {
  final name = botLevelName(l10n, spec.level, spec.botId);
  return switch ((spec.playouts, spec.budget)) {
    (final deals?, final budget?) => l10n.levelWithLimits(
      name,
      deals,
      budgetText(l10n, budget).replaceAll(' ', '\u00a0'),
    ),
    _ => name,
  };
}

/// A thinking time of a bot in the bot report (E02-REQ-11): "–" for a bot
/// that was not asked, "< 1 ms" below one millisecond, whole milliseconds
/// below one second, else seconds with one decimal place.
///
/// The seconds are rounded up: a text at a bound of OKR-4 (2 s, 5 s, 10 s)
/// says that the time is not above the bound.
String thinkingTimeText(AppLocalizations l10n, Duration time) {
  if (time == Duration.zero) return '–';
  if (time < const Duration(milliseconds: 1)) return l10n.timeBelowMillisecond;
  if (time < const Duration(seconds: 1)) {
    return l10n.timeMilliseconds(time.inMilliseconds);
  }
  final tenths = (time.inMicroseconds + 99999) ~/ 100000;
  return l10n.timeSeconds('${tenths ~/ 10}.${tenths % 10}');
}

/// The line after a trick (E01-REQ-42): what happened to the last
/// finished trick of the round. Null while a trick is open, outside the
/// phase `playing` and before the first finished trick: the table shows
/// the plays itself then.
String? afterTrickText(
  AppLocalizations l10n,
  SeatView view,
  int Function(int seat) positionOf,
) {
  if (view.phase != Phase.playing ||
      view.trick.isNotEmpty ||
      view.tricks.isEmpty) {
    return null;
  }
  return trickText(l10n, view.tricks.last, positionOf);
}

/// What happened to a finished trick: the seat that led the Dog, the seat
/// that won a Dragon trick and the seat that got it, or the seat that took
/// the trick. [positionOf] gives the place of a seat on the screen.
String trickText(
  AppLocalizations l10n,
  FinishedTrick trick,
  int Function(int seat) positionOf,
) {
  final winner = seatText(l10n, positionOf(trick.wonBy));
  if (trick.plays.length == 1 &&
      trick.plays.single.combination.type == CombinationType.dog) {
    return l10n.afterTrickDog(winner);
  }
  if (trick.takenBy != trick.wonBy) {
    return l10n.afterTrickDragon(
      winner,
      seatText(l10n, positionOf(trick.takenBy)),
    );
  }
  return l10n.afterTrickTaken(winner);
}

/// The outcome of each call of a round, by seat: "Left: Tichu made". The
/// call of the seat [first], which finished first, was made.
Map<int, String> callResults(
  AppLocalizations l10n,
  List<TichuCall> calls,
  int? first,
  int Function(int seat) positionOf,
) => {
  for (var seat = 0; seat < seatCount; seat++)
    if (calls[seat] != TichuCall.none)
      seat: (seat == first ? l10n.callMade : l10n.callFailed)(
        seatText(l10n, positionOf(seat)),
        callText(l10n, calls[seat]),
      ),
};

/// Points in a table, with a real minus sign.
String pointsText(int points) => points < 0 ? '\u2212${-points}' : '$points';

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

/// Who leads the first trick of the round, and why. Null when the first
/// card lies on the table.
String? firstLeadText(
  AppLocalizations l10n,
  SeatView view,
  int Function(int seat) positionOf,
) {
  final turn = view.turn;
  if (view.phase != Phase.playing ||
      turn == null ||
      view.trick.isNotEmpty ||
      view.tricks.isNotEmpty) {
    return null;
  }
  final position = positionOf(turn);
  return position == 0
      ? l10n.leadsYou
      : l10n.leadsSeat(seatText(l10n, position));
}

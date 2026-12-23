import 'dart:math' as math;

import 'package:flutter/foundation.dart';
import 'package:tichu_engine/tichu_engine.dart';
import 'package:tichu_table/tichu_table.dart'
    show BotReport, GameSession, SeatHolder, SessionView;

/// What the play of the selected cards still needs from the player.
final class PlayChoice {
  const PlayChoice({
    required this.higherPhoenixRank,
    required this.lowerPhoenixRank,
    required this.canWish,
  });

  /// The rank of the Phoenix in the higher reading, when the cards have 2
  /// readings. Null for cards with one reading.
  final int? higherPhoenixRank;

  /// The rank of the Phoenix in the lower reading: the `phoenixAs` value of
  /// that play. Null for cards with one reading.
  final int? lowerPhoenixRank;

  /// True when the play can carry a wish: it is legal and holds the Mah
  /// Jong.
  final bool canWish;

  bool get hasTwoReadings => lowerPhoenixRank != null;
}

/// The state of the match screen: the view of the game session and what
/// the player has selected on the screen.
///
/// The controller never changes the game state. It sends each move to the
/// game session (AD-6) and keeps the reason of a rejection for the screen.
/// A move shows as done only when the session publishes a new view: the
/// controller takes no card out of the hand itself.
class MatchController extends ChangeNotifier {
  MatchController(this.session) {
    _stage = _stageOf(view);
    session.addListener(_onView);
  }

  final GameSession session;

  /// The places of the 3 exchange cards on the screen, from left to right,
  /// as indexes of [exchangeSlots]: the seat on the left, the partner, the
  /// seat on the right.
  static const List<int> slotsOnScreen = [2, 1, 0];

  /// The hand in the order of the player, or null while the player has moved
  /// no card in this round. The order is only on the screen: the game session
  /// does not know it, and a saved match does not hold it.
  List<Card>? _order;

  final Set<Card> _selected = {};
  final List<Card?> _slots = [null, null, null];
  int _activeSlot = slotsOnScreen.first;
  RejectReason? _rejection;
  bool _sending = false;
  bool _disposed = false;

  /// The part of the match that the selection belongs to; see [_stageOf].
  late (int, Phase) _stage;

  /// The hand cards that the screen dims, for the view and the selection
  /// of now. Null when a change of the view or of the selection made the
  /// set stale.
  Set<Card>? _dimmed;

  SessionView get sessionView => session.view;

  /// What the seat of the player may see.
  SeatView get view => session.view.view;

  /// The seat of the player.
  int get seat => session.seat;

  /// The holder of each seat.
  List<SeatHolder> get holders => session.view.holders;

  /// The bot report of the game session as it is now (E02-REQ-11), or null
  /// when the session has none. The screen reads it from the session and
  /// never from the table (AD-6).
  BotReport? get botReport => session.botReport;

  /// The seat at a place on the screen: 0 the player, 1 the seat on the
  /// right (the next seat in play order), 2 the partner, 3 the seat on the
  /// left.
  int seatAt(int position) => (seat + position) % seatCount;

  /// The place of [other] on the screen, see [seatAt].
  int positionOf(int other) => (other - seat) % seatCount;

  /// The index of the team of the player in a list with one entry for each
  /// team.
  int get ownTeam => teamOf(seat);

  /// The hand of the player as it lies on the table: from the weakest card to
  /// the strongest, or in the order that the player made (E05-REQ-45).
  List<Card> get hand => [
    ...(_order ?? ([...view.hand]..sort(_byStrength))),
  ];

  static int _byStrength(Card a, Card b) {
    final byStrength = a.strength - b.strength;
    return byStrength != 0 ? byStrength : a.id - b.id;
  }

  /// The cards that the player has selected for a play.
  Set<Card> get selected => Set<Card>.unmodifiable(_selected);

  /// True while a move is with the game session.
  bool get sending => _sending;

  /// The error that stopped the match, or null.
  Object? get failure => session.failure;

  /// Why the rules engine rejected the last move of the player. Null after
  /// the next action of the player.
  RejectReason? get rejection => _rejection;

  // -------------------------------------------------------------------------
  // What the legal moves hold

  bool _isLegal(Move move) => sessionView.legalMoves.contains(move);

  bool get canDecideGrandTichu => _isLegal(const GrandTichuDecision(false));

  bool get canCallTichu => _isLegal(const CallTichu());

  bool get canPass => _isLegal(const Pass());

  /// The player may pass and no play of cards is legal (E01-REQ-46).
  bool get canOnlyPass => canPass && !canPlayCards;

  /// A play of cards is legal: in the turn of the player, or a bomb.
  bool get canPlayCards =>
      sessionView.legalMoves.any((move) => move is PlayCards);

  bool get canStartNextRound => _isLegal(const StartNextRound());

  /// The seats that can get the Dragon trick from the player.
  List<int> get dragonTargets => [
    for (final move in sessionView.legalMoves)
      if (move is GiveDragonTrick) move.toSeat,
  ];

  /// True while the player chooses the 3 cards of the exchange.
  bool get isExchanging =>
      view.phase == Phase.exchange && !view.exchanged[seat];

  /// The exchange cards that the player has chosen so far: for the next
  /// seat in play order (on the right), for the partner and for the
  /// previous seat (on the left). This is the order of `ExchangeCards`.
  List<Card?> get exchangeSlots => List<Card?>.unmodifiable(_slots);

  /// The slot that gets the next tapped card.
  int get activeSlot => _activeSlot;

  bool get exchangeReady => !_slots.contains(null);

  /// The cards that the player got in the exchange, each with the place on
  /// the screen of the seat that gave it, see [seatAt] (E01-REQ-47).
  ///
  /// The names go when the player has played a card or when the first trick
  /// is over. A led Dog does not end them.
  Map<Card, int> get exchangeGivers {
    final received = view.received;
    final over = view.tricks.any(
      (trick) => trick.plays.first.combination.type != CombinationType.dog,
    );
    final played = [
      for (final trick in view.tricks) ...trick.plays,
      ...view.trick,
    ].any((play) => play.seat == seat);
    if (received == null || view.phase != Phase.playing || over || played) {
      return const {};
    }
    // The order of `SeatView.received`: the next seat, the partner, the
    // previous seat.
    return {for (var i = 0; i < received.length; i++) received[i]: i + 1};
  }

  /// Every card that a seat has played in this round: the cards of the
  /// finished tricks and of the open trick. All of them lay face up.
  Set<Card> get playedCards => {
    for (final trick in view.tricks) ...trick.cards,
    for (final play in view.trick) ...play.combination.cards,
  };

  /// The hand cards that fit no legal play together with the selected
  /// cards (E01-REQ-44). The screen dims them.
  ///
  /// The legal moves of the session decide, and the screen adds no rule
  /// (INV-1): a card is bright when a play in the legal moves holds every
  /// selected card and this card. A selected card is never in the set.
  /// When the legal moves hold no play of cards, the set is empty, but
  /// when the player can only pass, every card that is not selected is in
  /// it. A dim card can still be selected, and "Play" still sends any
  /// selection.
  ///
  /// The set is computed once for each view and selection.
  Set<Card> get dimmedCards => _dimmed ??= _dimmedCards();

  Set<Card> _dimmedCards() {
    final selected = _selectedById();
    final bright = List<bool>.filled(Card.count, false);
    var anyPlay = false;
    for (final move in sessionView.legalMoves) {
      if (move is! PlayCards) continue;
      anyPlay = true;
      // A play with a wish has the cards of the same play with no wish.
      if (move.wish != null) continue;
      final cards = move.cards;
      if (!_holdsSelection(cards, selected)) continue;
      for (var i = 0; i < cards.length; i++) {
        bright[cards[i].id] = true;
      }
    }
    if (!anyPlay && !canPass) return const {};
    return {
      for (final card in view.hand)
        if (!bright[card.id] && !selected[card.id]) card,
    };
  }

  /// For each card id, true when the card is selected.
  List<bool> _selectedById() {
    final selected = List<bool>.filled(Card.count, false);
    for (final card in _selected) {
      selected[card.id] = true;
    }
    return selected;
  }

  /// True when a play of [cards] holds every selected card. [selected] is
  /// [_selectedById].
  bool _holdsSelection(List<Card> cards, List<bool> selected) {
    var hits = 0;
    for (var i = 0; i < cards.length; i++) {
      if (selected[cards[i].id]) hits++;
    }
    // The cards of a play differ, so equal counts mean all of them.
    return hits == _selected.length;
  }

  /// Selects the other cards of a play when it is the only legal play that
  /// holds the selected cards (E01-REQ-48). Plays of the same cards with
  /// another wish or another reading of the Phoenix are one play here.
  void _completeSelection() {
    final selected = _selectedById();
    List<Card>? only;
    for (final move in sessionView.legalMoves) {
      if (move is! PlayCards || !_holdsSelection(move.cards, selected)) {
        continue;
      }
      if (only != null && !_sameCards(only, move.cards)) return;
      only = move.cards;
    }
    if (only != null) _selected.addAll(only);
  }

  /// What the play of the selected cards needs: the reading of the Phoenix
  /// and a wish. The screen asks only for what the legal moves hold.
  PlayChoice playChoice() {
    final cards = _selected.toList()..sort();
    int? lower;
    var canWish = false;
    for (final move in sessionView.legalMoves) {
      if (move is! PlayCards || !_sameCards(move.cards, cards)) continue;
      lower ??= move.phoenixAs;
      if (move.wish != null) canWish = true;
    }
    return PlayChoice(
      higherPhoenixRank: lower == null ? null : classify(cards)?.phoenixRank,
      lowerPhoenixRank: lower,
      canWish: canWish,
    );
  }

  static bool _sameCards(List<Card> a, List<Card> b) {
    if (a.length != b.length) return false;
    for (var i = 0; i < a.length; i++) {
      if (a[i] != b[i]) return false;
    }
    return true;
  }

  // -------------------------------------------------------------------------
  // What the player does on the screen

  /// A tap on a card of the hand: in the exchange the card goes to the
  /// active slot, or back to the hand; else the card joins or leaves the
  /// selection. When only one legal play is left for the selection, a card
  /// that joins brings the other cards of the play along. A card that
  /// leaves changes no other card.
  void tapCard(Card card) {
    if (!view.hand.contains(card)) return;
    _rejection = null;
    _dimmed = null;
    if (isExchanging) {
      final slot = _slots.indexOf(card);
      if (slot >= 0) {
        _slots[slot] = null;
        _activeSlot = slot;
      } else {
        _slots[_activeSlot] = card;
        _activeSlot = _nextEmptySlot();
      }
    } else if (!_selected.remove(card)) {
      _selected.add(card);
      _completeSelection();
    }
    notifyListeners();
  }

  /// The player moves a card of the hand to the place [index] in [hand], or
  /// to its nearest end.
  void moveCard(Card card, int index) {
    final hand = this.hand;
    final from = hand.indexOf(card);
    final to = math.max(0, math.min(index, hand.length - 1));
    if (from < 0 || from == to) return;
    _order = hand
      ..removeAt(from)
      ..insert(to, card);
    notifyListeners();
  }

  /// The [order] of the player for the [hand] of a new view. The cards that
  /// left the hand leave the order. A new card goes behind the card that is
  /// before it in the sorted hand, wherever the player put that one.
  static List<Card> _orderOf(List<Card> order, List<Card> hand) {
    final next = order.where(hand.contains).toList();
    final sorted = [...hand]..sort(_byStrength);
    for (final (index, card) in sorted.indexed) {
      if (next.contains(card)) continue;
      next.insert(index == 0 ? 0 : next.indexOf(sorted[index - 1]) + 1, card);
    }
    return next;
  }

  /// A tap on an exchange slot: the slot gives its card back and gets the
  /// next tapped card.
  void tapSlot(int slot) {
    _rejection = null;
    _slots[slot] = null;
    _activeSlot = slot;
    notifyListeners();
  }

  int _nextEmptySlot() {
    final start = slotsOnScreen.indexOf(_activeSlot);
    for (var i = 1; i <= slotsOnScreen.length; i++) {
      final slot = slotsOnScreen[(start + i) % slotsOnScreen.length];
      if (_slots[slot] == null) return slot;
    }
    return _activeSlot;
  }

  Future<void> decideGrandTichu(bool call) => _send(GrandTichuDecision(call));

  Future<void> callTichu() => _send(const CallTichu());

  /// Gives the 3 chosen cards. Does nothing while a slot is empty.
  Future<void> giveCards() async {
    if (!exchangeReady) return;
    await _send(ExchangeCards([_slots[0]!, _slots[1]!, _slots[2]!]));
  }

  /// Plays the selected cards, whatever they are: the engine says why a
  /// play is illegal (E01-REQ-31).
  Future<void> play({int? phoenixAs, int? wish}) =>
      _send(PlayCards(_selected, phoenixAs: phoenixAs, wish: wish));

  Future<void> pass() => _send(const Pass());

  Future<void> giveDragonTrick(int toSeat) => _send(GiveDragonTrick(toSeat));

  Future<void> startNextRound() => _send(const StartNextRound());

  Future<void> _send(Move move) async {
    if (_sending) return;
    _sending = true;
    _rejection = null;
    notifyListeners();
    RejectReason? reason;
    try {
      reason = await session.send(move);
    } finally {
      _sending = false;
    }
    if (_disposed) return;
    _rejection = reason;
    notifyListeners();
  }

  // -------------------------------------------------------------------------

  /// The game session has a new view.
  void _onView() {
    final view = this.view;
    _dimmed = null;
    final stage = _stageOf(view);
    if (stage != _stage) {
      // A new round starts with a sorted hand.
      if (stage.$1 != _stage.$1) _order = null;
      _stage = stage;
      _selected.clear();
      _rejection = null;
    }
    if (_order case final order?) _order = _orderOf(order, view.hand);
    _selected.removeWhere((card) => !view.hand.contains(card));
    if (isExchanging) {
      for (var slot = 0; slot < _slots.length; slot++) {
        if (!view.hand.contains(_slots[slot])) _slots[slot] = null;
      }
    } else {
      _slots.fillRange(0, _slots.length, null);
      _activeSlot = slotsOnScreen.first;
    }
    notifyListeners();
  }

  /// The round and the phase of [view]. The gift of a Dragon trick counts
  /// as play: the player keeps the selected cards while a seat gives a
  /// trick away.
  static (int, Phase) _stageOf(SeatView view) => (
    view.roundIndex,
    view.phase == Phase.dragonGift ? Phase.playing : view.phase,
  );

  @override
  void dispose() {
    _disposed = true;
    session.removeListener(_onView);
    super.dispose();
  }
}

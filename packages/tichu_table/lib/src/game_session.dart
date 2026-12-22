import 'package:tichu_engine/tichu_engine.dart';

import 'seat_driver.dart';
import 'table.dart';

/// What a game session shows its screen: the table as one seat may see it.
/// Immutable.
final class SessionView {
  /// A view. [legalMoves] defaults to `legalMovesInView(view)`.
  SessionView({
    required this.stateVersion,
    required this.view,
    required List<SeatHolder> holders,
    List<Move>? legalMoves,
    this.lastMove,
  }) : holders = List<SeatHolder>.unmodifiable(holders),
       legalMoves = List<Move>.unmodifiable(
         legalMoves ?? legalMovesInView(view),
       );

  /// The view of [seat] on [snapshot]. It keeps the last move without the
  /// exchange cards of another seat.
  factory SessionView.of(TableSnapshot snapshot, int seat) {
    final last = snapshot.lastMove;
    return SessionView(
      stateVersion: snapshot.stateVersion,
      view: viewFor(snapshot.state, seat),
      holders: snapshot.holders,
      lastMove: last != null && last.seat != seat && last.move is ExchangeCards
          ? SeatMove(last.seat, null)
          : last,
    );
  }

  /// The state version of the table snapshot that this view was built from.
  /// A view with a higher number replaces this one (AD-5).
  final int stateVersion;

  /// What the seat of the session may see of the game state. It holds no
  /// hand card of another seat.
  final SeatView view;

  /// The holder of each seat: a human or a bot with its bot specification.
  final List<SeatHolder> holders;

  /// Every move that the engine accepts from the seat in this view. The
  /// list also holds the optional moves: a Tichu call and a bomb out of
  /// turn.
  final List<Move> legalMoves;

  /// The accepted move that led to this view, with its seat. Null in the
  /// first view. Its move is null when the seat of the session may not see
  /// it: the exchange cards of another seat.
  final SeatMove? lastMove;

  /// The seat of the session.
  int get seat => view.seat;

  /// True when the match waits for a move of the seat.
  bool get mustAct => view.seatsToAct.contains(view.seat);

  @override
  String toString() =>
      'SessionView(version $stateVersion, seat $seat, ${view.phase.name})';
}

/// The one door between a screen and a match (AD-6).
///
/// A screen reads [view] and sends the moves of its player with [send]. It
/// never calls `apply` of the engine. A session has two kinds: a local one,
/// which runs the table on this phone, and a remote one for a joiner (E03).
///
/// The session calls its listeners after each change of [view] and when it
/// sets [failure]. A screen shows a move as done only after a new view.
abstract interface class GameSession {
  /// The seat that this session plays.
  int get seat;

  /// The table as [seat] may see it now.
  SessionView get view;

  /// Calls [listener] after each change of [view].
  void addListener(void Function() listener);

  void removeListener(void Function() listener);

  /// Proposes [move] for [seat].
  ///
  /// The future completes with null when the table accepted the move; the
  /// new [view] is published before. It completes with the reason when the
  /// rules engine rejected the move; [view] then stays as it is.
  ///
  /// The moves of several calls reach the table one after the other. The
  /// future does not complete when the session is disposed or the match
  /// stops on an error before the answer. Throws a [StateError] after
  /// [dispose].
  Future<RejectReason?> send(Move move);

  /// The error that stopped the match, or null. An error means a bug: the
  /// match does not go on. The session calls its listeners when it sets
  /// the error.
  Object? get failure;

  /// Ends the session: the match stops, and no listener is called again.
  void dispose();
}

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
  }) : holders = List<SeatHolder>.unmodifiable(holders),
       legalMoves = List<Move>.unmodifiable(
         legalMoves ?? legalMovesInView(view),
       );

  /// The view of [seat] on [snapshot]. It holds nothing of the snapshot
  /// that the seat may not see: the seat view of the engine and the
  /// holders.
  factory SessionView.of(TableSnapshot snapshot, int seat) => SessionView(
    stateVersion: snapshot.stateVersion,
    view: viewFor(snapshot.state, seat),
    holders: snapshot.holders,
  );

  /// The state version of the table snapshot that this view was built from.
  /// A view with a higher number replaces this one (AD-5).
  final int stateVersion;

  /// What the seat of the session may see of the game state. It holds no
  /// hand card of another seat, apart from the cards that were played: the
  /// open trick and the finished tricks of the round.
  final SeatView view;

  /// The holder of each seat: a human or a bot with its bot specification.
  final List<SeatHolder> holders;

  /// Every move that the engine accepts from the seat in this view. The
  /// list also holds the optional moves: a Tichu call and a bomb out of
  /// turn.
  final List<Move> legalMoves;

  /// The seat of the session.
  int get seat => view.seat;

  /// True when the match waits for a move of the seat.
  bool get mustAct => view.seatsToAct.contains(view.seat);

  @override
  String toString() =>
      'SessionView(version $stateVersion, seat $seat, ${view.phase.name})';
}

/// What a game session knows about the bot of one seat (E02-REQ-10).
final class BotSeatReport {
  const BotSeatReport({
    required this.longestThinkingTime,
    required this.faults,
    this.moves = 0,
    this.thinkingTime = Duration.zero,
    this.fewestDeals,
    this.searches = 0,
    this.dealsPlayed = 0,
    this.searchesEndedByTime = 0,
  });

  /// The longest time between a request to the bot and its answer, with no
  /// bot pace in it (OKR-4). The time limit of the bot for a request that
  /// the bot did not answer in time. Zero when the bot was not asked.
  final Duration longestThinkingTime;

  /// The number of bot faults of the seat: answers that came too late, and
  /// moves that the rules engine rejected.
  final int faults;

  /// The number of requests that the bot got at its turn, when the seat
  /// had to act: its moves. A request for a move that the seat may make
  /// out of turn, a Tichu call or a bomb, is not one of them.
  final int moves;

  /// The thinking time of the [moves] together, measured as
  /// [longestThinkingTime] is.
  final Duration thinkingTime;

  /// The fewest card distributions (deals) that the bot of the seat played
  /// out for one move (OKR-4): the `fewestDeals` of a bot that is a
  /// `DealCounter`. Null for a bot that counts no deals, and for a search
  /// bot that has not searched.
  final int? fewestDeals;

  /// The number of searches of a bot that is a `DealCounter`. Zero for
  /// another bot.
  final int searches;

  /// The deals of the [searches] together.
  final int dealsPlayed;

  /// The number of [searches] that the time limit of the bot ended before
  /// its deal limit.
  final int searchesEndedByTime;

  /// The mean thinking time of a move, or null for a bot with no move.
  Duration? get meanThinkingTime => moves == 0 ? null : thinkingTime ~/ moves;

  /// The mean number of deals of a search, or null for a bot with no
  /// search.
  double? get meanDeals => searches == 0 ? null : dealsPlayed / searches;

  @override
  bool operator ==(Object other) =>
      other is BotSeatReport &&
      other.longestThinkingTime == longestThinkingTime &&
      other.faults == faults &&
      other.moves == moves &&
      other.thinkingTime == thinkingTime &&
      other.fewestDeals == fewestDeals &&
      other.searches == searches &&
      other.dealsPlayed == dealsPlayed &&
      other.searchesEndedByTime == searchesEndedByTime;

  @override
  int get hashCode => Object.hash(
    longestThinkingTime,
    faults,
    moves,
    thinkingTime,
    fewestDeals,
    searches,
    dealsPlayed,
    searchesEndedByTime,
  );

  @override
  String toString() =>
      'BotSeatReport($moves moves in $thinkingTime, '
      'longest $longestThinkingTime, $faults faults'
      '${fewestDeals == null && searches == 0 ? '' : ', $searches searches, '
                '$dealsPlayed deals, fewest $fewestDeals, '
                '$searchesEndedByTime ended by time'})';
}

/// The bot report of a game session (E02-REQ-10): how many moves the bots
/// made, how long they thought, how many faults they made and what the
/// searches of a search bot counted since the session started. A table
/// snapshot holds none of it, so a session that goes on from a saved match
/// counts from there. The values are a measurement only: they never change
/// a move.
final class BotReport {
  /// A report. [seats] holds one entry for each bot seat.
  BotReport({required Map<int, BotSeatReport> seats, required this.resumed})
    : seats = Map<int, BotSeatReport>.unmodifiable(seats);

  /// The report of each bot seat, by seat number. A seat that a human
  /// holds has no entry.
  final Map<int, BotSeatReport> seats;

  /// True when the session went on from a saved match: the report counts
  /// from that moment and not from the start of the match.
  final bool resumed;

  @override
  String toString() => 'BotReport($seats${resumed ? ', resumed' : ''})';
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
  /// The session of a joiner also completes the future with null for a
  /// move that had no answer when the link to the host broke (E03-REQ-23).
  /// The session drops such a move and does not send it again; the future
  /// completes when the view of the rejoin is published. A screen shows a
  /// move as done only from a new [view], so the player sees the table as
  /// it is and moves again.
  ///
  /// The moves of several calls reach the table one after the other. The
  /// future does not complete when the session is disposed or the match
  /// stops on an error before the answer. Throws a [StateError] after
  /// [dispose].
  Future<RejectReason?> send(Move move);

  /// The bot report of the session as it is now, or null when the session
  /// cannot know it: the session of a joiner does not run the bots (E03).
  /// A screen shows the report only when it is not null. The session calls
  /// no listener for a change of the report.
  BotReport? get botReport;

  /// The error that stopped the match, or null. An error means a bug: the
  /// match does not go on. The session calls its listeners when it sets
  /// the error.
  Object? get failure;

  /// Ends the session: the match stops, and no listener is called again.
  void dispose();
}

import 'package:flutter/foundation.dart' show Listenable;
import 'package:tichu_table/tichu_table.dart' show TablePlayer;

import '../bot_levels.dart';

/// What only a Bluetooth table has, for the match screen: the one object
/// of the table that the screen knows (AD-6). A solo match has none.
///
/// The state of a seat is not here. Every phone reads the wait of a seat
/// and its stand-in bot from the holders of its own session view (INV-4):
/// this object adds the actions of the host player and the counts of the
/// host, never a second state of a seat.
///
/// The object calls its listeners after each change of [linked] and of
/// [waitingPlayers].
abstract interface class MatchTable implements Listenable {
  /// True on the phone of the host player.
  bool get isHost;

  /// A joiner: true while the link to the host is there. A host: true.
  bool get linked;

  /// The bot levels that the host player can choose for a stand-in bot,
  /// from the weakest to the strongest (E03-REQ-56).
  List<BotLevel> get levels;

  /// The players that wait for a seat, oldest first (E03-REQ-57). Empty on
  /// the phone of a joiner: only the host knows them.
  List<TablePlayer> get waitingPlayers;

  /// How often a player dropped and how often a player came back during
  /// the match (E03-REQ-54). Both 0 on the phone of a joiner: the counts
  /// of the host go to no other phone.
  int get drops;
  int get rejoins;

  /// The time from "Create a table" until 4 players were seated before
  /// the start (OKR-6). Null for a match that started with a bot, and on
  /// the phone of a joiner.
  Duration? get seatedAfter;

  /// The host player seats a stand-in bot of [level] at the waiting seat
  /// [seat] (E03-REQ-56). Does nothing when the seat does not wait any
  /// more, when the match is over, and on the phone of a joiner.
  void seatStandIn(int seat, BotLevel level);

  /// The host player gives the seat [seat] of a bot of the table to the
  /// waiting player [playerId] (E03-REQ-57). Does nothing when the round
  /// result shows no more, when the seat has no bot of the table, when
  /// the player waits no more, and on the phone of a joiner.
  void seatWaitingPlayer(String playerId, int seat);
}

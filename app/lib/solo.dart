import 'package:tichu_table/tichu_table.dart'
    show GameSession, LocalGameSession, TableSnapshot;

import 'app_log.dart';
import 'bot_levels.dart';

/// The target points that the level screen offers for a new match
/// (E02-REQ-20).
const List<int> targetPointsChoices = [250, 500, 1000, 1500, 2000];

/// The target points of a solo match until the player chooses others.
const int soloTargetPoints = 1000;

/// What the player chose for a new match: the bot level of each bot seat,
/// by seat number (E02-REQ-07), and the target points (E02-REQ-20).
typedef NewMatch = ({Map<int, BotLevel> bots, int targetPoints});

/// A new solo match: the player at seat 0, at each other seat the bot of
/// the level that [match] names for the seat, and the target points of
/// [match]. The seed comes from the clock, and the bot of seat `s` gets
/// the seed `seed * 4 + s`, as in the simulation. The session passes each
/// table snapshot to [onSnapshot], where the app saves the match
/// (E01-REQ-37).
GameSession newSoloSession(
  NewMatch match,
  void Function(TableSnapshot snapshot) onSnapshot,
) {
  final seed = DateTime.now().millisecondsSinceEpoch;
  final botIds = {
    for (final MapEntry(key: seat, value: level) in match.bots.entries)
      seat: level.botId,
  };
  appLog.add(
    'solo match: seed $seed, target ${match.targetPoints}, bots $botIds',
  );
  return LocalGameSession.solo(
    seed: seed,
    botIds: botIds,
    targetPoints: match.targetPoints,
    log: appLog.add,
    onSnapshot: onSnapshot,
  );
}

/// The saved solo match of [snapshot], which goes on where it was saved
/// (E01-REQ-38): the same seats, bots, cards and totals. The session
/// passes each table snapshot to [onSnapshot].
GameSession resumeSoloSession(
  TableSnapshot snapshot,
  void Function(TableSnapshot snapshot) onSnapshot,
) {
  final setup = snapshot.state.setup;
  appLog.add(
    'solo match: continued at state version ${snapshot.stateVersion}, '
    'seed ${setup.seed}, target ${setup.targetPoints}',
  );
  return LocalGameSession.resume(
    snapshot,
    log: appLog.add,
    onSnapshot: onSnapshot,
  );
}

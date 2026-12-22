import 'package:tichu_table/tichu_table.dart'
    show GameSession, LocalGameSession, TableSnapshot;

import 'app_log.dart';

/// The target points of a solo match. E04 adds the setting.
const int soloTargetPoints = 1000;

/// A new solo match: the player at seat 0 and a random bot at each other
/// seat (E01-REQ-28). The seed comes from the clock, and the bot of seat
/// `s` gets the seed `seed * 4 + s`, as in the simulation. The session
/// passes each table snapshot to [onSnapshot], where the app saves the
/// match (E01-REQ-37).
GameSession newSoloSession(void Function(TableSnapshot snapshot) onSnapshot) {
  final seed = DateTime.now().millisecondsSinceEpoch;
  appLog.add('solo match: seed $seed, target $soloTargetPoints');
  return LocalGameSession.solo(
    seed: seed,
    targetPoints: soloTargetPoints,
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

import 'package:tichu_table/tichu_table.dart'
    show GameSession, LocalGameSession;

import 'app_log.dart';

/// The target points of a solo match. E04 adds the setting.
const int soloTargetPoints = 1000;

/// A new solo match: the player at seat 0 and a random bot at each other
/// seat (E01-REQ-28). The seed comes from the clock, and the bot of seat
/// `s` gets the seed `seed * 4 + s`, as in the simulation.
GameSession newSoloSession() {
  final seed = DateTime.now().millisecondsSinceEpoch;
  appLog.add('solo match: seed $seed, target $soloTargetPoints');
  return LocalGameSession.solo(
    seed: seed,
    targetPoints: soloTargetPoints,
    log: appLog.add,
  );
}

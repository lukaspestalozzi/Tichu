import 'package:tichu_engine/tichu_engine.dart' show MatchSetup;
import 'package:tichu_table/tichu_table.dart'
    show GameSession, LocalGameSession, TableSnapshot;

import 'app_bots.dart';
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
/// [match]. [match] must name a level for each of the seats 1, 2 and 3.
///
/// The seed comes from the clock. The bot of seat `s` gets the whole bot
/// specification of its level (`BotLevel.spec`: bot id, level, declared
/// information and the 2 limits of a search level) with the seed
/// `seed * 4 + s`, as in the simulation. The bots are those of [createAppBot]: a search bot searches
/// in another isolate (E02-REQ-17).
///
/// The session passes each table snapshot to [onSnapshot], where the app
/// saves the match (E01-REQ-37).
GameSession newSoloSession(
  NewMatch match,
  void Function(TableSnapshot snapshot) onSnapshot,
) {
  final seed = DateTime.now().millisecondsSinceEpoch;
  final bots = {
    for (final MapEntry(key: seat, value: level) in match.bots.entries)
      seat: level.spec(seed * 4 + seat),
  };
  appLog.add(
    'solo match: seed $seed, target ${match.targetPoints}, bots $bots',
  );
  return LocalGameSession(
    setup: MatchSetup(seed: seed, targetPoints: match.targetPoints),
    bots: bots,
    botFactory: createAppBot,
    log: appLog.add,
    onSnapshot: onSnapshot,
  );
}

/// The saved solo match of [snapshot], which goes on where it was saved
/// (E01-REQ-38): the same seats, bots, cards and totals. Each bot is built
/// again from its bot specification in [snapshot], with its level and its
/// limits, by [createAppBot]: a search bot searches in another isolate
/// here too (E02-REQ-17). The session passes each table snapshot to
/// [onSnapshot].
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
    botFactory: createAppBot,
    log: appLog.add,
    onSnapshot: onSnapshot,
  );
}

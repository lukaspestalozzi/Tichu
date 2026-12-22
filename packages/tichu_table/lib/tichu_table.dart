/// The table of the card game Tichu: the one loop that runs a match, the
/// seat drivers, the game session and the simulation runner.
///
/// Pure Dart: no Flutter, no plugin. A solo match, a Bluetooth match and a
/// simulated match all run in the loop of [Table] (AD-4). A screen talks to
/// a [GameSession] (AD-6).
library;

export 'src/game_session.dart';
export 'src/local_game_session.dart';
export 'src/seat_driver.dart';
export 'src/simulation.dart';
export 'src/table.dart';

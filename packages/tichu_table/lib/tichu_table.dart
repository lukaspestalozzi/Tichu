/// The table of the card game Tichu: the one loop that runs a match, the
/// seat drivers and the simulation runner.
///
/// Pure Dart: no Flutter, no plugin. A solo match, a Bluetooth match and a
/// simulated match all run in the loop of [Table] (AD-4).
library;

export 'src/seat_driver.dart';
export 'src/simulation.dart';
export 'src/table.dart';

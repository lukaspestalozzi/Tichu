/// The rules engine of the card game Tichu.
///
/// Pure Dart: no Flutter, no plugin, no clock, no global state. The function
/// [apply] is the only way to get a next game state.
library;

export 'src/card.dart';
export 'src/combination.dart';
export 'src/engine.dart';
export 'src/game_state.dart';
export 'src/json.dart'
    show
        JsonObject,
        engineSchemaVersion,
        jsonBoolean,
        jsonEnum,
        jsonInteger,
        jsonList,
        jsonListOf,
        schemaVersionKey;
export 'src/move.dart';
export 'src/rng.dart';
export 'src/seat_view.dart';

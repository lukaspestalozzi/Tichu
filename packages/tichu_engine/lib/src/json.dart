import 'card.dart';

/// The schema version of the JSON forms of the engine: the game state, the
/// move and the match setup (AD-8). Each form carries it under
/// [schemaVersionKey] when it stands alone. A decoder accepts this value
/// only.
///
/// Version 3: the game state holds the finished rounds of the match.
const int engineSchemaVersion = 3;

/// The key of the schema version in a JSON form.
const String schemaVersionKey = 'schemaVersion';

/// A decoded JSON object that a decoder reads field by field.
///
/// Stored data and data from the link are input from outside the program.
/// Every reader throws a [FormatException] for a field that is missing,
/// has the wrong type or is out of range, and no other exception. The
/// decoders of the other packages use the same readers.
final class JsonObject {
  /// Reads [json] as an object. [what] names the object in the message of
  /// a [FormatException].
  factory JsonObject(Object? json, String what) {
    if (json is Map<String, Object?>) return JsonObject._(json, what);
    throw FormatException('$what: not a JSON object');
  }

  const JsonObject._(this._fields, this.what);

  final Map<String, Object?> _fields;

  /// The name of the object in the message of a [FormatException].
  final String what;

  /// The value of the field [key]: any JSON value, also null. Throws when
  /// the object has no such field.
  Object? value(String key) {
    if (!_fields.containsKey(key)) {
      throw FormatException('$what: the field "$key" is missing');
    }
    return _fields[key];
  }

  /// Throws unless the field `schemaVersion` holds [expected]. No decoder
  /// reads another schema version: no migration code exists.
  void checkSchemaVersion(int expected) {
    final version = value(schemaVersionKey);
    // `1.0 == 1` is true in Dart, so the type is part of the check.
    if (version is! int || version != expected) {
      throw FormatException(
        '$what: schema version $version, expected $expected',
      );
    }
  }

  /// The whole number in the field [key], from [min] to [max].
  int integer(String key, {int? min, int? max}) =>
      jsonInteger(value(key), '$what.$key', min: min, max: max);

  /// As [integer], or null when the field holds null.
  int? integerOrNull(String key, {int? min, int? max}) {
    final json = value(key);
    return json == null
        ? null
        : jsonInteger(json, '$what.$key', min: min, max: max);
  }

  /// The boolean in the field [key].
  bool boolean(String key) => jsonBoolean(value(key), '$what.$key');

  /// The text in the field [key].
  String string(String key) {
    final json = value(key);
    if (json is String) return json;
    throw FormatException('$what.$key: not a string');
  }

  /// The value of [values] whose name is in the field [key].
  T enumValue<T extends Enum>(String key, List<T> values) =>
      jsonEnum(value(key), values, '$what.$key');

  /// The list in the field [key]. With [length] the list must have that
  /// many entries.
  List<Object?> list(String key, {int? length}) =>
      jsonList(value(key), '$what.$key', length: length);
}

/// Reads [json] as a whole number from [min] to [max]. [what] names the
/// value in the message of the [FormatException].
int jsonInteger(Object? json, String what, {int? min, int? max}) {
  if (json is! int) throw FormatException('$what: not a whole number');
  if ((min != null && json < min) || (max != null && json > max)) {
    throw FormatException('$what: $json is out of range');
  }
  return json;
}

/// Reads [json] as a boolean.
bool jsonBoolean(Object? json, String what) {
  if (json is bool) return json;
  throw FormatException('$what: not a boolean');
}

/// Reads [json] as the name of one of [values].
T jsonEnum<T extends Enum>(Object? json, List<T> values, String what) {
  if (json is String) {
    for (final value in values) {
      if (value.name == json) return value;
    }
  }
  throw FormatException('$what: unknown value $json');
}

/// Reads [json] as a list. With [length] the list must have that many
/// entries.
List<Object?> jsonList(Object? json, String what, {int? length}) {
  if (json is! List<Object?>) throw FormatException('$what: not a list');
  if (length != null && json.length != length) {
    throw FormatException('$what: ${json.length} entries, expected $length');
  }
  return json;
}

/// Reads [json] as a list with one entry for each seat or team. [read]
/// reads one entry; its second argument names the entry.
List<T> jsonListOf<T>(
  Object? json,
  String what,
  T Function(Object? json, String what) read, {
  int? length,
}) {
  final list = jsonList(json, what, length: length);
  return List<T>.unmodifiable([
    for (var i = 0; i < list.length; i++) read(list[i], '$what[$i]'),
  ]);
}

/// The JSON form of [cards]: the id of each card.
List<int> cardsToJson(Iterable<Card> cards) => [
  for (final card in cards) card.id,
];

/// Reads [json] as a list of card ids. With [length] the list must have
/// that many cards.
List<Card> cardsFromJson(Object? json, String what, {int? length}) =>
    jsonListOf(json, what, cardFromJson, length: length);

/// Reads [json] as the id of a card.
Card cardFromJson(Object? json, String what) =>
    Card(jsonInteger(json, what, min: 0, max: Card.count - 1));

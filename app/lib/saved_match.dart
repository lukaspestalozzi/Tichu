import 'dart:convert';

import 'package:flutter/foundation.dart';
import 'package:tichu_bots/tichu_bots.dart' show botLevels;
import 'package:tichu_engine/tichu_engine.dart' show Phase;
import 'package:tichu_table/tichu_table.dart'
    show BotHolder, HumanHolder, TableSnapshot;

import 'storage.dart';

/// The saved solo match of the app (E01-REQ-37 to E01-REQ-40).
///
/// The store reads the saved match from the storage at its start. A game
/// session passes each table snapshot of a solo match to [save]; the store
/// writes the JSON text of the snapshot (AD-8) and deletes the saved match
/// when the match ends. A stored value that the store cannot read is
/// deleted, and [unreadable] says so.
///
/// The store calls its listeners when [loaded], [snapshot] or [unreadable]
/// changes between "none" and "some": not after each move.
class SavedMatchStore extends ChangeNotifier {
  /// A store on [storage]. The read of the saved match starts at once. The
  /// store writes its log lines to [log].
  SavedMatchStore(this.storage, {this._log}) {
    ready = _load();
  }

  final AppStorage storage;
  final void Function(String line)? _log;

  /// Completes when the read at the start is done: [loaded] is then true.
  /// Never completes with an error.
  late final Future<void> ready;

  /// True when the store knows whether a saved match exists.
  bool get loaded => _loaded;
  bool _loaded = false;

  /// The saved match: the last table snapshot of a solo match that has not
  /// ended. Null with no saved match and before the store is [loaded].
  TableSnapshot? get snapshot => _snapshot;
  TableSnapshot? _snapshot;

  /// True when the store could not read the stored match at its start and
  /// deleted it. False again after the next [save].
  bool get unreadable => _unreadable;
  bool _unreadable = false;

  /// Completes when the storage holds every snapshot that [save] got so
  /// far. Never completes with an error.
  Future<void> get written => _queue;

  /// The writes and deletes, one after the other: an older snapshot never
  /// replaces a newer one in the storage.
  Future<void> _queue = Future.value();

  /// True after the first [save]: the read at the start then changes
  /// nothing.
  bool _saved = false;
  bool _disposed = false;

  /// The number of the newest [sink].
  int _session = 0;

  /// Where one game session saves its table snapshots: a function that
  /// calls [save]. Each call makes the sinks before it do nothing, so only
  /// the newest session saves. A session that the player has left runs
  /// until its screen is gone, and the player can start the next session
  /// before that.
  void Function(TableSnapshot snapshot) sink() {
    final session = ++_session;
    return (snapshot) {
      if (session == _session) save(snapshot);
    };
  }

  /// Saves [snapshot], the newest table snapshot of the solo match. A
  /// snapshot of a match that has ended deletes the saved match instead.
  void save(TableSnapshot snapshot) {
    final hadMatch = _snapshot != null;
    final wasUnreadable = _unreadable;
    _saved = true;
    _unreadable = false;
    if (snapshot.state.phase == Phase.matchEnd) {
      _snapshot = null;
      _enqueue(() => storage.delete(savedSoloMatchKey));
    } else {
      _snapshot = snapshot;
      final text = jsonEncode(snapshot.toJson());
      _enqueue(() => storage.write(savedSoloMatchKey, text));
    }
    if (hadMatch != (_snapshot != null) || wasUnreadable) _notify();
  }

  @override
  void dispose() {
    _disposed = true;
    super.dispose();
  }

  Future<void> _load() async {
    String? text;
    try {
      text = await storage.read(savedSoloMatchKey);
    } catch (error, stackTrace) {
      // The app goes on with no saved match, and the error is reported.
      _report(error, stackTrace);
    }
    if (text != null && !_saved) {
      try {
        _snapshot = _decode(text);
      } on FormatException catch (error) {
        // E01-REQ-39: the app deletes what it cannot read and tells the
        // player.
        _log?.call('saved match: not readable, deleted: ${error.message}');
        _unreadable = true;
        _enqueue(() => storage.delete(savedSoloMatchKey));
      }
    }
    _loaded = true;
    _notify();
  }

  /// Reads the stored text as the table snapshot of a solo match that can
  /// go on: a match that has not ended, with 1 human seat and bots that the
  /// app knows. Throws a [FormatException] for every other text.
  static TableSnapshot _decode(String text) {
    final snapshot = TableSnapshot.fromJson(jsonDecode(text));
    if (snapshot.state.phase == Phase.matchEnd) {
      throw const FormatException('the match has ended');
    }
    final humans = snapshot.holders.whereType<HumanHolder>().length;
    if (humans != 1) {
      throw FormatException('a solo match has 1 human seat, not $humans');
    }
    // E02-REQ-09: the app cannot build a bot that it does not know, so the
    // match cannot go on. The keys of `botLevels` are the bot ids that
    // `createBot` knows.
    for (final holder in snapshot.holders) {
      if (holder case BotHolder(:final spec)
          when !botLevels.containsKey(spec.botId)) {
        throw FormatException('unknown bot ${spec.botId}');
      }
    }
    return snapshot;
  }

  void _enqueue(Future<void> Function() job) {
    _queue = _queue.then((_) => job()).catchError(_report);
  }

  /// A failure of the storage: the match goes on without its save, and the
  /// error goes to the log and to the error handler of Flutter.
  void _report(Object error, StackTrace stackTrace) {
    _log?.call('saved match: the storage failed: $error');
    FlutterError.reportError(
      FlutterErrorDetails(
        exception: error,
        stack: stackTrace,
        library: 'tichu_app',
        context: ErrorDescription(
          'while the app read or wrote the saved match',
        ),
      ),
    );
  }

  void _notify() {
    if (!_disposed) notifyListeners();
  }
}

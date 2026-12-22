import 'dart:collection';

/// The log lines of the packages, kept in memory. The packages do not
/// print: they write each line to a callback, and the app passes [add].
class AppLog {
  AppLog({this.maxLines = 500, DateTime Function()? now})
    : _now = now ?? DateTime.now;

  /// The log drops its oldest line when it holds this many lines.
  final int maxLines;

  final DateTime Function() _now;
  final ListQueue<String> _lines = ListQueue();

  /// The lines, oldest first. Each line starts with its time in ISO 8601
  /// UTC.
  List<String> get lines => List<String>.unmodifiable(_lines);

  void add(String line) {
    if (_lines.length >= maxLines) _lines.removeFirst();
    _lines.add('${_now().toUtc().toIso8601String()} $line');
  }
}

/// The log of the app.
final AppLog appLog = AppLog();

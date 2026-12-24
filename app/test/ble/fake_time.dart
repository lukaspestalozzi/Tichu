import 'dart:async';

import 'package:flutter_test/flutter_test.dart';

/// The clock and the timers of a test. Time goes on only when the test
/// says so: with [elapse].
class FakeTime {
  FakeTime([DateTime? start]) : _now = start ?? DateTime.utc(2026, 12, 23, 9);

  DateTime _now;
  int _created = 0;
  final List<_FakeTimer> _timers = [];

  /// The time of the test. The clock of the code under test.
  DateTime now() => _now;

  /// The number of timers that wait.
  int get pending => _timers.length;

  /// Starts a timer of the test time. The timer factory of the code under
  /// test.
  Timer createTimer(Duration duration, void Function() callback) {
    final timer = _FakeTimer(this, _now.add(duration), _created++, callback);
    _timers.add(timer);
    return timer;
  }

  /// Lets [duration] pass: runs each timer that is due in that time, in the
  /// order of the times, and lets the microtasks run after each one.
  Future<void> elapse(Duration duration) async {
    final end = _now.add(duration);
    await pumpEventQueue();
    while (true) {
      _FakeTimer? next;
      for (final timer in _timers) {
        if (timer.due.isAfter(end)) continue;
        if (next == null ||
            timer.due.isBefore(next.due) ||
            (timer.due == next.due && timer.order < next.order)) {
          next = timer;
        }
      }
      if (next == null) break;
      _timers.remove(next);
      _now = next.due;
      next.callback();
      await pumpEventQueue();
    }
    _now = end;
  }
}

class _FakeTimer implements Timer {
  _FakeTimer(this._time, this.due, this.order, this.callback);

  final FakeTime _time;
  final DateTime due;
  final int order;
  final void Function() callback;

  @override
  void cancel() => _time._timers.remove(this);

  @override
  bool get isActive => _time._timers.contains(this);

  @override
  int get tick => 0;
}

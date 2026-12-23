import 'dart:async';

import 'package:flutter/foundation.dart';
import 'package:tichu_engine/tichu_engine.dart';

import 'match_controller.dart';

/// The plays that lie on the table now. That is the open trick of the view,
/// and a finished trick for a little longer (E05-REQ-36): it lies still for
/// [rest], or until the next play, and then goes to the seat that takes it.
class TrickOnTable extends ChangeNotifier {
  TrickOnTable(this._controller)
    : _before = _controller.view,
      _firstRound = _controller.view.roundIndex {
    _plays = _before.trick;
    _id = _before.tricks.length;
    _lyingId = _id;
    _lyingCount = _plays.length;
    _controller.addListener(_onView);
  }

  static const Duration rest = Duration(seconds: 1);

  /// How long the cards of a trick move to the seat that takes it.
  static const Duration leave = Duration(milliseconds: 300);

  final MatchController _controller;
  SeatView _before;

  /// The phone asks for less motion: a trick goes with no movement
  /// (E05-REQ-37).
  bool lessMotion = false;

  late List<TrickPlay> _plays;
  late int _id;
  final int _firstRound;
  late final int _lyingId;
  late final int _lyingCount;
  Timer? _restTimer;
  Timer? _leaveTimer;
  ({int id, FinishedTrick trick})? _leaving;

  /// The plays of the trick, the oldest first. Empty when the table is free.
  List<TrickPlay> get plays => _plays;

  /// The number of the trick with the [plays], from 0 in each round.
  int get id => _id;

  /// The trick that moves to the seat that takes it, or null.
  ({int id, FinishedTrick trick})? get leaving => _leaving;

  /// True when the play at [index] of trick [id] lay there when the screen
  /// opened: it did not come from a seat.
  bool layBefore(int id, int index) =>
      _before.roundIndex == _firstRound &&
      id == _lyingId &&
      index < _lyingCount;

  /// True while a finished trick has not reached the seat that takes it.
  bool get isBusy => _restTimer != null || _leaving != null;

  /// True when the finished trick [id] has reached the seat that takes it.
  bool hasArrived(int id) =>
      !(_restTimer != null && id == _id) && id != _leaving?.id;

  void _onView() {
    final view = _controller.view;
    final before = _before;
    _before = view;
    if (view.roundIndex != before.roundIndex) {
      _stop();
      _plays = const [];
    }
    if (view.tricks.length > before.tricks.length &&
        view.roundIndex == before.roundIndex) {
      // A Dog is a whole trick in one view: the trick before it goes.
      if (_restTimer != null) _endRest();
      _plays = view.tricks.last.plays;
      _id = view.tricks.length - 1;
      _restTimer = Timer(rest, () {
        _endRest();
        notifyListeners();
      });
    }
    if (view.trick.isNotEmpty) {
      if (_restTimer != null) _endRest();
      _plays = view.trick;
      _id = view.tricks.length;
    } else if (_restTimer == null) {
      _plays = const [];
    }
    notifyListeners();
  }

  void _endRest() {
    _restTimer?.cancel();
    _restTimer = null;
    _plays = const [];
    if (lessMotion) return;
    _leaving = (id: _id, trick: _before.tricks[_id]);
    _leaveTimer?.cancel();
    _leaveTimer = Timer(leave, () {
      _leaving = null;
      notifyListeners();
    });
  }

  void _stop() {
    _restTimer?.cancel();
    _restTimer = null;
    _leaveTimer?.cancel();
    _leaving = null;
  }

  @override
  void dispose() {
    _stop();
    _controller.removeListener(_onView);
    super.dispose();
  }
}

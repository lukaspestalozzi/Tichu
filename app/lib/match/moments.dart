import 'dart:async';
import 'dart:math' as math;

import 'package:material_ui/material_ui.dart';
import 'package:tichu_engine/tichu_engine.dart';

import '../l10n/app_localizations.dart';
import '../look.dart';
import 'match_controller.dart';
import 'styles.dart';
import 'table_layout.dart';
import 'texts.dart';
import 'trick_on_table.dart';
import 'trick_pile.dart';

/// The big moments of a match: a Tichu call (E05-REQ-32) and a bomb
/// (E05-REQ-33). Each one shows for [duration] and waits for no tap.
///
/// A moment is what changed from one view to the next: a match that
/// resumes shows none.
class Moments extends ChangeNotifier {
  Moments(this._controller, this._trick) : _before = _controller.view {
    _trickId = _trick.id;
    _plays = _trick.plays.length;
    _trick.addListener(_onTable);
  }

  static const Duration duration = Duration(milliseconds: 1500);

  final MatchController _controller;
  final TrickOnTable _trick;
  SeatView _before;

  /// The trick on the table and the number of its plays, as they were.
  late int _trickId;
  late int _plays;

  /// The calls that did not show yet, and the one on the screen, first.
  final List<({int seat, TichuCall call})> _calls = [];
  Timer? _callTimer;
  int? _bomb;
  Timer? _bombTimer;

  /// The call on the screen, or null.
  ({int seat, TichuCall call})? get call =>
      _callTimer == null ? null : _calls.first;

  /// The index of the bomb in the trick on the table, or null.
  int? get bomb => _bomb;

  /// The place on the screen of the seat that played the [bomb], or null.
  int? get bombPosition =>
      _bomb == null ? null : _controller.positionOf(_trick.plays[_bomb!].seat);

  void _onTable() {
    final view = _controller.view;
    final before = _before;
    _before = view;
    final ended = view.phase == Phase.roundEnd || view.phase == Phase.matchEnd;
    if (ended && !_trick.isBusy) {
      _clear();
      notifyListeners();
      return;
    }
    if (view.roundIndex == before.roundIndex) {
      for (var seat = 0; seat < seatCount; seat++) {
        final call = view.calls[seat];
        if (call != TichuCall.none && call != before.calls[seat]) {
          _calls.add((seat: seat, call: call));
        }
      }
    }

    final plays = _trick.plays;
    final sameTrick =
        view.roundIndex == before.roundIndex && _trick.id == _trickId;
    if (!sameTrick || plays.isEmpty) _endBomb();
    final known = sameTrick ? _plays : 0;
    _trickId = _trick.id;
    _plays = plays.length;
    for (var i = known; i < plays.length; i++) {
      if (!plays[i].combination.isBomb) continue;
      _bomb = i;
      _bombTimer?.cancel();
      _bombTimer = Timer(duration, () {
        _endBomb();
        _nextCall();
        notifyListeners();
      });
    }
    // One moment at a time: a bomb ends the moment of a call.
    if (_bomb != null) _endCall();
    _nextCall();
    notifyListeners();
  }

  /// Shows the next call when the table is free for it. The question about
  /// Grand Tichu has the place of the word.
  void _nextCall() {
    if (_calls.isEmpty ||
        _callTimer != null ||
        _bomb != null ||
        _controller.canDecideGrandTichu) {
      return;
    }
    _callTimer = Timer(duration, () {
      _endCall();
      _nextCall();
      notifyListeners();
    });
  }

  void _endCall() {
    if (_callTimer == null) return;
    _callTimer!.cancel();
    _callTimer = null;
    _calls.removeAt(0);
  }

  void _endBomb() {
    _bombTimer?.cancel();
    _bomb = null;
  }

  void _clear() {
    _endCall();
    _calls.clear();
    _endBomb();
  }

  @override
  void dispose() {
    _clear();
    _trick.removeListener(_onTable);
    super.dispose();
  }
}

const TextStyle _wordStyle = TextStyle(
  fontFamily: Look.brush,
  height: 1,
  color: Look.onWood,
  shadows: [
    Shadow(color: Look.sheetShadow, offset: Offset(0, 3), blurRadius: 8),
  ],
);

/// The call in large letters across the table, with the name of its seat.
class CallMoment extends StatelessWidget {
  const CallMoment({
    super.key,
    required this.controller,
    required this.layout,
    required this.moment,
  });

  final MatchController controller;
  final TableLayout layout;
  final ({int seat, TichuCall call}) moment;

  @override
  Widget build(BuildContext context) {
    final l10n = AppLocalizations.of(context);
    final position = controller.positionOf(moment.seat);
    return Positioned(
      left: layout.pile.left,
      right: layout.pile.left,
      top: layout.size.height * 0.22,
      child: IgnorePointer(
        child: Semantics(
          liveRegion: true,
          child: Column(
            children: [
              FittedBox(
                fit: BoxFit.scaleDown,
                child: Transform.rotate(
                  angle: -4 * math.pi / 180,
                  child: Text(
                    callText(l10n, moment.call),
                    key: const Key('call-moment'),
                    style: _wordStyle.copyWith(
                      fontSize: layout.narrow ? 84 : 104,
                    ),
                  ),
                ),
              ),
              const SizedBox(height: 6),
              Text(
                position == 0
                    ? l10n.calledByYou
                    : l10n.calledBy(seatText(l10n, position)),
                key: const Key('call-moment-seat'),
                style: messageStyle,
              ),
            ],
          ),
        ),
      ),
    );
  }
}

/// The word "Bomb" beside the bomb, on the side of the player who plays it.
class BombMoment extends StatelessWidget {
  const BombMoment({
    super.key,
    required this.controller,
    required this.trick,
    required this.layout,
    required this.index,
  });

  final MatchController controller;
  final TrickOnTable trick;
  final TableLayout layout;

  /// The bomb in the trick.
  final int index;

  @override
  Widget build(BuildContext context) {
    final word = AppLocalizations.of(context).bomb;
    final style = _wordStyle.copyWith(fontSize: layout.narrow ? 34 : 46);
    final painter = TextPainter(
      text: TextSpan(text: word, style: style),
      textDirection: TextDirection.ltr,
      textScaler: MediaQuery.textScalerOf(context),
    )..layout();
    final size = painter.size;
    painter.dispose();
    final centre = bombCentre(
      layout,
      controller.positionOf(trick.plays[index].seat),
      placeTrick(controller, trick, layout)[index].bounds,
      size,
    );
    return Positioned(
      left: centre.dx - size.width / 2,
      top: centre.dy - size.height / 2,
      child: IgnorePointer(
        child: Semantics(
          liveRegion: true,
          child: Transform.rotate(
            angle: -6 * math.pi / 180,
            child: Text(word, key: const Key('bomb-moment'), style: style),
          ),
        ),
      ),
    );
  }
}

/// The middle of the word "Bomb" with [size] for a bomb at [play] of the
/// seat at [position], close to the player: beside or above the name at the
/// sides, under the name for the partner, and just above the hand for the player.
/// The word covers no card of the bomb.
Offset bombCentre(TableLayout layout, int position, Rect play, Size size) {
  const gap = 8.0;
  const edge = TableLayout.margin + TableLayout.seatWidth + gap;
  final width = layout.size.width;
  // Between the name and the bomb, or above the name when there is no room.
  (double, double) atSide(double room) => room >= size.width
      ? (edge + size.width / 2, play.top + size.height / 4)
      : (
          TableLayout.margin + size.width / 2,
          layout.seatTop - size.height / 2 - 4,
        );
  final right = atSide(width - edge - play.right - gap);
  final left = atSide(play.left - gap - edge);
  return switch (position) {
    0 => Offset(
      math.min(
        play.right + gap + size.width / 2,
        width - TableLayout.margin - size.width / 2,
      ),
      layout.handTop - TableLayout.raise - size.height / 2,
    ),
    1 => Offset(width - right.$1, right.$2),
    2 => Offset(
      width / 2 + (layout.narrow ? 20 : 60) + size.width / 2,
      play.top - size.height / 2 - 4,
    ),
    _ => Offset(left.$1, left.$2),
  };
}

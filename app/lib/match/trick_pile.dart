import 'dart:math' as math;

import 'package:material_ui/material_ui.dart' hide Card;
import 'package:tichu_engine/tichu_engine.dart';

import 'card_face.dart';
import 'match_controller.dart';
import 'seat_panel.dart';
import 'table_layout.dart';
import 'trick_on_table.dart';

/// Where one play of the open trick lies on the table.
final class PlacedPlay {
  const PlacedPlay({
    required this.position,
    required this.count,
    required this.centre,
    required this.cardWidth,
    required this.step,
    required this.angle,
  });

  /// The place of its seat on the screen, see [MatchController.seatAt].
  final int position;

  /// The number of cards.
  final int count;

  final Offset centre;
  final double cardWidth;

  /// From one card to the next.
  final double step;

  /// In degrees: the plays lie a little crooked.
  final double angle;

  // Equal places: a play on its way does not start again at each view.
  @override
  bool operator ==(Object other) =>
      other is PlacedPlay &&
      other.position == position &&
      other.count == count &&
      other.centre == centre &&
      other.cardWidth == cardWidth &&
      other.step == step &&
      other.angle == angle;

  @override
  int get hashCode =>
      Object.hash(position, count, centre, cardWidth, step, angle);

  Size get size =>
      Size(cardWidth + step * (count - 1), CardFace.heightFor(cardWidth));

  /// The rectangle around the crooked play.
  Rect get bounds {
    final turn = angle * math.pi / 180;
    final cos = math.cos(turn).abs();
    final sin = math.sin(turn).abs();
    return Rect.fromCenter(
      center: centre,
      width: size.width * cos + size.height * sin,
      height: size.width * sin + size.height * cos,
    );
  }

  PlacedPlay _scaled(Offset middle, double scale) => PlacedPlay(
    position: position,
    count: count,
    centre: middle + centre * scale,
    cardWidth: cardWidth * scale,
    step: step * scale,
    angle: angle,
  );

  PlacedPlay _moved(double dx, [double dy = 0]) => PlacedPlay(
    position: position,
    count: count,
    centre: centre + Offset(dx, dy),
    cardWidth: cardWidth,
    step: step,
    angle: angle,
  );
}

const double _topCard = 60;
const double _card = 46;

/// The angles of the beaten plays, one after the other.
const List<double> _tilts = [-3, 2.5, -1.5, 3.5, -2.5, 1.5];

/// Lays the plays of a trick on the table (E05-REQ-25): the last play in
/// the middle and larger, each beaten play on the side of its player, on
/// the earlier plays of that player. [plays] holds the place on the screen
/// and the number of cards of each play, oldest first. A later play lies
/// on an earlier one.
///
/// The pile gets smaller until it lies inside [layout].
List<PlacedPlay> layoutTrick(
  List<({int position, int count})> plays,
  TableLayout layout,
) {
  if (plays.isEmpty) return const [];
  final pile = _pile(plays);
  var scale = layout.pileScale;
  while (true) {
    final placed = _fit([
      for (final play in pile) play._scaled(layout.pileCentre, scale),
    ], layout);
    if (placed != null || scale < 0.3) {
      return placed ??
          [for (final play in pile) play._scaled(layout.pileCentre, scale)];
    }
    scale *= 0.95;
  }
}

/// [placed] with each side moved into its room, or null when it is too
/// large. The plays of the player and of the partner move to the side when
/// they must; the plays at the sides then keep clear of them, so that no
/// play hides the ranks of another.
List<PlacedPlay>? _fit(List<PlacedPlay> placed, TableLayout layout) {
  final result = [...placed];
  final last = placed.length - 1;
  List<int> beatenOf(int position) => [
    for (var i = 0; i < last; i++)
      if (placed[i].position == position) i,
  ];
  Rect boundsOf(List<int> group) =>
      [for (final i in group) result[i].bounds]
          .reduce((a, b) => a.expandToInclude(b));
  void move(List<int> group, double dx, double dy) {
    for (final i in group) {
      result[i] = result[i]._moved(dx, dy);
    }
  }

  for (final (group, room) in [
    ([last], layout.pile),
    (beatenOf(0), layout.ownPlays),
    (beatenOf(2), layout.pile),
  ]) {
    if (group.isEmpty) continue;
    final bounds = boundsOf(group);
    if (bounds.width > room.width || bounds.height > room.height) return null;
    move(
      group,
      _shift(bounds.left, bounds.right, room.left, room.right),
      _shift(bounds.top, bounds.bottom, room.top, room.bottom),
    );
  }
  final rows = [...beatenOf(0), ...beatenOf(2)];
  for (final position in const [1, 3]) {
    final group = beatenOf(position);
    if (group.isEmpty) continue;
    final room = layout.pile;
    var bounds = boundsOf(group);
    if (bounds.height > room.height) return null;
    move(group, 0, _shift(bounds.top, bounds.bottom, room.top, room.bottom));
    var push = 0.0;
    for (final a in group) {
      for (final b in rows) {
        final one = result[a].bounds;
        final other = result[b].bounds;
        // A touch hides no rank.
        final touch = result[a].cardWidth * 0.08;
        if (one.top > other.bottom - touch) continue;
        if (one.bottom < other.top + touch) continue;
        push = math.max(
          push,
          position == 3 ? one.right - other.left : other.right - one.left,
        );
      }
    }
    move(group, position == 3 ? -push : push, 0);
    bounds = boundsOf(group);
    if (bounds.left < room.left || bounds.right > room.right) return null;
  }
  return result;
}

double _shift(double from, double to, double min, double max) => from < min
    ? min - from
    : to > max
    ? max - to
    : 0;

/// The pile around (0, 0) at scale 1.
List<PlacedPlay> _pile(List<({int position, int count})> plays) {
  final last = plays.last;
  final beaten = plays.sublist(0, plays.length - 1);
  final counts = List.filled(seatCount, 0);
  for (final play in beaten) {
    counts[play.position]++;
  }
  // The play to beat lies a little towards its player.
  final top = PlacedPlay(
    position: last.position,
    count: last.count,
    centre: switch (last.position) {
      0 => const Offset(0, 4),
      1 => const Offset(22, 0),
      2 => const Offset(0, -4),
      _ => const Offset(-22, 0),
    },
    cardWidth: _topCard,
    step: last.count > 7 ? 24 : 29,
    angle: const [-1.5, 3.0, 1.5, -3.0][last.position] * _less(last.count),
  );
  double stepOf(int count) => _card * (count > 5 ? 0.42 : 0.46);
  double widthOf(int count) => _card + stepOf(count) * (count - 1);
  final height = CardFace.heightFor(_card);

  final seen = List.filled(seatCount, 0);
  // Where the next play of the partner and of the player starts.
  final rowWidth = List.filled(seatCount, 0.0);
  for (final play in beaten) {
    if (play.position.isEven) {
      rowWidth[play.position] += seen[play.position]++ == 0
          ? widthOf(play.count)
          : _rowGap(play.count, stepOf(play.count));
    }
  }
  final rowStart = [14 - rowWidth[0] / 2, 0.0, -14 - rowWidth[2] / 2, 0.0];
  seen.fillRange(0, seatCount, 0);

  final placed = <PlacedPlay>[];
  for (final (index, play) in beaten.indexed) {
    final position = play.position;
    final nth = seen[position]++;
    final width = widthOf(play.count);
    final step = stepOf(play.count);
    final Offset centre;
    if (position.isEven) {
      final start = rowStart[position];
      // The next play covers this one up to the last rank.
      rowStart[position] = start + _rowGap(play.count, step);
      centre = Offset(
        start + width / 2,
        position == 2 ? -104 + height / 2 : 110 - height / 2,
      );
    } else {
      final many = counts[position] > 2;
      final down = _card * (many ? 0.5 : 0.62);
      final y = (many ? -16 : 0) + (nth - (counts[position] - 1) / 2) * down;
      // Each play lies a little nearer to the middle than the one before.
      final inwards =
          math.min(nth, 4) * 6.0 - (counts[position] - 1) * 3 - (many ? 9 : 0);
      final out = top.size.width / 2 + width / 2;
      centre = position == 3
          ? Offset(top.centre.dx - out - 6 + inwards, y)
          : Offset(top.centre.dx + out + 10 - inwards, y);
    }
    placed.add(
      PlacedPlay(
        position: position,
        count: play.count,
        centre: centre,
        cardWidth: _card,
        step: step,
        angle: _tilts[(index * 2 + nth) % _tilts.length] * _less(play.count),
      ),
    );
  }

  return [...placed, top];
}

/// A long play lies straighter: its ends would go up and down too far.
double _less(int count) => count < 4 ? 1 : math.min(0.5, 2.4 / count);

/// From the start of a play to the start of the next one in a row: the
/// last card keeps its left half in view.
double _rowGap(int count, double step) => _card * 0.52 + step * (count - 1);

/// The places of the plays on the table.
List<PlacedPlay> placeTrick(
  MatchController controller,
  TrickOnTable trick,
  TableLayout layout,
) => layoutTrick([
  for (final play in trick.plays)
    (
      position: controller.positionOf(play.seat),
      count: play.combination.cards.length,
    ),
], layout);

/// A play of [count] cards at the seat at [position], small: a play comes
/// from there, and a won trick goes there. The plays of the player come out
/// of the hand.
PlacedPlay _atSeat(
  TableLayout layout,
  int position,
  int count, {
  bool fromHand = false,
}) {
  final hand = position == 0 && fromHand;
  final width = hand ? layout.handCard : 18.0;
  const side = TableLayout.margin + 40;
  return PlacedPlay(
    position: position,
    count: count,
    centre: switch (position) {
      0 =>
        hand
            ? Offset(layout.size.width / 2, layout.handTop + 20)
            : Offset(side, layout.buttonTop + TableLayout.buttonHeight / 2),
      1 => Offset(layout.size.width - side, layout.seatTop + 14),
      2 => Offset(layout.size.width / 2, 18),
      _ => Offset(side, layout.seatTop + 14),
    },
    cardWidth: width,
    step: width * 0.3,
    angle: 0,
  );
}

/// The trick on the table, and under it the trick that goes to the seat
/// that takes it (E05-REQ-35, E05-REQ-36).
class TrickPile extends StatelessWidget {
  const TrickPile({
    super.key,
    required this.controller,
    required this.trick,
    required this.layout,
  });

  /// How long a play moves from its seat to the middle, and the beaten play
  /// back to its player.
  static const Duration move = Duration(milliseconds: 250);

  final MatchController controller;
  final TrickOnTable trick;
  final TableLayout layout;

  @override
  Widget build(BuildContext context) {
    final placed = placeTrick(controller, trick, layout);
    final still = MediaQuery.disableAnimationsOf(context);
    final leaving = trick.leaving;

    // The key holds a play through its whole way: from the seat to the
    // middle, back to its player and to the seat that takes the trick.
    Widget play(
      int id,
      int index,
      TrickPlay play,
      PlacedPlay place, {
      required Key key,
      required Duration duration,
      bool isTop = false,
    }) => _MovingPlay(
      key: ValueKey((id, index)),
      from: trick.layBefore(id, index)
          ? place
          : _atSeat(layout, place.position, place.count, fromHand: true),
      to: place,
      duration: still ? Duration.zero : duration,
      builder: (place) => ExcludeSemantics(
        // A screen reader reads the trick on the table only.
        excluding: id == trick.leaving?.id,
        child: PilePlay(
          key: key,
          seat: play.seat,
          cards: cardsInPlayOrder(play.combination),
          place: place,
          isTop: isTop,
        ),
      ),
    );

    // The cards take no tap that is meant for a seat.
    return IgnorePointer(
      child: Stack(
        children: [
          if (leaving != null)
            for (final (index, each) in leaving.trick.plays.indexed)
              play(
                leaving.id,
                index,
                each,
                _atSeat(
                  layout,
                  controller.positionOf(leaving.trick.takenBy),
                  each.combination.cards.length,
                ),
                key: Key('leaving-play-$index'),
                duration: TrickOnTable.leave,
              ),
          for (final (index, place) in placed.indexed)
            play(
              trick.id,
              index,
              trick.plays[index],
              place,
              key: Key('trick-play-$index'),
              duration: move,
              isTop: index == placed.length - 1,
            ),
        ],
      ),
    );
  }
}

/// A play on its way to the place [to]. It starts at [from], and later at
/// the place where it is when [to] changes.
class _MovingPlay extends StatelessWidget {
  const _MovingPlay({
    super.key,
    required this.from,
    required this.to,
    required this.duration,
    required this.builder,
  });

  final PlacedPlay from;
  final PlacedPlay to;
  final Duration duration;
  final Widget Function(PlacedPlay place) builder;

  @override
  Widget build(BuildContext context) => Positioned.fill(
    child: TweenAnimationBuilder<PlacedPlay>(
      tween: _PlaceTween(begin: from, end: to),
      duration: duration,
      curve: Curves.easeOutCubic,
      builder: (context, place, _) => Stack(
        children: [
          Positioned(
            left: place.centre.dx - place.size.width / 2,
            top: place.centre.dy - place.size.height / 2,
            width: place.size.width,
            height: place.size.height,
            child: Transform.rotate(
              angle: place.angle * math.pi / 180,
              child: builder(place),
            ),
          ),
        ],
      ),
    ),
  );
}

class _PlaceTween extends Tween<PlacedPlay> {
  _PlaceTween({super.begin, super.end});

  @override
  PlacedPlay lerp(double t) {
    final a = begin!;
    final b = end!;
    double between(double from, double to) => from + (to - from) * t;
    return PlacedPlay(
      position: b.position,
      count: b.count,
      centre: Offset.lerp(a.centre, b.centre, t)!,
      cardWidth: between(a.cardWidth, b.cardWidth),
      step: between(a.step, b.step),
      angle: between(a.angle, b.angle),
    );
  }
}

/// The cards of one play in the pile.
class PilePlay extends StatelessWidget {
  const PilePlay({
    super.key,
    required this.seat,
    required this.cards,
    required this.place,
    required this.isTop,
  });

  final int seat;
  final List<Card> cards;
  final PlacedPlay place;

  /// True for the play to beat.
  final bool isTop;

  @override
  Widget build(BuildContext context) => Stack(
    clipBehavior: Clip.none,
    children: [
      for (final (i, card) in cards.indexed)
        Positioned(
          left: i * place.step,
          child: CardFace(
            card: card,
            width: place.cardWidth,
            inView: i == cards.length - 1
                ? 1
                : math.min(1, place.step / place.cardWidth),
          ),
        ),
    ],
  );
}

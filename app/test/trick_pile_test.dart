import 'dart:math' as math;

import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart' hide Card;
import 'package:tichu_app/match/table_layout.dart';
import 'package:tichu_app/match/trick_pile.dart';
import 'package:tichu_engine/tichu_engine.dart';

typedef Play = ({int position, int count});

/// [point] in the play [place]: (0, 0) is its top left corner before the
/// play turns.
Offset _onTable(PlacedPlay place, Offset point) {
  final turn = place.angle * math.pi / 180;
  final d = point - place.size.center(Offset.zero);
  return place.centre +
      Offset(
        d.dx * math.cos(turn) - d.dy * math.sin(turn),
        d.dx * math.sin(turn) + d.dy * math.cos(turn),
      );
}

/// True when the cards of [place] cover [point] on the table.
bool _covers(PlacedPlay place, Offset point) {
  final turn = -place.angle * math.pi / 180;
  final d = point - place.centre;
  final inPlay =
      Offset(
        d.dx * math.cos(turn) - d.dy * math.sin(turn),
        d.dx * math.sin(turn) + d.dy * math.cos(turn),
      ) +
      place.size.center(Offset.zero);
  return (Offset.zero & place.size).contains(inPlay);
}

/// A trick as it can happen: the number of cards of a play and how often a
/// play of that size can be beaten (long straights: more often than in any
/// real match), with one or two bombs at the end.
List<Play> _randomTrick(math.Random random) {
  final (count, most) = const [
    (1, 16),
    (1, 8),
    (2, 13),
    (3, 12),
    (5, 10),
    (4, 9),
    (6, 9),
    (7, 8),
    (8, 7),
    (9, 5),
    (10, 4),
    (11, 3),
    (12, 2),
    (13, 1),
    (14, 1),
  ][random.nextInt(15)];
  var seat = random.nextInt(seatCount);
  final trick = <Play>[];
  void play(int count) {
    trick.add((position: seat, count: count));
    // The next player who does not pass.
    seat = (seat + 1 + random.nextInt(3)) % seatCount;
  }

  for (var i = 1 + random.nextInt(most); i > 0; i--) {
    play(count);
  }
  if (random.nextInt(4) == 0) play(4);
  if (random.nextInt(12) == 0) play(5);
  return trick;
}

void main() {
  for (final size in const [
    Size(568, 320),
    Size(640, 360),
    Size(800, 360),
    Size(915, 412),
    Size(1180, 820),
  ]) {
    test('E05-REQ-25: the pile at ${size.width.toInt()} x '
        '${size.height.toInt()}: in its room, each play on its side, each '
        'rank in view', () {
      final random = math.Random(5);
      for (var i = 0; i < 4000; i++) {
        // The Dragon question comes after a trick of singles.
        final question = i % 8 == 0;
        final layout = TableLayout(size, question: question);
        final trick = question
            ? [
                for (var play = random.nextInt(14); play > 0; play--)
                  (position: random.nextInt(seatCount), count: 1),
                (position: 0, count: 1),
              ]
            : _randomTrick(random);
        final placed = layoutTrick(trick, layout);
        final reason = '$trick';
        expect(placed, hasLength(trick.length));

        final top = placed.last;
        for (final (index, place) in placed.indexed) {
          final isTop = index == placed.length - 1;
          // On no seat, no button and no card of the hand.
          final own = !isTop && place.position == 0;
          final room = (own ? layout.ownPlays : layout.pile).inflate(0.01);
          final bounds = place.bounds;
          expect(
            room.contains(bounds.topLeft) && room.contains(bounds.bottomRight),
            isTrue,
            reason: 'play $index at $bounds, room $room, $reason',
          );
          if (isTop) continue;
          expect(place.cardWidth, lessThan(top.cardWidth), reason: reason);
          expect(
            switch (place.position) {
              0 => place.centre.dy > top.centre.dy,
              1 => place.centre.dx > top.centre.dx,
              2 => place.centre.dy < top.centre.dy,
              _ => place.centre.dx < top.centre.dx,
            },
            isTrue,
            reason: 'play $index lies on the wrong side, $reason',
          );
          // The rank is in the top left corner of the visible part.
          for (var card = 0; card < place.count; card++) {
            final part = card == place.count - 1 ? place.cardWidth : place.step;
            final rank = _onTable(
              place,
              Offset(
                card * place.step + math.min(part, place.cardWidth * 0.4) / 2,
                place.size.height * 0.15,
              ),
            );
            for (final later in placed.skip(index + 1)) {
              expect(
                _covers(later, rank),
                isFalse,
                reason: 'card $card of play $index is hidden, $reason',
              );
            }
          }
        }
        // A player can read the ranks.
        expect(top.step, greaterThanOrEqualTo(8.5), reason: reason);
      }
    });
  }

  test('no trick, no pile', () {
    expect(layoutTrick(const [], TableLayout(const Size(800, 360))), isEmpty);
  });
}

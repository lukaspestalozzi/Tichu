import 'dart:math' as math;

import 'package:material_ui/material_ui.dart' hide Card;
import 'package:tichu_engine/tichu_engine.dart';

import '../l10n/app_localizations.dart';
import 'card_face.dart';
import 'match_controller.dart';
import 'seat_panel.dart';
import 'styles.dart';

/// What a seat shows in front of it while a trick is open: the cards of
/// its last play in the trick, and the word "passed" when it passed since
/// the top play.
final class SeatAction {
  const SeatAction({
    this.cards = const [],
    this.passed = false,
    this.isTop = false,
  });

  /// The cards of the last play of the seat, in the order of the table.
  /// Empty when the seat shows no play.
  final List<Card> cards;

  /// True when the seat passed since the top play of the trick.
  final bool passed;

  /// True when the play is the top play: the highest one, which wins the
  /// trick when every other seat passes.
  final bool isTop;

  bool get isNone => cards.isEmpty && !passed;
}

/// The last action of [seat] in the open trick of [view] (E01-REQ-42).
///
/// The seat shows its last play in the trick for as long as the trick is
/// open, as cards lie on a real table: a seat that played more than once
/// shows the last of its plays only. A seat that passed since the top play
/// shows "passed", on its cards when it has a play in the trick. The next
/// play takes the word away, because every seat may play again. The view
/// of the engine holds all of it: the screen adds no rule (INV-1).
SeatAction seatActionOf(SeatView view, int seat) {
  final passed = view.passes.contains(seat);
  final trick = view.trick;
  for (var i = trick.length - 1; i >= 0; i--) {
    if (trick[i].seat == seat) {
      return SeatAction(
        cards: cardsInPlayOrder(trick[i].combination),
        passed: passed,
        isTop: i == trick.length - 1,
      );
    }
  }
  return SeatAction(passed: passed);
}

/// The last action of one seat in the open trick, drawn in front of the
/// seat: its cards as a fan, or "passed".
///
/// The fan takes the room that its parent gives it: the cards overlap, and
/// then shrink, until all of them fit. The top play has a coloured border;
/// an earlier play is faded.
class SeatPlay extends StatelessWidget {
  const SeatPlay({
    super.key,
    required this.controller,
    required this.seat,
    this.maxCardWidth = defaultMaxCardWidth,
  });

  final MatchController controller;

  /// The seat, not its place on the screen.
  final int seat;

  /// The width of a card when the room is no limit.
  final double maxCardWidth;

  static const double defaultMaxCardWidth = 46;

  /// A fan first overlaps its cards down to this part of a card width.
  /// Then the cards shrink.
  static const double tightStep = 0.4;

  /// Cards do not shrink below this width: they overlap more instead.
  static const double minCardWidth = 20;

  /// How wide a play of [count] cards is when the room is no limit and a
  /// card is [cardWidth] wide.
  static double naturalWidth(int count, double cardWidth) =>
      cardWidth * (1 + CardFan.looseStep * (count - 1));

  /// The width of a card so that [count] cards fit [constraints].
  static double cardWidthFor(
    int count,
    BoxConstraints constraints,
    double maxCardWidth,
  ) {
    var width = math.min(
      maxCardWidth,
      constraints.maxHeight * CardFace.baseWidth / CardFace.baseHeight,
    );
    if (count > 1) {
      final fit = constraints.maxWidth / (1 + tightStep * (count - 1));
      if (fit < width) width = math.max(fit, math.min(width, minCardWidth));
    }
    return math.min(width, constraints.maxWidth);
  }

  @override
  Widget build(BuildContext context) {
    final action = seatActionOf(controller.view, seat);
    if (action.isNone) return const SizedBox.shrink();
    final colors = Theme.of(context).colorScheme;
    final Widget? passed = action.passed
        ? FittedBox(
            fit: BoxFit.scaleDown,
            child: Text(
              AppLocalizations.of(context).passed,
              key: Key('passed-seat-$seat'),
              style: smallText.copyWith(fontStyle: FontStyle.italic),
              maxLines: 1,
            ),
          )
        : null;
    final cards = action.cards;
    if (cards.isEmpty) return passed!;
    final play = LayoutBuilder(
      builder: (context, constraints) {
        final cardWidth = cardWidthFor(cards.length, constraints, maxCardWidth);
        // Too little room to tell one card from another.
        if (cardWidth < 8) return const SizedBox.shrink();
        final Widget fan = CardFan(
          cards: cards,
          cardWidth: cardWidth,
          maxWidth: constraints.maxWidth,
        );
        return Opacity(
          key: Key('play-seat-$seat'),
          opacity: action.isTop ? 1 : fadedOpacity,
          child: action.isTop
              ? DecoratedBox(
                  key: const Key('top-play'),
                  position: DecorationPosition.foreground,
                  decoration: BoxDecoration(
                    borderRadius: BorderRadius.circular(
                      6 * cardWidth / CardFace.baseWidth,
                    ),
                    border: Border.all(color: colors.primary, width: 2.5),
                  ),
                  child: fan,
                )
              : fan,
        );
      },
    );
    if (passed == null) return play;
    // The word lies on the faded cards, on a ground of its own.
    return Stack(
      alignment: Alignment.center,
      children: [
        play,
        DecoratedBox(
          decoration: BoxDecoration(
            color: colors.surface.withValues(alpha: 0.9),
            borderRadius: BorderRadius.circular(4),
          ),
          child: Padding(
            padding: const EdgeInsets.symmetric(horizontal: 4, vertical: 1),
            child: passed,
          ),
        ),
      ],
    );
  }

  /// The opacity of a play that is not the top play.
  static const double fadedOpacity = 0.55;
}

/// The plays of the 3 other seats, in the middle of the table: the play of
/// the seat on the left lies at the left panel, the play of the partner
/// under the top panel and the play of the seat on the right at the right
/// panel (E01-REQ-42). The play of the player lies above the hand, beside
/// the panel of the player; the action bar draws it.
///
/// The 3 plays share the width by what they need: a long straight gets
/// more room than a single card.
class TablePlays extends StatelessWidget {
  const TablePlays({super.key, required this.controller});

  final MatchController controller;

  /// The room between 2 plays.
  static const double _gap = 8;

  /// A play at the side keeps this distance from the top panel and from
  /// the bottom, so it lies nearer to its own panel than to the top panel.
  static const double _sideInset = 8;

  /// The play of the partner keeps this distance from the side panels.
  static const double _topInset = 12;

  /// The width that "passed" gets.
  static const double _passedWidth = 64;

  @override
  Widget build(BuildContext context) {
    final view = controller.view;
    // The seats on the left, at the top and on the right.
    final seats = [
      controller.seatAt(3),
      controller.seatAt(2),
      controller.seatAt(1),
    ];
    final actions = [for (final seat in seats) seatActionOf(view, seat)];
    if (actions.every((action) => action.isNone)) {
      return const SizedBox.shrink();
    }
    return Padding(
      padding: const EdgeInsets.symmetric(horizontal: 4),
      child: LayoutBuilder(
        builder: (context, constraints) {
          final width = constraints.maxWidth;
          final height = constraints.maxHeight;
          // One card size for the 3 plays.
          final cardWidth = math.min(
            SeatPlay.defaultMaxCardWidth,
            (height - 2 * _sideInset) *
                CardFace.baseWidth /
                CardFace.baseHeight,
          );
          if (cardWidth < 8 || width < 3 * _gap) {
            return const SizedBox.shrink();
          }
          final natural = [
            for (final action in actions)
              action.isNone
                  ? 0.0
                  : action.passed
                  ? _passedWidth
                  : SeatPlay.naturalWidth(action.cards.length, cardWidth),
          ];
          final shown = natural.where((need) => need > 0).length;
          final room = width - _gap * (shown - 1);
          final need = natural.fold(0.0, (sum, each) => sum + each);
          final scale = need > room ? room / need : 1.0;
          final left = natural[0] * scale;
          final right = natural[2] * scale;
          // The play of the partner: in the middle, between the 2 others.
          final from = math.max(_topInset, left == 0 ? 0.0 : left + _gap);
          final to =
              width - math.max(_topInset, right == 0 ? 0.0 : right + _gap);
          final top = math.max(0.0, math.min(natural[1] * scale, to - from));
          final topLeft = math.min(
            math.max((width - top) / 2, from),
            math.max(from, to - top),
          );

          Widget play(int index) => SeatPlay(
            controller: controller,
            seat: seats[index],
            maxCardWidth: cardWidth,
          );
          return Stack(
            children: [
              if (left > 0)
                Positioned(
                  left: 0,
                  top: 0,
                  bottom: 0,
                  width: left,
                  child: Align(alignment: Alignment.centerLeft, child: play(0)),
                ),
              if (top > 0)
                Positioned(
                  left: topLeft,
                  top: 0,
                  bottom: 0,
                  width: top,
                  child: Align(alignment: Alignment.topCenter, child: play(1)),
                ),
              if (right > 0)
                Positioned(
                  right: 0,
                  top: 0,
                  bottom: 0,
                  width: right,
                  child: Align(
                    alignment: Alignment.centerRight,
                    child: play(2),
                  ),
                ),
            ],
          );
        },
      ),
    );
  }
}

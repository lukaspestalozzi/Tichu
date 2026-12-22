import 'dart:math' as math;

import 'package:material_ui/material_ui.dart' hide Card;
import 'package:tichu_engine/tichu_engine.dart';
import 'package:tichu_table/tichu_table.dart' show BotHolder, HumanHolder;

import '../l10n/app_localizations.dart';
import 'card_face.dart';
import 'match_controller.dart';
import 'styles.dart';
import 'texts.dart';

/// What the player may see of one seat: who holds it, what a bot at the
/// seat may know (INV-2), the number of cards, the call, the finish place,
/// a mark for the seat at turn and the last action in the open trick.
///
/// The panel of another seat shows no hand card of that seat: the view of
/// the game session holds none (E01-REQ-29).
class SeatPanel extends StatelessWidget {
  const SeatPanel({
    super.key,
    required this.controller,
    required this.position,
    this.wide = false,
  });

  final MatchController controller;

  /// The place on the screen, see [MatchController.seatAt].
  final int position;

  /// True for a panel that is wider than high: the partner at the top and
  /// the player at the bottom.
  final bool wide;

  @override
  Widget build(BuildContext context) {
    final l10n = AppLocalizations.of(context);
    final colors = Theme.of(context).colorScheme;
    final view = controller.view;
    final seat = controller.seatAt(position);
    final holder = controller.holders[seat];
    final atTurn = view.turn == seat;
    final call = view.calls[seat];
    final place = view.finishOrder.indexOf(seat) + 1;

    final name = switch (holder) {
      _ when position == 0 => seatText(l10n, 0),
      BotHolder() => '${seatText(l10n, position)} · ${l10n.holderBot}',
      HumanHolder(:final name) when name.isEmpty => seatText(l10n, position),
      HumanHolder(:final name) => '${seatText(l10n, position)} · $name',
    };
    final facts = <Widget>[
      Text(
        name,
        key: Key('seat-$seat-name'),
        style: strongText,
        maxLines: 1,
        overflow: TextOverflow.ellipsis,
      ),
      if (position != 0)
        Text(
          l10n.cardCount(view.cardCounts[seat]),
          key: Key('seat-$seat-count'),
          style: smallText,
        ),
      if (call != TichuCall.none)
        Text(
          callText(l10n, call),
          key: Key('seat-$seat-call'),
          style: strongText.copyWith(color: colors.error),
        ),
      if (place > 0)
        Text(
          l10n.finishPlace(place),
          key: Key('seat-$seat-place'),
          style: smallText,
        ),
      if (atTurn)
        Text(
          l10n.atTurn,
          key: Key('seat-$seat-turn'),
          style: strongText.copyWith(color: colors.primary),
        ),
    ];
    final information = holder is BotHolder
        ? Text(
            informationText(l10n, holder.spec.information),
            key: Key('seat-$seat-information'),
            style: smallText.copyWith(color: colors.onSurfaceVariant),
            // INV-2: this text is never cut. A side panel gives it every
            // line that it needs; the wide panel shrinks it to one line.
            maxLines: wide ? 1 : null,
          )
        : null;
    final lastAction = _LastAction(controller: controller, seat: seat);

    return Container(
      key: Key('seat-$seat'),
      margin: const EdgeInsets.all(2),
      padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 3),
      clipBehavior: Clip.hardEdge,
      decoration: BoxDecoration(
        color: atTurn ? colors.primaryContainer : colors.surfaceContainerLow,
        borderRadius: BorderRadius.circular(8),
        border: Border.all(
          color: atTurn ? colors.primary : colors.outlineVariant,
          width: atTurn ? 2 : 1,
        ),
      ),
      child: wide
          ? Row(
              children: [
                Expanded(
                  child: SingleChildScrollView(
                    physics: const NeverScrollableScrollPhysics(),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: information == null
                          ? [Wrap(spacing: 10, children: facts)]
                          : [
                              // One line each, so that the information
                              // stays inside the panel.
                              _OneLine(
                                child: Row(
                                  mainAxisSize: MainAxisSize.min,
                                  spacing: 10,
                                  children: facts,
                                ),
                              ),
                              _OneLine(child: information),
                            ],
                    ),
                  ),
                ),
                const SizedBox(width: 6),
                lastAction,
              ],
            )
          : SingleChildScrollView(
              physics: const NeverScrollableScrollPhysics(),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  facts.first,
                  ?information,
                  Wrap(spacing: 10, children: facts.sublist(1)),
                  const SizedBox(height: 4),
                  lastAction,
                ],
              ),
            ),
    );
  }
}

/// Shows [child] on one line and shrinks it when the line is too short.
class _OneLine extends StatelessWidget {
  const _OneLine({required this.child});

  final Widget child;

  @override
  Widget build(BuildContext context) => FittedBox(
    fit: BoxFit.scaleDown,
    alignment: Alignment.centerLeft,
    child: child,
  );
}

/// The last action of a seat in the open trick: its cards, or "passed".
class _LastAction extends StatelessWidget {
  const _LastAction({required this.controller, required this.seat});

  final MatchController controller;
  final int seat;

  @override
  Widget build(BuildContext context) {
    final view = controller.view;
    if (view.passes.contains(seat)) {
      return Text(
        AppLocalizations.of(context).passed,
        key: Key('seat-$seat-passed'),
        style: smallText.copyWith(fontStyle: FontStyle.italic),
      );
    }
    for (final play in view.trick.reversed) {
      if (play.seat == seat) {
        return CardFan(
          key: Key('seat-$seat-cards'),
          cards: play.combination.cards,
          cardWidth: 26,
          maxWidth: 104,
        );
      }
    }
    return const SizedBox.shrink();
  }
}

/// Cards in a row that overlap.
class CardFan extends StatelessWidget {
  const CardFan({
    super.key,
    required this.cards,
    required this.cardWidth,
    this.maxWidth = double.infinity,
  });

  final List<Card> cards;
  final double cardWidth;
  final double maxWidth;

  @override
  Widget build(BuildContext context) {
    final count = cards.length;
    var step = cardWidth * 0.58;
    if (count > 1) {
      step = math.min(step, (maxWidth - cardWidth) / (count - 1));
    }
    return SizedBox(
      width: cardWidth + step * (count - 1),
      height: CardFace.heightFor(cardWidth),
      child: Stack(
        children: [
          for (var i = 0; i < count; i++)
            Positioned(
              left: i * step,
              top: 0,
              child: CardFace(card: cards[i], width: cardWidth),
            ),
        ],
      ),
    );
  }
}

/// The open trick: every play with its seat, oldest first. The top play is
/// the last one.
class TrickView extends StatelessWidget {
  const TrickView({super.key, required this.controller});

  final MatchController controller;

  @override
  Widget build(BuildContext context) {
    final l10n = AppLocalizations.of(context);
    final trick = controller.view.trick;
    if (trick.isEmpty) return const SizedBox.shrink();
    return LayoutBuilder(
      builder: (context, constraints) {
        // The cards shrink when the table is low.
        final cardWidth = math.min(
          42.0,
          (constraints.maxHeight - 18) *
              CardFace.baseWidth /
              CardFace.baseHeight,
        );
        if (cardWidth < 8) return const SizedBox.shrink();
        return Center(
          child: SingleChildScrollView(
            key: const Key('trick'),
            scrollDirection: Axis.horizontal,
            // The newest play stays in sight.
            reverse: true,
            child: Row(
              crossAxisAlignment: CrossAxisAlignment.end,
              children: [
                for (var i = 0; i < trick.length; i++)
                  Padding(
                    padding: const EdgeInsets.symmetric(horizontal: 5),
                    child: Opacity(
                      opacity: i == trick.length - 1 ? 1 : 0.55,
                      child: Column(
                        key: Key('trick-$i'),
                        mainAxisSize: MainAxisSize.min,
                        children: [
                          SizedBox(
                            height: 15,
                            child: Text(
                              seatText(
                                l10n,
                                controller.positionOf(trick[i].seat),
                              ),
                              style: smallText,
                            ),
                          ),
                          CardFan(
                            cards: trick[i].combination.cards,
                            cardWidth: cardWidth,
                          ),
                        ],
                      ),
                    ),
                  ),
              ],
            ),
          ),
        );
      },
    );
  }
}

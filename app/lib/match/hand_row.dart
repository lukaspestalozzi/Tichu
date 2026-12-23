import 'dart:math' as math;

import 'package:flutter/gestures.dart' show DragStartBehavior;
import 'package:material_ui/material_ui.dart' hide Card;
import 'package:tichu_engine/tichu_engine.dart';

import '../l10n/app_localizations.dart';
import 'card_face.dart';
import 'match_controller.dart';
import 'table_layout.dart';
import 'texts.dart';

/// The hand of the player: all cards face up in one row. The cards overlap
/// when the row is too narrow. A card that fits no legal play with the
/// selected cards is dim (E01-REQ-44); a tap selects it all the same. A card
/// from the exchange names the seat that gave it (E01-REQ-47).
///
/// The player can draw a card along the row to another place (E05-REQ-45).
/// The other cards make room while the card is under the finger.
class HandRow extends StatefulWidget {
  const HandRow({super.key, required this.controller, required this.cardWidth});

  final MatchController controller;
  final double cardWidth;

  @override
  State<HandRow> createState() => _HandRowState();
}

class _HandRowState extends State<HandRow> {
  static const double _raise = TableLayout.raise;

  /// The card under the finger, or null, and the place of its left edge in
  /// the row. The finger can go past the end of the row, the card can't.
  (Card, double)? _drawn;

  void _drop(Card card) {
    if (_drawn?.$1 == card) setState(() => _drawn = null);
  }

  @override
  Widget build(BuildContext context) {
    final controller = widget.controller;
    final cardWidth = widget.cardWidth;
    final hand = controller.hand;
    final selected = controller.selected;
    final inSlot = controller.exchangeSlots.whereType<Card>().toSet();
    // The card left the row under the finger: its gesture has no end.
    if (_drawn case (final card, _)
        when !hand.contains(card) || inSlot.contains(card)) {
      _drawn = null;
    }
    final givers = controller.exchangeGivers;
    final l10n = AppLocalizations.of(context);
    final dimmed = controller.dimmedCards;
    return Padding(
      padding: const EdgeInsets.symmetric(horizontal: 10),
      child: SizedBox(
        key: const Key('hand'),
        height: CardFace.heightFor(cardWidth) + _raise,
        child: LayoutBuilder(
          builder: (context, constraints) {
            final count = hand.length;
            var step = cardWidth + 1.5;
            if (count > 1) {
              step = math.min(
                step,
                (constraints.maxWidth - cardWidth) / (count - 1),
              );
            }
            final width = count == 0 ? 0.0 : cardWidth + step * (count - 1);
            final left = (constraints.maxWidth - width) / 2;
            void draw(Card card, double by) {
              if (_drawn case (final drawn, final from) when drawn == card) {
                setState(() => _drawn = (card, from + by));
                controller.moveCard(card, ((from + by - left) / step).round());
              }
            }

            final drawn = _drawn?.$1;
            return Stack(
              children: [
                // The card under the finger lies on the others.
                for (final i in [
                  for (var i = 0; i < count; i++)
                    if (hand[i] != drawn) i,
                  if (drawn != null) hand.indexOf(drawn),
                ])
                  // A card that lies in an exchange slot leaves a gap.
                  if (!inSlot.contains(hand[i]))
                    AnimatedPositioned(
                      key: ValueKey(hand[i]),
                      duration:
                          drawn == null ||
                              drawn == hand[i] ||
                              MediaQuery.disableAnimationsOf(context)
                          ? Duration.zero
                          : const Duration(milliseconds: 120),
                      left: drawn == hand[i]
                          ? _drawn!.$2.clamp(
                              0,
                              constraints.maxWidth - cardWidth,
                            )
                          : left + i * step,
                      top: selected.contains(hand[i]) ? 0 : _raise,
                      // A screen reader hears no scroll actions: the hand is
                      // sorted for it.
                      child: GestureDetector(
                        excludeFromSemantics: true,
                        dragStartBehavior: DragStartBehavior.down,
                        // One finger at a time.
                        onHorizontalDragStart: (_) => setState(
                          () => _drawn ??= (hand[i], left + i * step),
                        ),
                        onHorizontalDragUpdate: (details) =>
                            draw(hand[i], details.delta.dx),
                        onHorizontalDragEnd: (_) => _drop(hand[i]),
                        onHorizontalDragCancel: () => _drop(hand[i]),
                        child: GestureDetector(
                          key: Key('hand-${hand[i]}'),
                          onTap: () => controller.tapCard(hand[i]),
                          child: CardFace(
                            card: hand[i],
                            width: cardWidth,
                            dimmed: dimmed.contains(hand[i]),
                            inView: i == count - 1 || hand[i] == drawn
                                ? 1
                                : math.min(1, step / cardWidth),
                            giver: switch (givers[hand[i]]) {
                              final place? => seatText(l10n, place),
                              null => null,
                            },
                          ),
                        ),
                      ),
                    ),
              ],
            );
          },
        ),
      ),
    );
  }
}

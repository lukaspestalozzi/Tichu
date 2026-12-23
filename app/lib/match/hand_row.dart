import 'dart:math' as math;

import 'package:material_ui/material_ui.dart' hide Card;
import 'package:tichu_engine/tichu_engine.dart';

import '../l10n/app_localizations.dart';
import 'card_face.dart';
import 'match_controller.dart';
import 'texts.dart';

/// The hand of the player: all cards face up in one row. The cards overlap
/// when the row is too narrow. A card that fits no legal play with the
/// selected cards is dim (E01-REQ-44); a tap selects it all the same. A card
/// from the exchange names the seat that gave it (E01-REQ-47).
class HandRow extends StatelessWidget {
  const HandRow({super.key, required this.controller});

  final MatchController controller;

  static const double _cardWidth = CardFace.baseWidth;
  static const double _raise = 10;

  @override
  Widget build(BuildContext context) {
    final hand = controller.hand;
    final selected = controller.selected;
    final inSlot = controller.exchangeSlots.whereType<Card>().toSet();
    final received = controller.receivedCards;
    final givers = controller.exchangeGivers;
    final l10n = AppLocalizations.of(context);
    final dimmed = controller.dimmedCards;
    return Padding(
      padding: const EdgeInsets.symmetric(horizontal: 8),
      child: SizedBox(
        key: const Key('hand'),
        height: CardFace.baseHeight + _raise + 2,
        child: LayoutBuilder(
          builder: (context, constraints) {
            final count = hand.length;
            var step = _cardWidth + 4;
            if (count > 1) {
              step = math.min(
                step,
                (constraints.maxWidth - _cardWidth) / (count - 1),
              );
            }
            final width = count == 0 ? 0.0 : _cardWidth + step * (count - 1);
            final left = (constraints.maxWidth - width) / 2;
            return Stack(
              children: [
                for (var i = 0; i < count; i++)
                  // A card that lies in an exchange slot leaves a gap.
                  if (!inSlot.contains(hand[i]))
                    Positioned(
                      left: left + i * step,
                      top: selected.contains(hand[i]) ? 0 : _raise,
                      child: GestureDetector(
                        key: Key('hand-${hand[i]}'),
                        onTap: () => controller.tapCard(hand[i]),
                        child: CardFace(
                          card: hand[i],
                          marked: received.contains(hand[i]),
                          dimmed: dimmed.contains(hand[i]),
                          inView: i == count - 1
                              ? 1
                              : math.min(1, step / _cardWidth),
                          giver: switch (givers[hand[i]]) {
                            final place? => seatText(l10n, place),
                            null => null,
                          },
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

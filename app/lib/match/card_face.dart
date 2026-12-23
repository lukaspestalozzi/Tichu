import 'dart:math' as math;

import 'package:material_ui/material_ui.dart' hide Card;
import 'package:tichu_engine/tichu_engine.dart';

import '../l10n/app_localizations.dart';
import 'texts.dart';

/// The face of one card, drawn in code: the rank and a suit symbol for a
/// suit card, the name for a special card. The app has no image file of a
/// card.
///
/// The face is drawn for a card of 52 by 76 and scaled to [width].
class CardFace extends StatelessWidget {
  const CardFace({
    super.key,
    required this.card,
    this.width = baseWidth,
    this.marked = false,
    this.dimmed = false,
    this.inView = 1,
    this.giver,
  });

  static const double baseWidth = 52;
  static const double baseHeight = 76;

  /// The height of a card that is [width] wide.
  static double heightFor(double width) => width * baseHeight / baseWidth;

  final Card card;
  final double width;

  /// Draws a coloured border, for a card that the player got in the
  /// exchange.
  final bool marked;

  /// Draws the card grey and pale, for a hand card that fits no legal play
  /// with the selected cards. The card stays opaque: a card under it does
  /// not shine through.
  final bool dimmed;

  /// The part of the width, from the left edge, that stays in view when
  /// another card lies on this one: 1 for a card with nothing on it. The
  /// rank of a suit card shrinks to that part, so a 10 does not read as
  /// a 1.
  final double inView;

  /// The name of the seat that gave the card in the exchange. It lies on a
  /// strip at the bottom of the card, also on a dimmed card. Null for no
  /// strip.
  final String? giver;

  static const Color _giverColour = Color(0xFFB34700);
  static const Color _dimColour = Color(0xA6B0B0B0);

  @override
  Widget build(BuildContext context) {
    final l10n = AppLocalizations.of(context);
    return Semantics(
      label: switch (giver) {
        final giver? => l10n.cardFrom(cardName(l10n, card), giver),
        null => cardName(l10n, card),
      },
      // The label names the card; the texts on the face repeat it.
      excludeSemantics: true,
      child: SizedBox(
        width: width,
        height: heightFor(width),
        child: FittedBox(
          child: SizedBox(
            width: baseWidth,
            height: baseHeight,
            child: Stack(
              fit: StackFit.expand,
              children: [
                DecoratedBox(
                  position: DecorationPosition.background,
                  decoration: BoxDecoration(
                    color: _background(card),
                    borderRadius: BorderRadius.circular(6),
                    border: Border.all(
                      color: marked
                          ? const Color(0xFFEF6C00)
                          : const Color(0xFF616161),
                      width: marked ? 3 : 1,
                    ),
                  ),
                  child: DecoratedBox(
                    position: DecorationPosition.foreground,
                    decoration: BoxDecoration(
                      color: dimmed ? _dimColour : null,
                      borderRadius: BorderRadius.circular(6),
                    ),
                    child: Padding(
                      padding: const EdgeInsets.all(4),
                      child: card.isSuited
                          ? _SuitedFace(
                              card: card,
                              rank: rankText(l10n, card.rank),
                              // Without the padding and the edge of the next
                              // card.
                              rankRoom: inView >= 1
                                  ? null
                                  : math.max(4, baseWidth * inView - 6),
                            )
                          : _SpecialFace(
                              card: card,
                              name: cardName(l10n, card),
                            ),
                    ),
                  ),
                ),
                if (giver case final giver?) _strip(giver),
              ],
            ),
          ),
        ),
      ),
    );
  }

  /// The strip with the name of the giver, in the part of the card that
  /// stays in view.
  Widget _strip(String giver) => Align(
    alignment: Alignment.bottomLeft,
    child: Container(
      key: Key('giver-$card'),
      width: baseWidth,
      height: 20,
      padding: EdgeInsets.only(left: 3, right: 3 + baseWidth * (1 - inView)),
      decoration: const BoxDecoration(
        color: _giverColour,
        borderRadius: BorderRadius.vertical(bottom: Radius.circular(6)),
      ),
      child: FittedBox(
        fit: BoxFit.scaleDown,
        child: Text(
          giver,
          maxLines: 1,
          style: const TextStyle(
            fontSize: 13,
            fontWeight: FontWeight.w700,
            color: Color(0xFFFFFFFF),
          ),
        ),
      ),
    ),
  );

  static Color _background(Card card) {
    if (card == Card.mahJong) return const Color(0xFFE8F5E9);
    if (card == Card.dog) return const Color(0xFFE0E0E0);
    if (card == Card.phoenix) return const Color(0xFFFFE0B2);
    if (card == Card.dragon) return const Color(0xFFFFCDD2);
    return const Color(0xFFFFFFFF);
  }
}

/// The colour of each suit.
Color suitColor(Suit suit) => switch (suit) {
  Suit.jade => const Color(0xFF2E7D32),
  Suit.sword => const Color(0xFF212121),
  Suit.pagoda => const Color(0xFF1565C0),
  Suit.star => const Color(0xFFC62828),
};

class _SuitedFace extends StatelessWidget {
  const _SuitedFace({required this.card, required this.rank, this.rankRoom});

  final Card card;
  final String rank;

  /// The width for the rank, or null when the whole card is in view.
  final double? rankRoom;

  @override
  Widget build(BuildContext context) {
    final suit = card.suit!;
    final color = suitColor(suit);
    final room = rankRoom;
    final Widget rankLabel = Text(
      rank,
      maxLines: 1,
      softWrap: false,
      overflow: TextOverflow.clip,
      style: TextStyle(
        fontSize: 22,
        height: 1,
        fontWeight: FontWeight.w700,
        color: color,
      ),
    );
    return Stack(
      children: [
        Align(
          alignment: Alignment.topLeft,
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              if (room == null)
                rankLabel
              else
                SizedBox(
                  width: room,
                  height: 22,
                  child: FittedBox(
                    fit: BoxFit.scaleDown,
                    alignment: Alignment.centerLeft,
                    child: rankLabel,
                  ),
                ),
              const SizedBox(height: 2),
              CustomPaint(
                size: const Size.square(16),
                painter: SuitPainter(suit, color),
              ),
            ],
          ),
        ),
        Align(
          alignment: Alignment.bottomRight,
          child: CustomPaint(
            size: const Size.square(24),
            painter: SuitPainter(suit, color.withValues(alpha: 0.3)),
          ),
        ),
      ],
    );
  }
}

class _SpecialFace extends StatelessWidget {
  const _SpecialFace({required this.card, required this.name});

  final Card card;
  final String name;

  @override
  Widget build(BuildContext context) {
    const color = Color(0xFF212121);
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        SizedBox(
          height: 22,
          child: card == Card.mahJong
              ? const Text(
                  '1',
                  style: TextStyle(
                    fontSize: 22,
                    height: 1,
                    fontWeight: FontWeight.w700,
                    color: color,
                  ),
                )
              : null,
        ),
        Expanded(
          child: Center(
            child: FittedBox(
              fit: BoxFit.scaleDown,
              child: Text(
                name,
                maxLines: 1,
                softWrap: false,
                style: const TextStyle(
                  fontSize: 13,
                  fontWeight: FontWeight.w700,
                  color: color,
                ),
              ),
            ),
          ),
        ),
        const SizedBox(height: 22),
      ],
    );
  }
}

/// Draws the symbol of a suit: a gem for Jade, a sword, a pagoda of 3
/// roofs, a star.
class SuitPainter extends CustomPainter {
  const SuitPainter(this.suit, this.color);

  final Suit suit;
  final Color color;

  @override
  void paint(Canvas canvas, Size size) {
    final paint = Paint()
      ..color = color
      ..style = PaintingStyle.fill;
    final w = size.width;
    final h = size.height;
    Path polygon(List<(double, double)> points) {
      final path = Path()..moveTo(points.first.$1 * w, points.first.$2 * h);
      for (final (x, y) in points.skip(1)) {
        path.lineTo(x * w, y * h);
      }
      return path..close();
    }

    switch (suit) {
      case Suit.jade:
        canvas.drawPath(
          polygon(const [
            (0.5, 0.0),
            (0.95, 0.3),
            (0.95, 0.7),
            (0.5, 1.0),
            (0.05, 0.7),
            (0.05, 0.3),
          ]),
          paint,
        );
      case Suit.sword:
        canvas
          ..drawPath(
            polygon(const [
              (0.5, 0.0),
              (0.63, 0.16),
              (0.63, 0.62),
              (0.37, 0.62),
              (0.37, 0.16),
            ]),
            paint,
          )
          ..drawRect(
            Rect.fromLTRB(0.12 * w, 0.62 * h, 0.88 * w, 0.74 * h),
            paint,
          )
          ..drawRect(Rect.fromLTRB(0.43 * w, 0.74 * h, 0.57 * w, h), paint);
      case Suit.pagoda:
        canvas
          ..drawPath(
            polygon(const [(0.5, 0.0), (0.74, 0.3), (0.26, 0.3)]),
            paint,
          )
          ..drawPath(
            polygon(const [
              (0.38, 0.36),
              (0.62, 0.36),
              (0.88, 0.64),
              (0.12, 0.64),
            ]),
            paint,
          )
          ..drawPath(
            polygon(const [(0.3, 0.7), (0.7, 0.7), (1.0, 1.0), (0.0, 1.0)]),
            paint,
          );
      case Suit.star:
        final points = <(double, double)>[];
        for (var i = 0; i < 10; i++) {
          final radius = i.isEven ? 0.5 : 0.21;
          final angle = -math.pi / 2 + i * math.pi / 5;
          points.add((
            0.5 + radius * math.cos(angle),
            0.5 + radius * math.sin(angle),
          ));
        }
        canvas.drawPath(polygon(points), paint);
    }
  }

  @override
  bool shouldRepaint(SuitPainter oldDelegate) =>
      oldDelegate.suit != suit || oldDelegate.color != color;
}

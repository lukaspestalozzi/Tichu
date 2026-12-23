import 'dart:math' as math;

import 'package:material_ui/material_ui.dart' hide Card;
import 'package:tichu_engine/tichu_engine.dart';

import '../l10n/app_localizations.dart';
import '../look.dart';
import 'card_art.dart';
import 'texts.dart';

/// The face of one card, drawn in code from the pictures in
/// `card_art.dart`: the rank with the suit under it at the top left, and at
/// the bottom right the suit, a figure or a large suit. A special card is
/// one picture.
///
/// The face is drawn for a card of 52 by 76 and scaled to [width].
class CardFace extends StatelessWidget {
  const CardFace({
    super.key,
    required this.card,
    this.width = baseWidth,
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

  /// Draws the card dark and pale, for a hand card that fits no legal play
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
      child: _CardPaper(
        width: width,
        children: [
          CustomPaint(painter: CardPainter(card)),
          if (card.isSuited) _rank(rankText(l10n, card.rank)),
          if (dimmed)
            const DecoratedBox(
              decoration: BoxDecoration(
                color: Look.dim,
                borderRadius: _CardPaper.corner,
              ),
            ),
          if (giver case final giver?) _strip(giver),
        ],
      ),
    );
  }

  Widget _rank(String rank) {
    const left = 3.0;
    // A 10 is as wide as the suit under it is far from the figure.
    const widest = 20.0;
    return Positioned(
      left: left,
      top: 1,
      // Without the edge of the next card.
      width: math.max(4, math.min(widest, baseWidth * inView - left - 1.5)),
      height: 25,
      child: FittedBox(
        fit: BoxFit.scaleDown,
        alignment: Alignment.centerLeft,
        child: Text(
          rank,
          maxLines: 1,
          softWrap: false,
          // The rank is a part of the picture: it does not grow with the
          // font of the phone.
          textScaler: TextScaler.noScaling,
          style: TextStyle(
            fontFamily: Look.brush,
            fontSize: 22,
            height: 1.1,
            fontWeight: FontWeight.w400,
            letterSpacing: rank.length > 1 ? -1.5 : 0,
            color: suitColor(card.suit!),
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
      height: 18,
      padding: EdgeInsets.only(left: 3, right: 3 + baseWidth * (1 - inView)),
      decoration: const BoxDecoration(
        color: Look.ink,
        borderRadius: BorderRadius.vertical(bottom: Radius.circular(4)),
      ),
      child: FittedBox(
        fit: BoxFit.scaleDown,
        child: Text(
          giver,
          maxLines: 1,
          textScaler: TextScaler.noScaling,
          style: const TextStyle(
            fontFamily: Look.font,
            fontSize: 13,
            fontWeight: FontWeight.w700,
            color: Look.paper,
          ),
        ),
      ),
    ),
  );
}

/// The back of a card.
class CardBack extends StatelessWidget {
  const CardBack({super.key, this.width = CardFace.baseWidth});

  final double width;

  @override
  Widget build(BuildContext context) => _CardPaper(
    width: width,
    children: const [CustomPaint(painter: _BackPainter())],
  );
}

/// The paper of a card with its edge and its shadow, [width] wide.
/// [children] lie on it, in the size of [CardFace.baseWidth].
class _CardPaper extends StatelessWidget {
  const _CardPaper({required this.width, required this.children});

  static const BorderRadius corner = BorderRadius.all(Radius.circular(4));

  final double width;
  final List<Widget> children;

  @override
  Widget build(BuildContext context) => SizedBox(
    width: width,
    height: CardFace.heightFor(width),
    child: FittedBox(
      child: Container(
        width: CardFace.baseWidth,
        height: CardFace.baseHeight,
        decoration: const BoxDecoration(
          color: Look.paper,
          borderRadius: corner,
          boxShadow: [
            BoxShadow(
              color: Look.cardShadow,
              offset: Offset(0, 1),
              blurRadius: 2,
            ),
          ],
        ),
        foregroundDecoration: BoxDecoration(
          borderRadius: corner,
          border: Border.all(color: Look.edge, width: 0.8),
        ),
        child: ClipRRect(
          borderRadius: corner,
          child: Stack(fit: StackFit.expand, children: children),
        ),
      ),
    ),
  );
}

/// The colour of each suit.
Color suitColor(Suit suit) => switch (suit) {
  Suit.jade => Look.jade,
  Suit.sword => Look.sword,
  Suit.pagoda => Look.pagoda,
  Suit.star => Look.star,
};

List<ArtShape> _symbol(Suit suit) => switch (suit) {
  Suit.jade => jadeSymbol,
  Suit.sword => swordSymbol,
  Suit.pagoda => pagodaSymbol,
  Suit.star => starSymbol,
};

/// Draws the picture of a card without its rank. The drawings are made for
/// a card 100 wide.
class CardPainter extends CustomPainter {
  const CardPainter(this.card);

  final Card card;

  @override
  void paint(Canvas canvas, Size size) {
    canvas.scale(size.width / 100);
    final suit = card.suit;
    if (suit == null) {
      _draw(canvas, art, Look.ink);
      return;
    }
    final colour = suitColor(suit);
    void at(double x, double y, double scale, List<ArtShape> art) {
      canvas
        ..save()
        ..translate(x, y)
        ..scale(scale);
      _draw(canvas, art, colour);
      canvas.restore();
    }

    at(8, 50, 0.31, _symbol(suit));
    switch (card.rank) {
      case Card.jackRank || Card.queenRank || Card.kingRank:
        at(33, 59, 0.7, art);
      case Card.aceRank:
        at(33, 76, 0.58, art);
      default:
        at(50, 97, 0.4, art);
    }
  }

  /// The large drawing of the card: the whole picture of a special card, or
  /// what lies at the bottom right of a suit card.
  List<ArtShape> get art {
    if (card.suit case final suit?) {
      return switch (card.rank) {
        Card.jackRank => jackFigure,
        Card.queenRank => queenFigure,
        Card.kingRank => kingFigure,
        _ => _symbol(suit),
      };
    }
    if (card == Card.mahJong) return mahJongPicture;
    if (card == Card.dog) return dogPicture;
    if (card == Card.phoenix) return phoenixPicture;
    return dragonPicture;
  }

  @override
  bool shouldRepaint(CardPainter oldDelegate) => oldDelegate.card != card;
}

class _BackPainter extends CustomPainter {
  const _BackPainter();

  @override
  void paint(Canvas canvas, Size size) {
    canvas
      ..scale(size.width / 100)
      ..drawRRect(
        RRect.fromLTRBR(6, 6, 94, 140, const Radius.circular(4)),
        Paint()..color = Look.ochreDark,
      );
    for (var row = 0; row < 11; row++) {
      for (var column = 0; column < 8; column++) {
        canvas
          ..save()
          ..translate(9 + column * 10.6, 9 + row * 11.8)
          ..scale(0.076);
        _draw(
          canvas,
          _symbol(Suit.values[(column + 2 * row) % Suit.values.length]),
          Look.paper,
        );
        canvas.restore();
      }
    }
  }

  @override
  bool shouldRepaint(_BackPainter oldDelegate) => false;
}

/// Draws the symbol of a suit: a jade stone, a sword, a pagoda, a star.
class SuitPainter extends CustomPainter {
  const SuitPainter(this.suit, this.color);

  final Suit suit;
  final Color color;

  @override
  void paint(Canvas canvas, Size size) {
    canvas.scale(size.width / 100, size.height / 100);
    _draw(canvas, _symbol(suit), color);
  }

  @override
  bool shouldRepaint(SuitPainter oldDelegate) =>
      oldDelegate.suit != suit || oldDelegate.color != color;
}

/// Draws [art]. [suit] is the colour of its parts in the suit colour.
void _draw(Canvas canvas, List<ArtShape> art, Color suit) {
  Color colourOf(ArtColour colour) => switch (colour) {
    ArtColour.suit => suit,
    ArtColour.ink => Look.ink,
    ArtColour.paper => Look.paper,
    ArtColour.ochre => Look.ochre,
    ArtColour.jade => Look.jade,
    ArtColour.pagoda => Look.pagoda,
    ArtColour.star => Look.star,
  };
  for (final shape in art) {
    final path = artPath(shape);
    if (shape.fill case final fill?) {
      canvas.drawPath(path, Paint()..color = colourOf(fill));
    }
    if (shape.line case final line?) {
      canvas.drawPath(
        path,
        Paint()
          ..color = colourOf(line)
          ..style = PaintingStyle.stroke
          ..strokeWidth = shape.width
          ..strokeCap = StrokeCap.round
          ..strokeJoin = StrokeJoin.round,
      );
    }
  }
}

final Map<ArtShape, Path> _paths = Map.identity();

final RegExp _token = RegExp(r'[A-Z]|-?[0-9]*\.?[0-9]+');

/// The path of [shape], read one time.
Path artPath(ArtShape shape) => _paths.putIfAbsent(shape, () {
  final path = Path()
    ..fillType = shape.evenOdd ? PathFillType.evenOdd : PathFillType.nonZero;
  final tokens = _token
      .allMatches(shape.path)
      .map((match) => match[0]!)
      .iterator;
  double next() {
    tokens.moveNext();
    return double.parse(tokens.current);
  }

  // Each command stands before its numbers, also when it repeats.
  while (tokens.moveNext()) {
    switch (tokens.current) {
      case 'M':
        path.moveTo(next(), next());
      case 'L':
        path.lineTo(next(), next());
      case 'Q':
        path.quadraticBezierTo(next(), next(), next(), next());
      case 'C':
        path.cubicTo(next(), next(), next(), next(), next(), next());
      case 'Z':
        path.close();
      case final token:
        throw FormatException('no path command: $token', shape.path);
    }
  }
  return path;
});

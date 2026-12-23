import 'package:flutter/foundation.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart' hide Card;
import 'package:tichu_app/l10n/app_localizations.dart';
import 'package:tichu_app/look.dart';
import 'package:tichu_app/match/card_art.dart';
import 'package:tichu_app/match/card_face.dart';
import 'package:tichu_engine/tichu_engine.dart';

/// E05 story 1: the pictures of the cards and the look of the app.
void main() {
  Future<void> pumpCard(
    WidgetTester tester,
    Widget child, {
    double textScale = 1,
  }) => tester.pumpWidget(
    MaterialApp(
      theme: woodTheme,
      localizationsDelegates: AppLocalizations.localizationsDelegates,
      supportedLocales: AppLocalizations.supportedLocales,
      home: MediaQuery.withClampedTextScaling(
        minScaleFactor: textScale,
        maxScaleFactor: textScale == 1 ? 1 : textScale,
        child: Center(child: child),
      ),
    ),
  );

  test('E05-REQ-21: every drawing is a path inside its box', () {
    const drawings = {
      'jade': (jadeSymbol, 100.0),
      'sword': (swordSymbol, 100.0),
      'pagoda': (pagodaSymbol, 100.0),
      'star': (starSymbol, 100.0),
      'jack': (jackFigure, 120.0),
      'queen': (queenFigure, 120.0),
      'king': (kingFigure, 120.0),
      'mah jong': (mahJongPicture, 146.0),
      'dog': (dogPicture, 146.0),
      'phoenix': (phoenixPicture, 146.0),
      'dragon': (dragonPicture, 146.0),
    };
    for (final MapEntry(key: name, value: (art, height)) in drawings.entries) {
      expect(art, isNotEmpty, reason: name);
      // A small part of a figure may lie outside: the card cuts it off.
      final box = Rect.fromLTRB(0, 0, 100, height).inflate(13);
      for (final shape in art) {
        final bounds = artPath(shape).getBounds();
        expect(bounds.isEmpty && shape.line == null, isFalse, reason: name);
        expect(box.contains(bounds.topLeft), isTrue, reason: '$name $bounds');
        expect(
          box.contains(bounds.bottomRight),
          isTrue,
          reason: '$name $bounds',
        );
        expect(shape.fill ?? shape.line, isNotNull, reason: name);
      }
    }
  });

  test('E05-REQ-21: each card has its own drawing', () {
    const drawings = {
      '7j': jadeSymbol,
      'Ts': swordSymbol,
      'Ap': pagodaSymbol,
      '2r': starSymbol,
      'Jj': jackFigure,
      'Qs': queenFigure,
      'Kr': kingFigure,
      'Mah': mahJongPicture,
      'Dog': dogPicture,
      'Phx': phoenixPicture,
      'Dra': dragonPicture,
    };
    for (final MapEntry(key: card, value: art) in drawings.entries) {
      expect(CardPainter(parseCards(card).single).art, same(art), reason: card);
    }
  });

  testWidgets('E05-REQ-21: the 56 cards and the back draw with no error', (
    tester,
  ) async {
    await pumpCard(
      tester,
      Wrap(
        children: [
          for (var id = 0; id < Card.count; id++)
            CardFace(card: Card(id), width: 30),
          const CardBack(width: 30),
        ],
      ),
    );
    expect(find.byType(CardFace), findsNWidgets(56));
    // A suit card has its rank as a text, a special card is one picture.
    expect(find.byType(Text), findsNWidgets(52));
    expect(tester.takeException(), isNull);
  });

  testWidgets('a rank does not grow with the font of the phone', (
    tester,
  ) async {
    final card = CardFace(card: parseCards('Kj').single, width: 100);
    await pumpCard(tester, card);
    final size = tester.getSize(find.text('K'));
    await pumpCard(tester, card, textScale: 2);
    expect(tester.getSize(find.text('K')), size);
  });

  testWidgets('E05-REQ-23: the licences of both fonts are in the app', (
    tester,
  ) async {
    registerFontLicences();
    final entries = await tester.runAsync(LicenseRegistry.licenses.toList);
    for (final font in [Look.font, Look.brush]) {
      final licence = entries!.singleWhere(
        (entry) => entry.packages.contains(font),
      );
      expect(
        licence.paragraphs.map((paragraph) => paragraph.text).join(' '),
        contains('SIL OPEN FONT LICENSE'),
      );
    }
  });

  testWidgets('E05-REQ-22: the main button is ochre, and an outline when it '
      'is off', (tester) async {
    for (final on in [true, false]) {
      await pumpCard(
        tester,
        FilledButton(onPressed: on ? () {} : null, child: const Text('Play')),
      );
      await tester.pumpAndSettle();
      final material = tester.widget<Material>(
        find.descendant(
          of: find.byType(FilledButton),
          matching: find.byType(Material),
        ),
      );
      expect(material.color, on ? Look.ochre : const Color(0x00000000));
    }
  });
}

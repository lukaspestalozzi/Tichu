import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart' hide Card;
import 'package:tichu_app/l10n/app_localizations.dart';
import 'package:tichu_app/match/texts.dart';
import 'package:tichu_bots/tichu_bots.dart';
import 'package:tichu_engine/tichu_engine.dart';

Map<String, dynamic> readArb(String name) =>
    jsonDecode(File('lib/l10n/$name').readAsStringSync())
        as Map<String, dynamic>;

/// The keys of the texts: not the `@` entries with the placeholders.
Set<String> textKeys(Map<String, dynamic> arb) => {
  for (final key in arb.keys)
    if (!key.startsWith('@')) key,
};

/// The placeholders of a text, for example `{count}`.
Set<String> placeholders(String text) => {
  for (final match in RegExp(r'\{(\w+)[,}]').allMatches(text)) match.group(1)!,
};

void main() {
  final en = readArb('app_en.arb');
  final de = readArb('app_de.arb');

  group('arb files (INV-7, E01-REQ-35)', () {
    test('every key of app_en.arb has a German text, and no other key '
        'exists', () {
      expect(textKeys(de), textKeys(en));
      expect(textKeys(en).length, greaterThan(80));
    });

    test('no text is empty', () {
      for (final arb in [en, de]) {
        for (final key in textKeys(arb)) {
          expect((arb[key] as String).trim(), isNotEmpty, reason: key);
        }
      }
    });

    test('each German text has the placeholders of the English text', () {
      for (final key in textKeys(en)) {
        expect(
          placeholders(de[key] as String),
          placeholders(en[key] as String),
          reason: key,
        );
      }
    });

    test('German uses Swiss spelling: no ß', () {
      for (final key in textKeys(de)) {
        expect(de[key] as String, isNot(contains('ß')), reason: key);
      }
    });

    test('the app supports English first, then German', () {
      // The first supported locale is the one of a phone with any other
      // language.
      expect(AppLocalizations.supportedLocales, const [
        Locale('en'),
        Locale('de'),
      ]);
    });
  });

  group('codes of the packages', () {
    final locales = {
      for (final locale in AppLocalizations.supportedLocales)
        locale: lookupAppLocalizations(locale),
    };

    test('every RejectReason has a text of its own in both languages '
        '(E01-REQ-31)', () {
      final byLocale = <Locale, Set<String>>{};
      locales.forEach((locale, l10n) {
        final texts = {
          for (final reason in RejectReason.values)
            rejectReasonText(l10n, reason),
        };
        expect(texts, hasLength(RejectReason.values.length), reason: '$locale');
        expect(texts, everyElement(isNotEmpty));
        byLocale[locale] = texts;
      });
      // The German texts are not the English ones.
      expect(
        byLocale[const Locale('de')]!.intersection(
          byLocale[const Locale('en')]!,
        ),
        isEmpty,
      );
    });

    test('every InformationAccess has a text in both languages '
        '(E01-REQ-33)', () {
      locales.forEach((locale, l10n) {
        for (final access in InformationAccess.values) {
          expect(informationText(l10n, access), isNotEmpty, reason: '$locale');
        }
      });
      expect(
        informationText(
          locales[const Locale('en')]!,
          InformationAccess.seatView,
        ),
        'It sees only what a player in this seat sees.',
      );
      expect(
        informationText(
          locales[const Locale('de')]!,
          InformationAccess.seatView,
        ),
        'Er sieht nur, was ein Spieler auf diesem Platz sieht.',
      );
    });

    test('every card has a name of its own in both languages', () {
      locales.forEach((locale, l10n) {
        final names = {for (final card in fullDeck()) cardName(l10n, card)};
        expect(names, hasLength(Card.count), reason: '$locale');
      });
      final german = locales[const Locale('de')]!;
      expect(cardName(german, Card.dragon), 'Drache');
      expect(cardName(german, Card.parse('Qs')), 'Schwert D');
      expect(
        cardName(locales[const Locale('en')]!, Card.parse('Tj')),
        'Jade 10',
      );
    });

    test('seats, calls and ranks have texts', () {
      locales.forEach((locale, l10n) {
        expect({
          for (var position = 0; position < 4; position++)
            seatText(l10n, position),
        }, hasLength(4));
        expect(() => seatText(l10n, 4), throwsArgumentError);
        expect(callText(l10n, TichuCall.none), isEmpty);
        expect(callText(l10n, TichuCall.tichu), 'Tichu');
        expect(callText(l10n, TichuCall.grandTichu), isNotEmpty);
        expect({
          for (var rank = 2; rank <= Card.aceRank; rank++) rankText(l10n, rank),
        }, hasLength(13));
      });
    });
  });
}

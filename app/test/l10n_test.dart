import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart' hide Card;
import 'package:tichu_app/l10n/app_localizations.dart';
import 'package:tichu_app/match/texts.dart';
import 'package:tichu_app/table/table_controller.dart';
import 'package:tichu_app/table/tables_screen.dart';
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

    test('every TableProblem has a text of its own in both languages '
        '(E03-REQ-47, E03-REQ-48)', () {
      final byLocale = <Locale, Set<String>>{};
      locales.forEach((locale, l10n) {
        final texts = {
          for (final problem in TableProblem.values)
            tableProblemText(l10n, problem),
        };
        expect(texts, hasLength(TableProblem.values.length), reason: '$locale');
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
      // A closed table and a lost table read the same on the list and in
      // the match.
      locales.forEach((locale, l10n) {
        expect(
          tableProblemText(l10n, TableProblem.tableClosed),
          l10n.tableProblemClosed,
        );
        expect(
          tableProblemText(l10n, TableProblem.tableLost),
          l10n.tableProblemLost,
        );
      });
    });

    test('the texts of the Bluetooth table (story 4 of E03): German is not '
        'English, and each text shows what it is given', () {
      final table = [
        for (final key in textKeys(en))
          if (key.startsWith('table') ||
              key.startsWith('playerName') ||
              key == 'playWithFriends')
            key,
      ];
      expect(table.length, greaterThan(35));
      for (final key in table) {
        // "Bot: {level}" is the same in both languages.
        if (key == 'tableBot') continue;
        expect(de[key], isNot(en[key]), reason: key);
      }
      // The name of a table in the list: the name of its host.
      locales.forEach((locale, l10n) {
        expect(l10n.tableOfHost('Anna'), contains('Anna'));
        expect(l10n.tableBot('X'), contains('X'));
        expect(l10n.tableTarget(500), contains('500'));
        expect(
          l10n.tableLimits(40, '1 s'),
          allOf(contains('40'), contains('1 s')),
        );
      });
    });

    test('the texts of a player who drops and comes back (story 5 of E03): '
        'German is not English, and each text shows what it is given', () {
      for (final key in [
        'seatWaits',
        'seatBotFor',
        'seatAway',
        'seatStandInQuestion',
        for (final key in textKeys(en))
          if (key.startsWith('tableRejoin')) key,
      ]) {
        expect(de[key], isNot(en[key]), reason: key);
      }
      locales.forEach((locale, l10n) {
        for (final text in [
          l10n.seatBotFor('Anna'),
          l10n.tableWaitsFor('Anna'),
          l10n.tablePlayerWaits('Anna'),
          l10n.tableGiveSeatQuestion('Anna'),
          l10n.tableRejoinText('Anna'),
          l10n.tableRejoinLooking('Anna'),
        ]) {
          expect(text, contains('Anna'), reason: '$locale');
        }
        expect(l10n.tableDrops(12, 34), matches(RegExp('12.*34')));
        expect(l10n.tableSeatedAfter(56), contains('56'));
      });
    });

    test('the texts of the settings and of the app log (story 2 of E04): '
        'German is not English, but for the names of the 2 languages and '
        'the word "Build"', () {
      final keys = [
        for (final key in textKeys(en))
          if (key.startsWith('settings') || key.startsWith('appLog')) key,
      ];
      expect(keys.length, greaterThan(15));
      const same = {
        'settingsLanguageEnglish': 'English',
        'settingsLanguageGerman': 'Deutsch',
        'settingsBuild': 'Build {number}',
      };
      for (final key in keys) {
        if (same[key] case final text?) {
          expect((en[key], de[key]), (text, text));
        } else {
          expect(de[key], isNot(en[key]), reason: key);
        }
      }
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

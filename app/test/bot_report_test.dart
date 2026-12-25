import 'package:flutter/rendering.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart' hide Card;
import 'package:tichu_app/bot_levels.dart';
import 'package:tichu_app/l10n/app_localizations.dart';
import 'package:tichu_app/match/texts.dart';
import 'package:tichu_bots/tichu_bots.dart';
import 'package:tichu_engine/tichu_engine.dart';
import 'package:tichu_table/tichu_table.dart'
    show BotReport, BotSeatReport, SeatHolder;

import 'support.dart';

/// The end of a match that the team of the player wins.
SeatView matchEnd() => seatView(
  phase: Phase.matchEnd,
  cardCounts: [0, 5, 0, 7],
  finishOrder: [0, 2],
  calls: [
    TichuCall.tichu,
    TichuCall.none,
    TichuCall.none,
    TichuCall.grandTichu,
  ],
  result: const RoundResult(
    cardPoints: [200, 0],
    callPoints: [100, -200],
    doubleVictory: true,
  ),
  totals: [1040, 615],
  roundIndex: 7,
);

/// The end of a round that does not end the match.
SeatView roundEnd() => seatView(
  phase: Phase.roundEnd,
  cardCounts: [0, 0, 3, 0],
  finishOrder: [1, 0, 3],
  result: const RoundResult(
    cardPoints: [35, 65],
    callPoints: [0, 0],
    doubleVictory: false,
  ),
  totals: [35, 65],
);

/// The heuristic bot on the left, the random bot as the partner and the
/// search bot at level 3 on the right.
final List<SeatHolder> mixedHolders = botHolders(
  const BotSpec(botId: HeuristicBot.id, level: 1, seed: 7),
  const BotSpec(botId: RandomBot.id, seed: 6),
  const BotSpec(botId: SearchBot.id, level: 3, seed: 5),
);

const Duration _short = Duration(microseconds: 400);
const Duration _six = Duration(milliseconds: 6);
const Duration _long = Duration(milliseconds: 3900);

void main() {
  group('E02-REQ-19 levels on the match result', () {
    for (final (locale, line) in [
      ('en', 'Bots: Left Rules · Partner Random · Right Search, strong'),
      ('de', 'Bots: Links Regeln · Partner Zufall · Rechts Suche, stark'),
    ]) {
      testWidgets('at the end of a match one line under the winning team '
          'names the level of each bot seat ($locale)', (tester) async {
        await pumpMatch(
          tester,
          matchEnd(),
          locale: Locale(locale),
          holders: mixedHolders,
        );
        expect(textOf(tester, 'bot-levels'), line);
        // Under the winning team and over the points.
        final levels = tester.getRect(byKey('bot-levels'));
        expect(
          levels.top,
          greaterThanOrEqualTo(tester.getRect(byKey('winner')).bottom),
        );
        expect(
          levels.bottom,
          lessThanOrEqualTo(tester.getRect(byKey('total-own')).top),
        );
      });
    }

    testWidgets('the line names the level of the holders, also for bots '
        'of one kind and for the match that the opponents win', (tester) async {
      // The holders of a match of E01: 3 random bots.
      final session = await pumpMatch(tester, matchEnd());
      expect(
        textOf(tester, 'bot-levels'),
        'Bots: Left Random · Partner Random · Right Random',
      );
      session.publish(
        sessionView(
          seatView(
            phase: Phase.matchEnd,
            finishOrder: [1, 3],
            result: const RoundResult(
              cardPoints: [0, 200],
              callPoints: [0, 0],
              doubleVictory: true,
            ),
            totals: [300, 1100],
          ),
          holders: botHolders(
            const BotSpec(botId: SearchBot.id, level: 2, seed: 1),
            const BotSpec(botId: SearchBot.id, level: 3, seed: 2),
            const BotSpec(botId: HeuristicBot.id, level: 1, seed: 3),
          ),
        ),
      );
      await tester.pump();
      expect(textOf(tester, 'winner'), 'The opponents win the match');
      expect(
        textOf(tester, 'bot-levels'),
        'Bots: Left Search · Partner Search, strong · Right Rules',
      );
    });

    testWidgets('E02-REQ-16: the match result and the bot report name the '
        '2 search levels of a match that was started with Left "Search", '
        'Partner "Search, strong" and Right "Rules"', (tester) async {
      // The bot specifications that a new solo match seats for the levels.
      await pumpMatch(
        tester,
        matchEnd(),
        holders: botHolders(
          searchBotLevel.spec(7),
          searchStrongBotLevel.spec(6),
          rulesBotLevel.spec(5),
        ),
        botReport: botReportOf([_long, _long, _six]),
      );
      expect(
        textOf(tester, 'bot-levels'),
        'Bots: Left Search (40 deals, 1\u00a0s) · '
        'Partner Search, strong (200 deals, 4\u00a0s) · Right Rules',
      );
      await tester.tap(byKey('bot-report'));
      await tester.pumpAndSettle();
      expect(textOf(tester, 'report-level-3'), 'Search (40 deals, 1\u00a0s)');
      expect(
        textOf(tester, 'report-level-2'),
        'Search, strong (200 deals, 4\u00a0s)',
      );
      expect(textOf(tester, 'report-level-1'), 'Rules');
    });

    for (final (locale, line, levels) in [
      (
        'en',
        'Bots: Left Search (80 deals, 2\u00a0s) · Partner Search · Right Rules',
        ['Search (80 deals, 2\u00a0s)', 'Search', 'Rules'],
      ),
      (
        'de',
        'Bots: Links Suche (80 Verteilungen, 2\u00a0s) · Partner Suche · '
            'Rechts Regeln',
        ['Suche (80 Verteilungen, 2\u00a0s)', 'Suche', 'Regeln'],
      ),
    ]) {
      testWidgets('E04-REQ-27: the match result and the bot report name the '
          'limits of a search bot beside its level, and the level alone for a '
          'bot with no limits or with one ($locale)', (tester) async {
        await pumpMatch(
          tester,
          matchEnd(),
          locale: Locale(locale),
          holders: botHolders(
            searchBotLevel
                .withLimits(deals: 80, budget: const Duration(seconds: 2))
                .spec(7),
            const BotSpec(botId: SearchBot.id, level: 2, seed: 6, playouts: 80),
            rulesBotLevel.spec(5),
          ),
          botReport: botReportOf([_long, _long, _six]),
        );
        expect(textOf(tester, 'bot-levels'), line);
        await tester.tap(byKey('bot-report'));
        await tester.pumpAndSettle();
        expect([
          for (final seat in [3, 2, 1]) textOf(tester, 'report-level-$seat'),
        ], levels);
      });
    }

    testWidgets('a bot level with no name in the app shows its bot id', (
      tester,
    ) async {
      await pumpMatch(
        tester,
        matchEnd(),
        holders: botHolders(
          const BotSpec(botId: 'later', level: 5, seed: 1),
          const BotSpec(botId: RandomBot.id, seed: 2),
          const BotSpec(botId: 'oracle', level: 9, seed: 3),
        ),
      );
      expect(
        textOf(tester, 'bot-levels'),
        'Bots: Left later · Partner Random · Right oracle',
      );
    });

    testWidgets('the end of a round that does not end the match has no '
        'line of the levels and no button "Bot report"', (tester) async {
      await pumpMatch(
        tester,
        roundEnd(),
        holders: mixedHolders,
        botReport: botReportOf([_short, _six, _long]),
      );
      expect(byKey('result'), findsOneWidget);
      expect(byKey('next-round'), findsOneWidget);
      expect(byKey('bot-levels'), findsNothing);
      expect(byKey('bot-report'), findsNothing);
      expect(find.text('Bot report'), findsNothing);
    });
  });

  group('E02-REQ-11 bot report', () {
    for (final (locale, report, home) in [
      ('en', 'Bot report', 'Home'),
      ('de', 'Bot-Bericht', 'Zum Start'),
    ]) {
      testWidgets('the match result has the button "$report" beside '
          '"$home"', (tester) async {
        // The font of a phone: the test font is far wider, and the 2
        // buttons then lie one under the other.
        await tester.runAsync(loadPhoneFont);
        await pumpMatch(
          tester,
          matchEnd(),
          locale: Locale(locale),
          holders: mixedHolders,
          botReport: botReportOf([_short, _six, _long]),
        );
        expect(
          find.descendant(of: byKey('bot-report'), matching: find.text(report)),
          findsOneWidget,
        );
        expect(
          find.descendant(of: byKey('back-home'), matching: find.text(home)),
          findsOneWidget,
        );
        final button = tester.getRect(byKey('bot-report'));
        final back = tester.getRect(byKey('back-home'));
        expect(button.center.dy, back.center.dy);
        expect(button.right, lessThan(back.left));
        expect(back.left - button.right, lessThan(24));
        // The report opens on top of the result, not in it.
        expect(byKey('bot-report-dialog'), findsNothing);
        expect(find.text('Longest move'), findsNothing);
      });
    }

    testWidgets('a session with no bot report gets no button', (tester) async {
      final session = await pumpMatch(
        tester,
        matchEnd(),
        holders: mixedHolders,
      );
      expect(session.botReport, isNull);
      expect(byKey('bot-report'), findsNothing);
      expect(byKey('back-home'), findsOneWidget);
      expect(byKey('bot-levels'), findsOneWidget);
    });

    for (final (locale, text) in [
      (
        'en',
        (
          title: 'Bot report',
          seats: ['Left', 'Partner', 'Right'],
          rows: ['Level', 'Longest move', 'Faults'],
          deals: 'Fewest deals',
          levels: ['Rules', 'Random', 'Search, strong'],
          close: 'Close',
        ),
      ),
      (
        'de',
        (
          title: 'Bot-Bericht',
          seats: ['Links', 'Partner', 'Rechts'],
          rows: ['Stufe', 'Längster Zug', 'Fehler'],
          deals: 'Wenigste Verteilungen',
          levels: ['Regeln', 'Zufall', 'Suche, stark'],
          close: 'Schliessen',
        ),
      ),
    ]) {
      testWidgets('a tap on the button opens the report: a column for each '
          'bot seat with its level, its longest move and its faults '
          '($locale)', (tester) async {
        await pumpMatch(
          tester,
          matchEnd(),
          locale: Locale(locale),
          holders: mixedHolders,
          botReport: botReportOf([_short, _six, _long], faults: [0, 2, 1]),
        );
        await tester.tap(byKey('bot-report'));
        await tester.pumpAndSettle();

        final dialog = byKey('bot-report-dialog');
        expect(dialog, findsOneWidget);
        Finder inDialog(String text) =>
            find.descendant(of: dialog, matching: find.text(text));
        expect(inDialog(text.title), findsOneWidget);
        // The columns from left to right: left, partner, right. These are
        // the seats 3, 2 and 1.
        var x = tester.getRect(inDialog(text.rows.first)).left + 1;
        for (final seat in text.seats) {
          expect(inDialog(seat), findsOneWidget);
          final rect = tester.getRect(inDialog(seat));
          expect(rect.left, greaterThanOrEqualTo(x), reason: seat);
          x = rect.right;
        }
        // The rows from top to bottom.
        var y = tester.getRect(inDialog(text.seats.first)).bottom;
        for (final row in text.rows) {
          expect(inDialog(row), findsOneWidget);
          final rect = tester.getRect(inDialog(row));
          expect(rect.top, greaterThanOrEqualTo(y), reason: row);
          y = rect.top;
        }
        final seats = [3, 2, 1];
        for (var i = 0; i < seats.length; i++) {
          final seat = seats[i];
          expect(textOf(tester, 'report-level-$seat'), text.levels[i]);
          // Each value lies under the name of its seat.
          final column = tester.getRect(inDialog(text.seats[i]));
          for (final row in ['level', 'longest', 'faults']) {
            expect(
              tester.getRect(byKey('report-$row-$seat')).right,
              column.right,
              reason: '$row $seat',
            );
          }
        }
        expect(textOf(tester, 'report-longest-3'), '< 1 ms');
        expect(textOf(tester, 'report-longest-2'), '6 ms');
        expect(textOf(tester, 'report-longest-1'), '3.9 s');
        expect(textOf(tester, 'report-faults-3'), '0');
        expect(textOf(tester, 'report-faults-2'), '2');
        expect(textOf(tester, 'report-faults-1'), '1');
        // The session started with the match: no line about "Continue".
        expect(byKey('bot-report-resumed'), findsNothing);
        // OKR-4: no seat has a number of deals, so the report has no row
        // for them.
        for (final seat in seats) {
          expect(byKey('report-deals-$seat'), findsNothing);
        }
        expect(inDialog(text.deals), findsNothing);

        expect(find.widgetWithIcon(IconButton, Icons.close), findsOneWidget);
        expect(find.byTooltip(text.close), findsOneWidget);
        await tester.tap(byKey('bot-report-close'));
        await tester.pumpAndSettle();
        expect(dialog, findsNothing);
        // The result is still there.
        expect(byKey('winner'), findsOneWidget);
        expect(byKey('back-home'), findsOneWidget);
      });
    }

    for (final (locale, label) in [
      ('en', 'Fewest deals'),
      ('de', 'Wenigste Verteilungen'),
    ]) {
      testWidgets('OKR-4: the report has one more row "$label" with the '
          'fewest deals of each search bot, and "–" for a seat that has no '
          'number ($locale)', (tester) async {
        await pumpMatch(
          tester,
          matchEnd(),
          locale: Locale(locale),
          holders: mixedHolders,
          botReport: botReportOf(
            [_short, _six, _long],
            deals: [null, null, 37],
            resumed: true,
          ),
        );
        await tester.tap(byKey('bot-report'));
        await tester.pumpAndSettle();
        final dialog = byKey('bot-report-dialog');
        final row = find.descendant(of: dialog, matching: find.text(label));
        expect(row, findsOneWidget);
        expect(textOf(tester, 'report-deals-3'), '–');
        expect(textOf(tester, 'report-deals-2'), '–');
        expect(textOf(tester, 'report-deals-1'), '37');
        // The last row of the table: under the faults, over the line about
        // "Continue". Each number lies in the column of its seat.
        for (final seat in [3, 2, 1]) {
          final value = tester.getRect(byKey('report-deals-$seat'));
          final faults = tester.getRect(byKey('report-faults-$seat'));
          expect(value.top, greaterThanOrEqualTo(faults.bottom));
          expect(value.right, faults.right);
          expect(
            value.bottom,
            lessThanOrEqualTo(tester.getRect(byKey('bot-report-resumed')).top),
          );
        }
        expect(
          tester.getRect(row).top,
          greaterThanOrEqualTo(tester.getRect(byKey('report-faults-3')).bottom),
        );
      });
    }

    testWidgets('OKR-4: the row of the fewest deals shows the number of '
        'each seat that has one', (tester) async {
      final session = await pumpMatch(
        tester,
        matchEnd(),
        holders: botHolders(
          searchBotLevel.spec(7),
          searchStrongBotLevel.spec(6),
          searchStrongBotLevel.spec(5),
        ),
        botReport: botReportOf([_long, _long, _long], deals: [1, 200, 64]),
      );
      await tester.tap(byKey('bot-report'));
      await tester.pumpAndSettle();
      expect(textOf(tester, 'report-deals-3'), '1');
      expect(textOf(tester, 'report-deals-2'), '200');
      expect(textOf(tester, 'report-deals-1'), '64');
      await tester.tap(byKey('bot-report-close'));
      await tester.pumpAndSettle();
      // A report with no number at any seat: no row.
      session.botReport = botReportOf([_long, _long, _long]);
      await tester.tap(byKey('bot-report'));
      await tester.pumpAndSettle();
      expect(byKey('report-faults-3'), findsOneWidget);
      for (final seat in [3, 2, 1]) {
        expect(byKey('report-deals-$seat'), findsNothing);
      }
      expect(find.text('Fewest deals'), findsNothing);
    });

    for (final (locale, rows, of) in [
      (
        'en',
        [
          'Level',
          'Moves',
          'Average move',
          'Longest move',
          'Faults',
          'Deals per search',
          'Fewest deals',
          'Ended by time',
          'Tichu made',
          'Grand Tichu made',
          'Out first',
        ],
        'of',
      ),
      (
        'de',
        [
          'Stufe',
          'Züge',
          'Zug im Schnitt',
          'Längster Zug',
          'Fehler',
          'Verteilungen pro Suche',
          'Wenigste Verteilungen',
          'Durch Zeit beendet',
          'Tichu geschafft',
          'Grosses Tichu geschafft',
          'Zuerst fertig',
        ],
        'von',
      ),
    ]) {
      testWidgets('the report has the moves of each bot and their mean '
          'time, the searches of a search bot (deals per search, searches '
          'that the time ended), and from the rounds of the match the calls '
          'that the bot made of those it called and the rounds in which it '
          'was out first ($locale)', (tester) async {
        const none = TichuCall.none;
        const tichu = TichuCall.tichu;
        const grand = TichuCall.grandTichu;
        await pumpMatch(
          tester,
          seatView(
            phase: Phase.matchEnd,
            cardCounts: [0, 5, 0, 7],
            finishOrder: [0, 2],
            result: const RoundResult(
              cardPoints: [200, 0],
              callPoints: [0, 0],
              doubleVictory: true,
            ),
            totals: [1040, 615],
            roundIndex: 2,
            rounds: const [
              FinishedRound(
                score: [100, 0],
                calls: [none, tichu, none, grand],
                first: 1,
              ),
              FinishedRound(
                score: [0, 100],
                calls: [none, tichu, tichu, none],
                first: 2,
              ),
              FinishedRound(
                score: [100, 0],
                calls: [tichu, none, none, grand],
                first: 3,
              ),
            ],
          ),
          locale: Locale(locale),
          holders: mixedHolders,
          botReport: BotReport(
            seats: const {
              // Left: a bot that was not asked since the session started.
              3: BotSeatReport(longestThinkingTime: Duration.zero, faults: 0),
              2: BotSeatReport(
                longestThinkingTime: _six,
                faults: 0,
                moves: 40,
                thinkingTime: Duration(milliseconds: 120),
              ),
              1: BotSeatReport(
                longestThinkingTime: _long,
                faults: 0,
                moves: 50,
                thinkingTime: Duration(seconds: 60),
                fewestDeals: 37,
                searches: 30,
                dealsPlayed: 1850,
                searchesEndedByTime: 12,
              ),
            },
            resumed: false,
          ),
        );
        await tester.tap(byKey('bot-report'));
        await tester.pumpAndSettle();
        final dialog = byKey('bot-report-dialog');
        // The rows from top to bottom.
        double? y;
        for (final row in rows) {
          final label = find.descendant(of: dialog, matching: find.text(row));
          expect(label, findsOneWidget, reason: row);
          final top = tester.getRect(label).top;
          if (y != null) expect(top, greaterThan(y), reason: row);
          y = top;
        }
        List<String> values(String row) => [
          for (final seat in [3, 2, 1]) textOf(tester, 'report-$row-$seat'),
        ];
        expect(values('moves'), ['0', '40', '50']);
        expect(values('mean'), ['–', '3 ms', '1.2 s']);
        expect(values('longest'), ['–', '6 ms', '3.9 s']);
        // 1,850 deals in 30 searches: 62 after rounding.
        expect(values('deals-mean'), ['–', '–', '62']);
        expect(values('deals'), ['–', '–', '37']);
        expect(values('by-time'), ['–', '–', '12 $of 30']);
        // Left called Grand Tichu 2 times and was first 1 time. The partner
        // made its Tichu. Right made 1 of its 2.
        expect(values('tichu'), ['–', '1 $of 1', '1 $of 2']);
        expect(values('grand-tichu'), ['1 $of 2', '–', '–']);
        expect(values('first'), ['1 $of 3', '1 $of 3', '1 $of 3']);

        // The rows scroll on a phone, and the names of the seats stay in
        // sight over them: each last value lies under the name of its
        // seat, and the row "Level" is out of sight.
        final names = [
          for (final name
              in find
                  .descendant(of: dialog, matching: find.byType(Text))
                  .evaluate()
                  .map((element) => element.widget as Text)
                  .where((text) => text.style?.fontWeight == FontWeight.w700))
            find.descendant(of: dialog, matching: find.text(name.data!)),
        ];
        expect(names, hasLength(3));
        final before = [for (final name in names) tester.getRect(name)];
        await tester.ensureVisible(byKey('report-first-1'));
        await tester.pumpAndSettle();
        expect(byKey('report-level-3').hitTestable(), findsNothing);
        final seats = [3, 2, 1];
        for (var i = 0; i < seats.length; i++) {
          expect(tester.getRect(names[i]), before[i]);
          expect(names[i].hitTestable(), findsOneWidget);
          final value = tester.getRect(byKey('report-first-${seats[i]}'));
          expect(value.right, before[i].right);
          expect(value.top, greaterThan(before[i].bottom));
        }
      });
    }

    testWidgets('a match with no finished round has "–" for the calls and '
        'for the rounds, and a report with no search has no row of the '
        'searches', (tester) async {
      await pumpMatch(
        tester,
        matchEnd(),
        holders: mixedHolders,
        botReport: botReportOf([_short, _six, _long]),
      );
      await tester.tap(byKey('bot-report'));
      await tester.pumpAndSettle();
      for (final seat in [3, 2, 1]) {
        for (final row in ['tichu', 'grand-tichu', 'first']) {
          expect(textOf(tester, 'report-$row-$seat'), '–', reason: row);
        }
        for (final row in ['deals-mean', 'deals', 'by-time']) {
          expect(byKey('report-$row-$seat'), findsNothing, reason: row);
        }
      }
    });

    for (final (locale, line) in [
      ('en', 'Moves, times, faults and searches: counted since "Continue".'),
      ('de', 'Züge, Zeiten, Fehler und Suchen: gezählt seit «Weiterspielen».'),
    ]) {
      testWidgets('the report of a session that went on from a saved match '
          'says that it counts from "Continue" ($locale)', (tester) async {
        await pumpMatch(
          tester,
          matchEnd(),
          locale: Locale(locale),
          botReport: botReportOf([_six, _six, _six], resumed: true),
        );
        await tester.tap(byKey('bot-report'));
        await tester.pumpAndSettle();
        expect(textOf(tester, 'bot-report-resumed'), line);
        // Under the values.
        expect(
          tester.getRect(byKey('bot-report-resumed')).top,
          greaterThanOrEqualTo(tester.getRect(byKey('report-faults-2')).bottom),
        );
      });
    }

    testWidgets('the report shows what the session says at the tap', (
      tester,
    ) async {
      final session = await pumpMatch(
        tester,
        matchEnd(),
        botReport: botReportOf([_six, _six, _six]),
      );
      session.botReport = botReportOf([_long, _short, _six], faults: [3, 0, 0]);
      await tester.tap(byKey('bot-report'));
      await tester.pumpAndSettle();
      expect(textOf(tester, 'report-longest-3'), '3.9 s');
      expect(textOf(tester, 'report-longest-2'), '< 1 ms');
      expect(textOf(tester, 'report-faults-3'), '3');
    });

    testWidgets('with a large font of the phone the report takes at most '
        '1.15 times the size of its texts, as the match screen does', (
      tester,
    ) async {
      tester.platformDispatcher.textScaleFactorTestValue = 2;
      addTearDown(tester.platformDispatcher.clearTextScaleFactorTestValue);
      await pumpMatch(
        tester,
        matchEnd(),
        botReport: botReportOf([_short, _six, _long]),
      );
      await tester.tap(byKey('bot-report'));
      await tester.pumpAndSettle();
      expect(tester.takeException(), isNull);
      final value = tester.renderObject<RenderParagraph>(
        byKey('report-longest-3'),
      );
      expect(value.textScaler.scale(10), closeTo(11.5, 0.01));
      final title = tester.renderObject<RenderParagraph>(
        find.descendant(
          of: byKey('bot-report-dialog'),
          matching: find.text('Bot report'),
        ),
      );
      expect(title.textScaler.scale(10), closeTo(11.5, 0.01));
    });

    test('a thinking time is "–" for a bot that was not asked, "< 1 ms", '
        'whole milliseconds, or seconds with one decimal place', () {
      for (final locale in AppLocalizations.supportedLocales) {
        final l10n = lookupAppLocalizations(locale);
        String text(int microseconds) =>
            thinkingTimeText(l10n, Duration(microseconds: microseconds));
        // No request, no time.
        expect(text(0), '–', reason: '$locale');
        expect(text(1), '< 1 ms');
        expect(text(400), '< 1 ms');
        expect(text(999), '< 1 ms');
        expect(text(1000), '1 ms');
        expect(text(6000), '6 ms');
        expect(text(6999), '6 ms');
        expect(text(950000), '950 ms');
        expect(text(999999), '999 ms');
        // From 1 s the text is rounded up: a text at a bound of OKR-4
        // (2 s, 5 s, 10 s) says that the time is not above the bound.
        expect(text(1000000), '1.0 s');
        expect(text(1000001), '1.1 s');
        expect(text(1960000), '2.0 s');
        expect(text(2000000), '2.0 s');
        expect(text(2040000), '2.1 s');
        expect(text(3900000), '3.9 s');
        expect(text(3960000), '4.0 s');
        expect(text(4960000), '5.0 s');
        expect(text(5040000), '5.1 s');
        expect(text(10000000), '10.0 s');
      }
    });

    test('each level of the ladder has a name in both languages', () {
      final names = {
        'en': ['Random', 'Rules', 'Search', 'Search, strong', 'Expert'],
        'de': ['Zufall', 'Regeln', 'Suche', 'Suche, stark', 'Experte'],
      };
      for (final locale in AppLocalizations.supportedLocales) {
        final l10n = lookupAppLocalizations(locale);
        expect([
          for (var level = 0; level < 5; level++)
            botLevelName(l10n, level, 'id'),
        ], names[locale.languageCode]);
        expect(botLevelName(l10n, 5, 'later'), 'later');
        // The name comes from the level and not from the bot id.
        for (final MapEntry(key: botId, value: level) in botLevels.entries) {
          expect(
            botLevelName(l10n, level, botId),
            names[locale.languageCode]![level],
          );
        }
      }
    });
  });
}

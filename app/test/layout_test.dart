import 'dart:convert';
import 'dart:math' as math;

import 'package:flutter/rendering.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart' hide Card;
import 'package:tichu_app/app.dart';
import 'package:tichu_app/bot_levels.dart';
import 'package:tichu_app/match/card_face.dart';
import 'package:tichu_app/solo.dart';
import 'package:tichu_app/storage.dart';
import 'package:tichu_bots/tichu_bots.dart';
import 'package:tichu_engine/tichu_engine.dart';
import 'package:tichu_table/tichu_table.dart' show TableSnapshot;

import 'support.dart';

/// One view for each state of the match screen, with long texts and many
/// cards.
final Map<String, SeatView> states = {
  'grand tichu': seatView(
    phase: Phase.grandTichu,
    hand: '2j 5s 7p 9r Tj Qs Ap Dra',
    cardCounts: [8, 8, 8, 8],
    grandTichuDecided: [false, true, true, true],
    calls: [
      TichuCall.none,
      TichuCall.grandTichu,
      TichuCall.grandTichu,
      TichuCall.grandTichu,
    ],
  ),
  'exchange': seatView(
    phase: Phase.exchange,
    hand: 'Dog Mah 2j 3s 5s 7p 9r Tj Ts Qs Kp Ap Phx Dra',
  ),
  'playing': seatView(
    hand: 'Dog Mah 2j 3s 5s 7p 9r Tj Ts Qs Kp Ap Phx Dra',
    turn: 0,
    received: '2j Kp Dra',
    trick: [
      trickPlay(3, '2s 3j 4s 5p 6r 7j 8j 9j Tr Jj Qj Kj Aj'),
      trickPlay(1, '2p 3p 4p 5r 6p 7s 8p 9p Tp Jp Qp Ks As'),
      trickPlay(2, '4j 5j 6j 7j 8j'),
    ],
    wish: 9,
    calls: [
      TichuCall.grandTichu,
      TichuCall.grandTichu,
      TichuCall.grandTichu,
      TichuCall.grandTichu,
    ],
    totals: [-1320, -1180],
    roundIndex: 12,
    cardCounts: [14, 1, 9, 1],
    finishOrder: [],
  ),
  'passes': seatView(
    hand: '3s 5s 7p',
    turn: 0,
    trick: [trickPlay(0, 'As')],
    passes: [1, 2, 3],
    cardCounts: [3, 5, 0, 9],
    finishOrder: [2],
    calls: [
      TichuCall.tichu,
      TichuCall.tichu,
      TichuCall.grandTichu,
      TichuCall.tichu,
    ],
  ),
  'dragon gift': seatView(
    phase: Phase.dragonGift,
    hand: '3s 5s 7p',
    turn: 0,
    trick: [trickPlay(3, 'As'), trickPlay(0, 'Dra')],
    passes: [1, 2, 3],
    cardCounts: [3, 5, 0, 9],
    finishOrder: [2],
  ),
  'round end': seatView(
    phase: Phase.roundEnd,
    cardCounts: [0, 0, 3, 0],
    finishOrder: [1, 0, 3],
    calls: [
      TichuCall.tichu,
      TichuCall.grandTichu,
      TichuCall.grandTichu,
      TichuCall.tichu,
    ],
    result: const RoundResult(
      cardPoints: [35, 65],
      callPoints: [-300, 100],
      doubleVictory: false,
    ),
    totals: [-1265, 1165],
  ),
  'match end': seatView(
    phase: Phase.matchEnd,
    cardCounts: [0, 5, 0, 7],
    finishOrder: [0, 2],
    calls: [
      TichuCall.tichu,
      TichuCall.tichu,
      TichuCall.grandTichu,
      TichuCall.tichu,
    ],
    result: const RoundResult(
      cardPoints: [200, 0],
      callPoints: [-100, -200],
      doubleVictory: true,
    ),
    totals: [1040, 615],
    roundIndex: 7,
  ),
};

/// Starts the app with [levels] and opens the level screen.
Future<void> pumpLevelScreen(
  WidgetTester tester,
  List<BotLevel> levels, {
  required Locale locale,
  required Size size,
}) async {
  tester.view.physicalSize = size;
  tester.view.devicePixelRatio = 1;
  addTearDown(tester.view.reset);
  await tester.pumpWidget(
    TichuApp(
      key: UniqueKey(),
      newSession: (_, _) => throw StateError('not started'),
      storage: MemoryStorage(),
      locale: locale,
      botLevels: levels,
    ),
  );
  await tester.tap(find.byKey(const Key('new-match')));
  await tester.pumpAndSettle();
}

/// The end of a match with a double victory and 2 calls, as on the
/// mock-up of the match result.
SeatView matchEndView() => seatView(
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

void main() {
  // E02-REQ-08, E02-REQ-16: the level screen with the 4 levels of the app,
  // and with the first 2 of them, with the font of a phone.
  for (final size in [const Size(568, 320), phoneSize]) {
    for (final locale in ['en', 'de']) {
      for (final count in [2, 4]) {
        testWidgets('E02-REQ-08: the level screen with $count levels fits '
            '${size.width.toInt()} x ${size.height.toInt()} ($locale)', (
          tester,
        ) async {
          await tester.runAsync(loadPhoneFont);
          final levels = appBotLevels.sublist(0, count);
          await pumpLevelScreen(
            tester,
            levels,
            locale: Locale(locale),
            size: size,
          );
          final screen = Offset.zero & size;
          bool inside(Rect outer, Rect inner) =>
              outer.expandToInclude(inner) == outer;

          // Once with the default, and once with a seat in each of the
          // rows of other levels.
          for (final spread in [false, true]) {
            if (spread) {
              await chooseLevel(tester, 0, 3);
              if (count > 2) await chooseLevel(tester, 2, 1);
            }
            expect(tester.takeException(), isNull);
            for (final key in [
              'level-title',
              'level-target',
              'level-information',
              'level-back',
              'level-start',
            ]) {
              expect(
                inside(screen, tester.getRect(byKey(key))),
                isTrue,
                reason: '$key: ${tester.getRect(byKey(key))}',
              );
            }
            // The whole text of the title and of the line on what the
            // bots see.
            for (final (key, oneLine) in [
              ('level-title', 30),
              ('level-information', 26),
            ]) {
              final text = tester.renderObject<RenderParagraph>(byKey(key));
              expect(text.didExceedMaxLines, isFalse, reason: key);
              expect(text.size.width, greaterThan(100), reason: key);
              // In one line, as on the mock-up.
              expect(text.size.height, lessThan(oneLine), reason: key);
            }
            expect(byKey('level-back').hitTestable(), findsOneWidget);
            expect(byKey('level-start').hitTestable(), findsOneWidget);
            // E02-REQ-20: the target points lie right of the title, with
            // room for a finger and with their whole label.
            final target = tester.getRect(byKey('level-target'));
            expect(
              target.left,
              greaterThanOrEqualTo(tester.getRect(byKey('level-title')).right),
            );
            expect(target.height, greaterThanOrEqualTo(28));
            expect(byKey('level-target').hitTestable(), findsOneWidget);
            for (final key in ['level-target-label', 'level-target-value']) {
              final text = tester.renderObject<RenderParagraph>(byKey(key));
              expect(text.didExceedMaxLines, isFalse, reason: key);
              expect(text.size.height, lessThan(26), reason: key);
            }

            if (!spread) {
              // The menu shows every choice on the screen.
              await tester.tap(byKey('level-target'));
              await tester.pumpAndSettle();
              for (final points in targetPointsChoices) {
                final key = 'level-target-$points';
                final rect = tester.getRect(byKey(key));
                expect(inside(screen, rect), isTrue, reason: '$key: $rect');
                expect(rect.height, greaterThanOrEqualTo(28), reason: key);
                expect(byKey(key).hitTestable(), findsOneWidget);
              }
              await tester.tap(byKey('level-target-$soloTargetPoints'));
              await tester.pumpAndSettle();
              expect(tester.takeException(), isNull);

              // E02-REQ-22: the menu of each limit shows its first line
              // and every choice on the screen, with the longest value in
              // the row.
              for (final level in levels.where((level) => level.hasLimits)) {
                final id = 'level-${level.level}';
                // The entries of each menu. The last one is the widest
                // value of its limit: the test leaves it in the row.
                final menus = {
                  '$id-deals': ['title', '20', '40', '80', '200', '400', '800'],
                  '$id-time': ['title', '4000', '2000', '1000', '500'],
                };
                for (final MapEntry(key: menu, value: entries)
                    in menus.entries) {
                  await tester.tap(byKey(menu));
                  await tester.pumpAndSettle();
                  for (final entry in entries) {
                    final key = '$menu-$entry';
                    final rect = tester.getRect(byKey(key));
                    expect(inside(screen, rect), isTrue, reason: '$key: $rect');
                    if (entry == 'title') continue;
                    expect(rect.height, greaterThanOrEqualTo(28), reason: key);
                    expect(byKey(key).hitTestable(), findsOneWidget);
                  }
                  await tester.tap(byKey('$menu-${entries.last}'));
                  await tester.pumpAndSettle();
                  expect(tester.takeException(), isNull);
                }
              }
            }

            // The rows lie one under the other, and nothing scrolls.
            final scrollable = tester.state<ScrollableState>(
              find.descendant(
                of: byKey('level-screen'),
                matching: find.byType(Scrollable),
              ),
            );
            expect(scrollable.position.maxScrollExtent, 0);
            var bottom = 0.0;
            for (final level in levels) {
              final id = 'level-${level.level}';
              // The last column ends where the row ends, but for rounding.
              final row = tester.getRect(byKey(id)).inflate(0.01);
              expect(inside(screen, row), isTrue, reason: '$id: $row');
              expect(row.top, greaterThanOrEqualTo(bottom - 0.1), reason: id);
              bottom = row.bottom;
              // From left to right: the texts, the limits (E02-REQ-22), the
              // 3 seats.
              var right = row.left;
              for (final key in ['$id-name', '$id-plays']) {
                final rect = tester.getRect(byKey(key));
                expect(inside(row, rect), isTrue, reason: '$key: $rect');
                final text = tester.renderObject<RenderParagraph>(byKey(key));
                expect(text.size.height, lessThan(26), reason: key);
                right = math.max(right, rect.right);
              }
              for (final (key, width) in [
                if (level.hasLimits) ...[('$id-deals', 48), ('$id-time', 48)],
                for (final place in botSeatPlaces) ('$id-seat-$place', 56),
              ]) {
                final rect = tester.getRect(byKey(key));
                expect(inside(row, rect), isTrue, reason: '$key: $rect');
                expect(rect.left, greaterThanOrEqualTo(right), reason: key);
                right = rect.right;
                // Room for a finger.
                expect(rect.height, greaterThanOrEqualTo(36), reason: key);
                expect(rect.width, greaterThanOrEqualTo(width), reason: key);
                expect(byKey(key).hitTestable(), findsOneWidget);
              }
            }
            // The widest value of each limit shows in its full size.
            for (final level in levels.where((level) => level.hasLimits)) {
              for (final limit in ['deals', 'time']) {
                final key = 'level-${level.level}-$limit-value';
                final text = tester.renderObject<RenderParagraph>(byKey(key));
                final shown = tester.getRect(byKey(key)).size;
                expect(shown.width, closeTo(text.size.width, 0.01));
                expect(text.size.height, lessThan(26), reason: key);
              }
            }
            for (final place in botSeatPlaces) {
              final key = 'level-seat-$place';
              final text = tester.renderObject<RenderParagraph>(byKey(key));
              expect(text.didExceedMaxLines, isFalse, reason: key);
            }
          }
        });
      }
    }
  }

  // E05-REQ-44: the home screen in its 3 states, with the largest font.
  for (final size in [const Size(568, 320), phoneSize]) {
    for (final locale in ['en', 'de']) {
      testWidgets('E05-REQ-44: the home screen fits ${size.width.toInt()} x '
          '${size.height.toInt()} with a large font ($locale)', (tester) async {
        await tester.runAsync(loadPhoneFont);
        tester.platformDispatcher.textScaleFactorTestValue = 2;
        addTearDown(tester.platformDispatcher.clearTextScaleFactorTestValue);
        tester.view.physicalSize = size;
        tester.view.devicePixelRatio = 1;
        addTearDown(tester.view.reset);
        TableSnapshot? match;
        newSoloSession((
          bots: {for (final place in botSeatPlaces) place: rulesBotLevel},
          targetPoints: soloTargetPoints,
        ), (snapshot) => match = snapshot).dispose();
        for (final (saved, keys) in [
          (null, ['new-match']),
          (
            jsonEncode(match!.toJson()),
            ['continue-match', 'saved-standing', 'new-match'],
          ),
          ('x', ['save-unreadable', 'new-match']),
        ]) {
          final storage = MemoryStorage();
          if (saved != null) await storage.write(savedSoloMatchKey, saved);
          await tester.pumpWidget(
            TichuApp(
              key: UniqueKey(),
              newSession: (_, _) => throw StateError('not started'),
              storage: storage,
              locale: Locale(locale),
            ),
          );
          await tester.pumpAndSettle();
          expect(tester.takeException(), isNull);
          var bottom = 0.0;
          for (final key in keys) {
            final rect = tester.getRect(byKey(key));
            expect(rect.top, greaterThanOrEqualTo(bottom), reason: key);
            expect(rect.right, lessThanOrEqualTo(size.width), reason: key);
            bottom = rect.bottom;
          }
          expect(bottom, lessThanOrEqualTo(size.height));
          // The fan of the special cards lies left of the buttons.
          for (final card in tester.widgetList(find.byType(CardFace))) {
            final rect = tester.getRect(find.byWidget(card));
            expect(rect.left, greaterThanOrEqualTo(0));
            expect(
              rect.right,
              lessThan(tester.getRect(byKey('new-match')).left),
            );
          }
          expect(find.byType(CardFace), findsNWidgets(4));
        }
      });
    }
  }

  testWidgets('the level screen with a large font of the phone fits: '
      'nothing scrolls, and nothing is cut', (tester) async {
    await tester.runAsync(loadPhoneFont);
    tester.platformDispatcher.textScaleFactorTestValue = 2;
    addTearDown(tester.platformDispatcher.clearTextScaleFactorTestValue);
    for (final locale in ['en', 'de']) {
      await pumpLevelScreen(
        tester,
        appBotLevels,
        locale: Locale(locale),
        size: const Size(568, 320),
      );
      expect(tester.takeException(), isNull);
      // The screen takes at most 1.15 times the size of its texts.
      final title = tester.renderObject<RenderParagraph>(byKey('level-title'));
      expect(title.textScaler.scale(10), closeTo(11.5, 0.01));
      expect(byKey('level-start').hitTestable(), findsOneWidget);
      final scrollable = tester.state<ScrollableState>(
        find.descendant(
          of: byKey('level-screen'),
          matching: find.byType(Scrollable),
        ),
      );
      expect(scrollable.position.maxScrollExtent, 0);
    }
  });

  // E02-REQ-11, E02-REQ-19: the match result with the line of the levels
  // and the button "Bot report", and the bot report with the row of the
  // fewest deals (OKR-4), with the font of a phone and the longest level
  // names.
  for (final size in [const Size(568, 320), phoneSize]) {
    for (final locale in ['en', 'de']) {
      testWidgets('the match result with the bot report fits '
          '${size.width.toInt()} x ${size.height.toInt()} ($locale)', (
        tester,
      ) async {
        await tester.runAsync(loadPhoneFont);
        const strong = BotSpec(botId: SearchBot.id, level: 3, seed: 1);
        await pumpMatch(
          tester,
          matchEndView(),
          locale: Locale(locale),
          size: size,
          holders: botHolders(strong, strong, strong),
          botReport: botReportOf(
            const [
              Duration(milliseconds: 3940),
              Duration(seconds: 10),
              Duration(milliseconds: 950),
            ],
            faults: [0, 12, 3],
            deals: [200, null, 37],
            resumed: true,
          ),
        );
        expect(tester.takeException(), isNull);
        final screen = Offset.zero & size;
        bool inside(Rect outer, Rect inner) =>
            outer.expandToInclude(inner) == outer;

        // With no scrolling: the winner, the levels in one line and the 2
        // buttons side by side.
        for (final key in ['winner', 'bot-levels', 'bot-report', 'back-home']) {
          final rect = tester.getRect(byKey(key));
          expect(inside(screen, rect), isTrue, reason: '$key: $rect');
        }
        final levels = tester.renderObject<RenderParagraph>(
          byKey('bot-levels'),
        );
        expect(levels.size.height, lessThan(20));
        expect(
          tester.getRect(byKey('bot-report')).center.dy,
          tester.getRect(byKey('back-home')).center.dy,
        );
        expect(byKey('bot-report').hitTestable(), findsOneWidget);
        expect(byKey('back-home').hitTestable(), findsOneWidget);

        await tester.tap(byKey('bot-report'));
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);
        final dialog = tester.getRect(byKey('bot-report-dialog'));
        expect(inside(screen, dialog), isTrue, reason: '$dialog');
        // Every value, the line about "Continue" and "Close" are in sight
        // with no scrolling.
        for (final key in [
          for (final seat in [3, 2, 1]) ...[
            'report-level-$seat',
            'report-longest-$seat',
            'report-faults-$seat',
            'report-deals-$seat',
          ],
          'bot-report-resumed',
          'bot-report-close',
        ]) {
          final rect = tester.getRect(byKey(key));
          expect(inside(dialog, rect), isTrue, reason: '$key: $rect');
          expect(byKey(key).hitTestable(), findsOneWidget, reason: key);
        }
        final scrollable = tester.state<ScrollableState>(
          find.descendant(
            of: byKey('bot-report-dialog'),
            matching: find.byType(Scrollable),
          ),
        );
        expect(scrollable.position.maxScrollExtent, 0);
        await tester.tap(byKey('bot-report-close'));
        await tester.pumpAndSettle();
        expect(byKey('bot-report-dialog'), findsNothing);
      });
    }
  }

  testWidgets('the match result with 4 calls and the last play: the '
      'buttons are in reach at 568 x 320', (tester) async {
    await tester.runAsync(loadPhoneFont);
    for (final locale in ['en', 'de']) {
      await pumpMatch(
        tester,
        seatView(
          phase: Phase.matchEnd,
          cardCounts: [0, 5, 0, 7],
          finishOrder: [0, 2],
          calls: [
            TichuCall.tichu,
            TichuCall.tichu,
            TichuCall.grandTichu,
            TichuCall.tichu,
          ],
          tricks: [
            finishedTrick([trickPlay(0, '2s 3j 4s 5p 6r 7j 8j 9j Tr Jj Qj')]),
          ],
          result: const RoundResult(
            cardPoints: [200, 0],
            callPoints: [-100, -200],
            doubleVictory: true,
          ),
          totals: [1040, 615],
          roundIndex: 7,
        ),
        locale: Locale(locale),
        size: const Size(568, 320),
        botReport: botReportOf(const [
          Duration.zero,
          Duration.zero,
          Duration.zero,
        ]),
      );
      expect(tester.takeException(), isNull);
      for (final key in ['bot-report', 'back-home']) {
        await tester.ensureVisible(byKey(key));
        await tester.pump();
        expect(byKey(key).hitTestable(), findsOneWidget, reason: key);
      }
      expect(tester.takeException(), isNull);
      await tester.tap(byKey('back-home'));
      await tester.pumpAndSettle();
    }
  });

  // A layout that does not fit throws in a widget test. The font of the
  // tests is wider than the font of a phone, so the check is strict.
  for (final size in [phoneSize, smallPhoneSize, const Size(568, 320)]) {
    for (final locale in ['en', 'de']) {
      for (final MapEntry(key: name, value: view) in states.entries) {
        testWidgets('$name fits ${size.width.toInt()} x '
            '${size.height.toInt()} ($locale)', (tester) async {
          final session = await pumpMatch(
            tester,
            view,
            locale: Locale(locale),
            size: size,
          );
          // The longest text of a rejection, with selected cards.
          if (view.phase == Phase.playing) {
            session.answer = (_) => RejectReason.wrongType;
            await tapHandCard(tester, '3s');
            await tester.tap(find.byKey(const Key('play')));
            await tester.pumpAndSettle();
            expect(find.byKey(const Key('rejection')), findsOneWidget);
          }
          if (view.phase == Phase.exchange) {
            await tapHandCard(tester, 'Dog');
            await tapHandCard(tester, 'Phx');
            await tapHandCard(tester, 'Dra');
          }
          expect(tester.takeException(), isNull);
        });
      }
    }
  }

  // INV-2, E05-REQ-29. The check needs the font of a phone: the test font
  // is far wider.
  for (final size in [phoneSize, smallPhoneSize, const Size(568, 320)]) {
    for (final locale in ['en', 'de']) {
      testWidgets('the bot information is in full view at '
          '${size.width.toInt()} x ${size.height.toInt()} ($locale)', (
        tester,
      ) async {
        await tester.runAsync(loadPhoneFont);
        await pumpMatch(
          tester,
          states['passes']!,
          locale: Locale(locale),
          size: size,
        );
        for (var seat = 1; seat < seatCount; seat++) {
          await tester.tap(byKey('seat-$seat-name'));
          await tester.pumpAndSettle();
          final sheet = tester.getRect(byKey('seat-$seat-information'));
          final screen = Offset.zero & size;
          expect(screen.expandToInclude(sheet), screen, reason: '$seat');
          expect(tester.takeException(), isNull);
          await tester.tapAt(size.center(Offset.zero));
          await tester.pumpAndSettle();
        }
      });
    }
  }

  const longStraight = 'Mah 2j 3s 4p 5r 6j 7s 8p 9r Tj Js Qp Kr Aj';

  /// The trick that takes the most room on the table with calls, scores and
  /// states of the longest text. [first] leads the trick.
  SeatView fullTable(int first, List<String> plays, TichuCall call) => seatView(
    hand: 'Dog Mah 2j 3s 5s 7p 9r Tj Ts Qs Kp Ap Phx Dra',
    turn: 0,
    trick: [
      for (final (i, cards) in plays.indexed)
        trickPlay((first + i) % seatCount, cards),
    ],
    passes: [1, 2, 3],
    wish: 9,
    calls: List.filled(seatCount, call),
    totals: [-1320, -1180],
    roundIndex: 12,
    cardCounts: [14, 9, 9, 9],
    tricks: [
      for (var i = 0; i < 24; i++) finishedTrick([trickPlay(i % 4, 'As')]),
    ],
  );
  const fullTricks = {
    'a straight of 14 cards and 2 bombs': [
      longStraight,
      '4j 4s 4p 4r',
      '9j 9s 9p 9r',
    ],
    'straights of 11 cards': [
      'Mah 2j 3s 4p 5r 6j 7s 8p 9r Tj Js',
      '3s 4j 5s 6p 7r 8j 9s Tp Jr Qs Kj',
    ],
    '9 pairs': [
      '2j 2s',
      '3j 3s',
      '5j 5s',
      '6j 6s',
      '7j 7s',
      '8j 8s',
      'Tj Ts',
      'Jj Js',
      'Kj Ks',
    ],
  };

  /// Checks that the widgets with [keys] and the plays of the pile are on the
  /// screen and that none lies on another. The plays may lie on each other.
  void checkFree(WidgetTester tester, List<String> keys, String reason) {
    final screen = Offset.zero & tester.view.physicalSize;
    final rects = {for (final key in keys) key: tester.getRect(byKey(key))};
    final plays = [
      for (var i = 0; i < pilePlays(tester).length; i++) 'trick-play-$i',
    ];
    for (final MapEntry(key: a, value: rect) in rects.entries) {
      expect(screen.expandToInclude(rect), screen, reason: '$a, $reason');
      for (final b in [...keys, ...plays]) {
        if (a == b) continue;
        final other = tester.getRect(byKey(b));
        expect(
          rect.deflate(0.5).overlaps(other.deflate(0.5)),
          isFalse,
          reason: '$a $rect lies on $b $other, $reason',
        );
      }
    }
    expect(tester.takeException(), isNull, reason: reason);
  }

  const seats = [
    'seat-1-name',
    'seat-2-name',
    'seat-3-name',
    'seat-1-count',
    'seat-2-count',
    'seat-3-count',
    'score-totals',
    'tricks-button',
    'scores-button',
    'menu-button',
    'hand',
  ];

  for (final size in [phoneSize, smallPhoneSize, const Size(568, 320)]) {
    for (final locale in ['en', 'de']) {
      final name =
          '${size.width.toInt()} x ${size.height.toInt()} '
          '($locale)';
      // The places of the plays among each other: trick_pile_test.dart.
      for (final call in [TichuCall.tichu, TichuCall.grandTichu]) {
        testWidgets('E05-REQ-25, E05-REQ-27: nothing on the table lies on '
            'something else at $name, ${call.name}, with large text', (
          tester,
        ) async {
          await tester.runAsync(loadPhoneFont);
          tester.platformDispatcher.textScaleFactorTestValue = 2;
          addTearDown(tester.platformDispatcher.clearTextScaleFactorTestValue);
          for (final MapEntry(key: trick, value: plays) in fullTricks.entries) {
            for (var first = 0; first < seatCount; first++) {
              await pumpMatch(
                tester,
                fullTable(first, plays, call),
                locale: Locale(locale),
                size: size,
              );
              expect(pilePlays(tester), hasLength(plays.length));
              checkFree(tester, const [
                ...seats,
                'seat-0-call',
                'seat-1-call',
                'seat-2-call',
                'seat-3-call',
                'passed-seat-1',
                'passed-seat-2',
                'passed-seat-3',
                'won-0',
                'won-1',
                'won-2',
                'won-3',
                'score-wish',
                'trick-points',
                'pass',
                'play',
              ], '$trick from seat $first');
              await leaveMatch(tester);
            }
          }
        });
      }

      testWidgets('E05-REQ-30: the exchange cards lie in front of their seats, '
          'on nothing else, at $name', (tester) async {
        await tester.runAsync(loadPhoneFont);
        await pumpMatch(
          tester,
          states['exchange']!,
          locale: Locale(locale),
          size: size,
        );
        checkFree(tester, const [
          ...seats,
          'slot-1',
          'slot-2',
          'slot-3',
          'prompt',
          'call-tichu',
          'give-cards',
        ], 'exchange');
        final [right, top, left] = [
          for (final seat in [1, 2, 3])
            tester.getCenter(byKey('slot-$seat')) -
                tester.getCenter(byKey('seat-$seat-name')),
        ];
        expect(right.dx, lessThan(0));
        expect(right.dy.abs(), lessThan(40));
        expect(left.dx, greaterThan(0));
        expect(left.dy.abs(), lessThan(40));
        expect(top.dy, greaterThan(0));
        expect(top.dx.abs(), lessThan(80));
      });

      testWidgets('the Dragon question lies on nothing else at $name', (
        tester,
      ) async {
        await tester.runAsync(loadPhoneFont);
        for (final cards in [
          ['Ts', 'Dra'],
          ['3s', '5s', '7s', '8s', '9s', 'Ts', 'Js', 'Qs', 'Ks', 'Dra'],
        ]) {
          await pumpMatch(
            tester,
            seatView(
              phase: Phase.dragonGift,
              hand: '2j 4p 8s 8r Tj Ts Qj As Ap',
              turn: 0,
              trick: [
                for (final (i, card) in cards.indexed)
                  trickPlay((i - cards.length + 1) % 2 * 3, card),
              ],
              passes: [1, 2, 3],
              cardCounts: [9, 7, 8, 6],
              tricks: [
                for (var i = 0; i < 24; i++)
                  finishedTrick([trickPlay(i % 4, 'As')]),
              ],
            ),
            locale: Locale(locale),
            size: size,
          );
          checkFree(tester, const [
            ...seats,
            'won-0',
            'prompt',
            'dragon-1',
            'dragon-3',
          ], '$cards');
          await leaveMatch(tester);
        }
      });

      // E01-REQ-43: both parts of the memory helper on a small screen.
      testWidgets('E01-REQ-43: the memory helper with many long tricks fits '
          '$name', (tester) async {
        await tester.runAsync(loadPhoneFont);
        await pumpMatch(
          tester,
          seatView(
            hand: 'Dog 2j 3s 5s 7p 9r Tj Ts Qs Kp Ap Phx',
            turn: 0,
            trick: [trickPlay(3, longStraight)],
            cardCounts: [12, 9, 9, 0],
            finishOrder: [3],
            tricks: [
              finishedTrick([
                trickPlay(1, longStraight),
                trickPlay(2, longStraight),
                trickPlay(3, longStraight),
                trickPlay(0, longStraight),
                trickPlay(1, longStraight),
                trickPlay(2, longStraight),
              ]),
              finishedTrick([trickPlay(2, 'Dog')]),
              finishedTrick([
                trickPlay(3, 'As'),
                trickPlay(0, 'Dra'),
              ], takenBy: 1),
              for (var i = 0; i < 20; i++)
                finishedTrick([
                  trickPlay(i % 4, '2s 3j 4s 5p 6r'),
                  trickPlay((i + 1) % 4, '3p 4j 5s 6p 7r'),
                  trickPlay((i + 2) % 4, '4r 5j 6s 7p 8r'),
                  trickPlay((i + 3) % 4, '5r 6j 7s 8p 9r'),
                ]),
            ],
          ),
          locale: Locale(locale),
          size: size,
        );
        // The button is in full view.
        final button = find.descendant(
          of: byKey('tricks-button'),
          matching: find.byType(Text),
        );
        expect(
          tester.widget<Text>(button).data,
          locale == 'en' ? 'Tricks' : 'Stiche',
        );
        expect(
          tester.renderObject<RenderParagraph>(button).didExceedMaxLines,
          isFalse,
        );
        expect(byKey('tricks-button').hitTestable(), findsOneWidget);

        await tester.tap(byKey('tricks-button'));
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);
        // The panel is the surface of the dialog. It is on the screen.
        final screen = Offset.zero & size;
        final panel = tester.getRect(
          find
              .descendant(
                of: byKey('tricks-panel'),
                matching: find.byType(Material),
              )
              .first,
        );
        expect(panel.size < size, isTrue, reason: '$panel');
        expect(screen.expandToInclude(panel), screen, reason: '$panel');

        // Part 1: each of the 56 cards is in sight with no scrolling.
        for (final card in fullDeck()) {
          final face = byKey('overview-$card');
          final rect = tester.getRect(face);
          expect(
            panel.expandToInclude(rect),
            panel,
            reason: '$card: $rect is not in $panel',
          );
          expect(face.hitTestable(), findsOneWidget, reason: '$card');
          expect(rect.width, greaterThanOrEqualTo(16), reason: '$card');
        }

        // Part 2: the trick is beside the overview, and the buttons are in
        // reach for each trick.
        final overview = tester.getRect(byKey('overview'));
        for (var number = 23; number >= 1; number--) {
          final trick = 'trick $number';
          final title = tester.getRect(byKey('look-title'));
          expect(title.overlaps(overview), isFalse, reason: trick);
          final taken = tester.getRect(byKey('look-taken'));
          expect(panel.expandToInclude(taken), panel, reason: trick);
          expect(taken.right, lessThanOrEqualTo(overview.left), reason: trick);
          final plays = number == 1 ? 6 : (number == 2 ? 1 : 2);
          for (var play = 1; play <= plays; play++) {
            final rect = tester.getRect(byKey('look-play-$play'));
            expect(rect.left, greaterThanOrEqualTo(panel.left), reason: trick);
            expect(rect.right, lessThanOrEqualTo(overview.left), reason: trick);
          }
          if (number < 23) {
            expect(byKey('look-forward').hitTestable(), findsOneWidget);
          }
          if (number == 1) break;
          expect(byKey('look-back').hitTestable(), findsOneWidget);
          await tester.tap(byKey('look-back'));
          await tester.pump();
          expect(tester.takeException(), isNull, reason: trick);
        }
        // The trick with 6 plays of 14 cards.
        expect(byKey('look-back'), findsNothing);
        for (var play = 1; play <= 6; play++) {
          expect(
            find.descendant(
              of: byKey('look-play-$play'),
              matching: find.byType(CardFace),
            ),
            findsNWidgets(14),
          );
        }
        await tester.ensureVisible(byKey('look-play-6'));
        await tester.pump();
        expect(byKey('look-play-6').hitTestable(), findsOneWidget);

        // The way back is in reach.
        expect(byKey('tricks-close').hitTestable(), findsOneWidget);
        await tester.tap(byKey('tricks-close'));
        await tester.pumpAndSettle();
        expect(byKey('tricks-panel'), findsNothing);
        expect(tester.takeException(), isNull);
      });
    }
  }

  testWidgets('the dialogs fit a small phone', (tester) async {
    for (final locale in ['en', 'de']) {
      await pumpMatch(
        tester,
        seatView(hand: 'Mah 2j 3s 4p Phx', turn: 0),
        locale: Locale(locale),
        size: const Size(568, 320),
      );
      await tapHandCard(tester, 'Mah');
      await tester.tap(find.byKey(const Key('play')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('wish-none')), findsOneWidget);
      expect(tester.takeException(), isNull);
      // Every rank is in sight, with no scrolling.
      final dialog = tester.getRect(find.byType(AlertDialog));
      for (var rank = 2; rank <= Card.aceRank; rank++) {
        final button = tester.getRect(find.byKey(Key('wish-$rank')));
        expect(dialog.contains(button.topLeft), isTrue, reason: '$rank');
        expect(dialog.contains(button.bottomRight), isTrue, reason: '$rank');
        expect(find.byKey(Key('wish-$rank')).hitTestable(), findsOneWidget);
      }
      await tester.tap(find.byKey(const Key('wish-none')));
      await tester.pumpAndSettle();

      for (final card in ['Mah', '2j', '3s', '4p', 'Phx']) {
        await tapHandCard(tester, card);
      }
      await leaveMatch(tester);
      expect(tester.takeException(), isNull);
    }
  });

  testWidgets('each of the 56 cards has a face and a name', (tester) async {
    for (final locale in ['en', 'de']) {
      final session = await pumpMatch(
        tester,
        seatView(hand: 'Dog Mah Phx Dra', turn: 1),
        locale: Locale(locale),
      );
      for (var first = 0; first < 52; first += 13) {
        final cards = [for (var id = first; id < first + 13; id++) Card(id)];
        session.publish(sessionView(seatView(hand: cards.join(' '), turn: 1)));
        await tester.pump();
        expect(find.byType(CardFace), findsNWidgets(13));
        expect(tester.takeException(), isNull);
      }
      await leaveMatch(tester);
    }
    // The name of a card is its label for a screen reader.
    await pumpMatch(tester, seatView(hand: 'Dog 7j Kr Dra', turn: 1));
    final handle = tester.ensureSemantics();
    expect(find.bySemanticsLabel('Dog'), findsOneWidget);
    expect(find.bySemanticsLabel('Jade 7'), findsOneWidget);
    expect(find.bySemanticsLabel('Star K'), findsOneWidget);
    expect(find.bySemanticsLabel('Dragon'), findsOneWidget);
    handle.dispose();
  });
}

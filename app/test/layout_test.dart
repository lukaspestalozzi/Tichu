import 'dart:convert';
import 'dart:math' as math;

import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart' show SystemChannels;
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart' hide Card;
import 'package:tichu_app/app.dart';
import 'package:tichu_app/app_log.dart';
import 'package:tichu_app/ble/bluetooth_parts.dart';
import 'package:tichu_app/bot_levels.dart';
import 'package:tichu_app/l10n/app_localizations.dart';
import 'package:tichu_app/log_screen.dart';
import 'package:tichu_app/look.dart';
import 'package:tichu_app/match/card_face.dart';
import 'package:tichu_app/match/table_layout.dart';
import 'package:tichu_app/solo.dart';
import 'package:tichu_app/storage.dart';
import 'package:tichu_app/table/rejoin.dart';
import 'package:tichu_bots/tichu_bots.dart';
import 'package:tichu_engine/tichu_engine.dart';
import 'package:tichu_table/tichu_table.dart'
    show
        BotHolder,
        BotReport,
        HumanHolder,
        SeatHolder,
        TableClosed,
        TableClosedReason,
        TablePlayer,
        TableSnapshot;

import 'ble/fake_ble.dart';
import 'support.dart';
import 'table/table_support.dart';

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

/// The rows of the bot report of a match with a search bot, from top to
/// bottom, as the keys of their values name them.
const List<String> _reportRows = [
  'level',
  'moves',
  'mean',
  'longest',
  'faults',
  'deals-mean',
  'deals',
  'by-time',
  'tichu',
  'grand-tichu',
  'first',
];

void main() {
  // E02-REQ-08, E02-REQ-16, E02-REQ-23: the level screen with the 5 levels
  // of the app, and with the first 4 and the first 2 of them, with the font
  // of a phone.
  for (final size in [const Size(568, 320), smallPhoneSize, phoneSize]) {
    for (final locale in ['en', 'de']) {
      for (final count in [2, 4, 5]) {
        // 5 rows with room for a finger are higher than a phone 320 high.
        // They scroll there: see the test with the large font.
        if (count == 5 && size.height < 360) continue;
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
  for (final size in [const Size(568, 320), smallPhoneSize, phoneSize]) {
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

  // E04-REQ-10: "Settings" on the home screen, beside a menu with its most
  // lines too.
  for (final size in [
    const Size(568, 320),
    smallPhoneSize,
    phoneSize,
    const Size(915, 412),
  ]) {
    for (final locale in ['en', 'de']) {
      testWidgets('E04-REQ-10: "Settings" lies on nothing else on the home '
          'screen at ${size.width.toInt()} x ${size.height.toInt()} '
          '($locale)', (tester) async {
        await tester.runAsync(loadPhoneFont);
        addTearDown(tester.platformDispatcher.clearTextScaleFactorTestValue);
        tester.view.physicalSize = size;
        tester.view.devicePixelRatio = 1;
        addTearDown(tester.view.reset);
        final radio = FakeRadio();
        TableSnapshot? match;
        newSoloSession((
          bots: {for (final place in botSeatPlaces) place: rulesBotLevel},
          targetPoints: soloTargetPoints,
        ), (snapshot) => match = snapshot).dispose();
        for (final font in [1.0, 2.0]) {
          tester.platformDispatcher.textScaleFactorTestValue = font;
          for (final saved in [null, jsonEncode(match!.toJson()), 'x']) {
            for (final bluetooth in [false, true]) {
              await tester.pumpWidget(
                TichuApp(
                  key: UniqueKey(),
                  storage: MemoryStorage({savedSoloMatchKey: ?saved}),
                  locale: Locale(locale),
                  bluetooth: bluetooth ? partsOn(radio, 'this-phone') : null,
                ),
              );
              await tester.pumpAndSettle();
              expect(tester.takeException(), isNull);
              final button = tester.getRect(byKey('open-settings'));
              expect((Offset.zero & size).expandToInclude(button).size, size);
              expect(button.height, 44);
              expect(byKey('open-settings').hitTestable(), findsOneWidget);
              final label = tester.renderObject<RenderParagraph>(
                find.descendant(
                  of: byKey('open-settings'),
                  matching: find.byType(RichText),
                ),
              );
              // In one line.
              expect(label.size.height, lessThan(30));
              for (final other in [
                find.text('Tichu'),
                find.byType(CardFace),
                for (final key in [
                  'save-unreadable',
                  'continue-match',
                  'new-match',
                ])
                  byKey(key),
              ]) {
                for (final element in other.evaluate()) {
                  final rect = tester.getRect(find.byWidget(element.widget));
                  expect(
                    button.overlaps(rect),
                    isFalse,
                    reason: '$button, $rect, ${element.widget}, font $font',
                  );
                }
              }
            }
          }
        }
      });
    }
  }

  // The 2 screens of story 2 of E04.
  for (final size in [const Size(568, 320), smallPhoneSize, phoneSize]) {
    for (final locale in ['en', 'de']) {
      final at = '${size.width.toInt()} x ${size.height.toInt()} ($locale)';
      final smallest = size.height < 360 ? 14 : 16;

      /// The app log for the test: its lines are English in every language.
      AppLog longLog() {
        final log = AppLog();
        for (var i = 0; i < 60; i++) {
          log.add(
            'line $i of the log, long enough for more than one row: ' * 3,
          );
        }
        return log;
      }

      /// Everything with a key of [keys] is in full view, each text of the
      /// screen is whole and large enough, and at most one button is ochre.
      void expectScreen(WidgetTester tester, List<String> keys, String reason) {
        expect(tester.takeException(), isNull, reason: reason);
        final screen = Offset.zero & size;
        for (final key in keys) {
          final rect = tester.getRect(byKey(key));
          expect(
            screen.expandToInclude(rect),
            screen,
            reason: '$reason, $key: $rect',
          );
          expect(byKey(key).hitTestable(), findsOneWidget, reason: key);
        }
        for (final element in find.byType(RichText).evaluate()) {
          final text = element.renderObject! as RenderParagraph;
          final style = text.text.style!;
          if (style.fontFamily?.contains('MaterialIcons') ?? false) continue;
          final shown = text.text.toPlainText();
          expect(text.didExceedMaxLines, isFalse, reason: '$reason, $shown');
          expect(
            text.getMinIntrinsicWidth(double.infinity),
            lessThanOrEqualTo(text.constraints.maxWidth),
            reason: '$reason, $shown',
          );
          expect(
            style.fontSize,
            greaterThanOrEqualTo(smallest),
            reason: '$reason, $shown',
          );
        }
        expect(
          tester
              .widgetList<FilledButton>(find.byType(FilledButton))
              .where((button) => button.onPressed != null)
              .length,
          lessThanOrEqualTo(1),
        );
      }

      testWidgets('E04-REQ-11, E04-REQ-14, E04-REQ-16: the settings screen and '
          'its name sheet fit $at', (tester) async {
        await tester.runAsync(loadPhoneFont);
        addTearDown(tester.platformDispatcher.clearTextScaleFactorTestValue);
        tester.view.physicalSize = size;
        tester.view.devicePixelRatio = 1;
        addTearDown(tester.view.reset);
        const keys = [
          'settings-title',
          'language-phone',
          'language-en',
          'language-de',
          'memory-helper-text',
          'memory-helper-switch',
          'settings-name',
          'settings-change-name',
          'settings-log',
          'settings-build',
          'settings-back',
        ];
        for (final font in [1.0, 2.0]) {
          tester.platformDispatcher.textScaleFactorTestValue = font;
          for (final name in [null, 'W' * 16]) {
            await tester.pumpWidget(
              TichuApp(
                key: UniqueKey(),
                storage: playerStorage('aaaa000000000000', name),
                locale: Locale(locale),
              ),
            );
            await tester.pumpAndSettle();
            await tester.tap(byKey('open-settings'));
            await tester.pumpAndSettle();
            expectScreen(tester, keys, 'on, font $font');
            // Nothing scrolls.
            final scrollable = tester.state<ScrollableState>(
              find.descendant(
                of: byKey('settings-screen'),
                matching: find.byType(Scrollable),
              ),
            );
            expect(scrollable.position.maxScrollExtent, 0, reason: '$font');
            await tester.tap(byKey('memory-helper-switch'));
            await tester.pumpAndSettle();
            expectScreen(tester, keys, 'off, font $font');
            // "Back" stays at the right, and the build line stands beside it
            // (E04-REQ-25).
            expect(
              tester.getRect(byKey('settings-back')).left,
              greaterThan(size.width / 2),
            );
            expect(
              tester.getRect(byKey('settings-build')).right,
              lessThanOrEqualTo(tester.getRect(byKey('settings-back')).left),
            );
            await tester.tap(byKey('settings-change-name'));
            await tester.pumpAndSettle();
            expect(tester.takeException(), isNull);
            for (final key in ['name-sheet', 'name-field', 'name-confirm']) {
              final rect = tester.getRect(byKey(key));
              // The upper half: a keyboard covers the lower one.
              expect(
                rect.bottom,
                lessThanOrEqualTo(size.height / 2 + 1),
                reason: '$key, font $font',
              );
            }
          }
        }
      });

      testWidgets('E04-REQ-18: the log screen fits $at', (tester) async {
        await tester.runAsync(loadPhoneFont);
        addTearDown(tester.platformDispatcher.clearTextScaleFactorTestValue);
        tester.binding.defaultBinaryMessenger.setMockMethodCallHandler(
          SystemChannels.platform,
          (_) async => null,
        );
        addTearDown(
          () => tester.binding.defaultBinaryMessenger.setMockMethodCallHandler(
            SystemChannels.platform,
            null,
          ),
        );
        tester.view.physicalSize = size;
        tester.view.devicePixelRatio = 1;
        addTearDown(tester.view.reset);
        for (final font in [1.0, 2.0]) {
          tester.platformDispatcher.textScaleFactorTestValue = font;
          for (final log in [AppLog(), longLog()]) {
            await tester.pumpWidget(
              MaterialApp(
                key: UniqueKey(),
                locale: Locale(locale),
                localizationsDelegates: AppLocalizations.localizationsDelegates,
                supportedLocales: AppLocalizations.supportedLocales,
                theme: woodTheme,
                home: LogScreen(log: log),
              ),
            );
            await tester.pumpAndSettle();
            final empty = log.lines.isEmpty;
            final keys = [
              'log-title',
              empty ? 'log-empty' : 'log-lines',
              'log-back',
              'log-copy',
            ];
            expectScreen(tester, keys, 'font $font');
            // The paper has room for some lines.
            final paper = tester.getRect(byKey('log-paper'));
            expect(paper.height, greaterThan(150));
            if (empty) continue;
            final back = tester.getRect(byKey('log-back'));
            await tester.tap(byKey('log-copy'));
            await tester.pumpAndSettle();
            expectScreen(tester, [...keys, 'log-copy-result'], 'font $font');
            // Nothing has moved.
            expect(tester.getRect(byKey('log-back')), back);
            expect(tester.getRect(byKey('log-paper')), paper);
          }
        }
      });

      testWidgets('E04-REQ-15: "Tricks" with the memory helper off fits $at', (
        tester,
      ) async {
        await tester.runAsync(loadPhoneFont);
        for (final plays in [
          ['Dog'],
          [
            '2s 3j 4s 5p 6r 7j 8j 9j Tr Jj Qj Kj Aj',
            '2p 3p 4p 5r 6p 7s 8p 9p Tp Jp Qp Ks As',
          ],
        ]) {
          await pumpTableMatch(
            tester,
            seatView(
              hand: '2r 3s',
              turn: 0,
              tricks: [
                finishedTrick([
                  for (final (i, cards) in plays.indexed)
                    trickPlay(i + 1, cards),
                ]),
              ],
            ),
            locale: Locale(locale),
            size: size,
            memoryHelper: false,
          );
          await tester.tap(byKey('tricks-button'));
          await tester.pumpAndSettle();
          expect(tester.takeException(), isNull);
          for (final key in [
            'look-title',
            for (var i = 1; i <= plays.length; i++) 'look-play-$i',
            'look-taken',
            'tricks-close',
          ]) {
            final rect = tester.getRect(byKey(key));
            expect(
              tester.getRect(byKey('tricks-panel')).expandToInclude(rect),
              tester.getRect(byKey('tricks-panel')),
              reason: key,
            );
            expect(byKey(key).hitTestable(), findsOneWidget, reason: key);
          }
          expect(
            tester
                .getRect(byKey('look-title'))
                .overlaps(tester.getRect(byKey('tricks-close'))),
            isFalse,
          );
        }
      });
    }
  }

  testWidgets('the level screen with a large font of the phone fits: '
      'nothing is cut, 4 levels do not scroll, and the fifth level is one '
      'short scroll away on a phone 320 high', (tester) async {
    await tester.runAsync(loadPhoneFont);
    tester.platformDispatcher.textScaleFactorTestValue = 2;
    addTearDown(tester.platformDispatcher.clearTextScaleFactorTestValue);
    ScrollableState rows() => tester.state<ScrollableState>(
      find.descendant(
        of: byKey('level-screen'),
        matching: find.byType(Scrollable),
      ),
    );
    await pumpLevelScreen(
      tester,
      appBotLevels.sublist(0, 4),
      locale: const Locale('de'),
      size: const Size(568, 320),
    );
    expect(rows().position.maxScrollExtent, 0);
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
      // 5 rows with room for a finger are higher than this phone: the rows
      // scroll by less than one row, and the last row then shows whole.
      final position = rows().position;
      expect(position.maxScrollExtent, inInclusiveRange(1, 42));
      final last = byKey('level-${appBotLevels.last.level}');
      expect(
        tester.getRect(last).bottom,
        greaterThan(tester.getRect(byKey('level-start')).top),
      );
      position.jumpTo(position.maxScrollExtent);
      await tester.pump();
      expect(
        tester.getRect(last).bottom,
        lessThanOrEqualTo(tester.getRect(byKey('level-start')).top),
      );
      expect(
        byKey('level-${appBotLevels.last.level}-seat-${botSeatPlaces.first}')
            .hitTestable(),
        findsOneWidget,
      );
      // A line that is too long for its column is drawn smaller. It stays
      // at the smallest size of the design for a phone 320 high.
      for (final level in appBotLevels) {
        final text = byKey('level-${level.level}-plays');
        final paragraph = tester.renderObject<RenderParagraph>(text);
        final scale = tester.getRect(text).height / paragraph.size.height;
        expect(
          paragraph.textScaler.scale(paragraph.text.style!.fontSize!) * scale,
          greaterThanOrEqualTo(14),
          reason: '$locale, level ${level.level}',
        );
      }
    }
  });

  // E02-REQ-11, E02-REQ-19: the match result with the line of the levels
  // and the button "Bot report", and the bot report with the row of the
  // fewest deals (OKR-4), with the font of a phone and the longest level
  // names.
  for (final size in [const Size(568, 320), smallPhoneSize, phoneSize]) {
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
        // E02-REQ-26: the report has more rows than a phone is high, so
        // the rows scroll. The first row is in sight at once. Every value
        // and the line about "Continue" come in sight by scrolling, and
        // "Close" stays in sight.
        for (final seat in [3, 2, 1]) {
          final rect = tester.getRect(byKey('report-level-$seat'));
          expect(inside(dialog, rect), isTrue, reason: 'level $seat: $rect');
        }
        for (final key in [
          for (final row in _reportRows)
            for (final seat in [3, 2, 1]) 'report-$row-$seat',
          'bot-report-resumed',
        ]) {
          await tester.ensureVisible(byKey(key));
          await tester.pump();
          final rect = tester.getRect(byKey(key));
          expect(inside(dialog, rect), isTrue, reason: '$key: $rect');
          expect(byKey(key).hitTestable(), findsOneWidget, reason: key);
          expect(byKey('bot-report-close').hitTestable(), findsOneWidget);
        }
        await tester.tap(byKey('bot-report-close'));
        await tester.pumpAndSettle();
        expect(byKey('bot-report-dialog'), findsNothing);
      });
    }
  }

  // E04-REQ-27: the same 2 screens with the longest texts: 3 search bots
  // with the limits that are widest.
  for (final size in [const Size(568, 320), smallPhoneSize, phoneSize]) {
    for (final locale in ['en', 'de']) {
      testWidgets('E04-REQ-27: the match result and the bot report with the '
          'limits of 3 search bots fit ${size.width.toInt()} x '
          '${size.height.toInt()} ($locale)', (tester) async {
        await tester.runAsync(loadPhoneFont);
        final strong = searchStrongBotLevel
            .withLimits(deals: 800, budget: const Duration(milliseconds: 500))
            .spec(1);
        await pumpMatch(
          tester,
          matchEndView(),
          locale: Locale(locale),
          size: size,
          holders: botHolders(strong, strong, strong),
          botReport: botReportOf(
            const [
              Duration(milliseconds: 500),
              Duration(milliseconds: 500),
              Duration(milliseconds: 500),
            ],
            deals: [200, 100, 37],
            resumed: true,
          ),
        );
        expect(tester.takeException(), isNull);
        final screen = Offset.zero & size;
        final smallest = size.height < 360 ? 14 : 16;
        bool inside(Rect outer, Rect inner) =>
            outer.expandToInclude(inner) == outer;
        for (final key in [
          'winner',
          'bot-levels',
          'total-own',
          'double-victory',
          'call-result-0',
          'call-result-3',
          'bot-report',
          'back-home',
          'play-again',
        ]) {
          final rect = tester.getRect(byKey(key));
          expect(inside(screen, rect), isTrue, reason: '$key: $rect');
          expect(byKey(key).hitTestable(), findsOneWidget, reason: key);
        }
        final levels = tester.renderObject<RenderParagraph>(
          byKey('bot-levels'),
        );
        expect(levels.didExceedMaxLines, isFalse);
        expect(levels.text.style!.fontSize, greaterThanOrEqualTo(smallest));

        await tester.tap(byKey('bot-report'));
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);
        final dialog = tester.getRect(byKey('bot-report-dialog'));
        expect(inside(screen, dialog), isTrue, reason: '$dialog');
        for (final key in [
          for (final row in _reportRows)
            for (final seat in [3, 2, 1]) 'report-$row-$seat',
          'bot-report-resumed',
        ]) {
          await tester.ensureVisible(byKey(key));
          await tester.pump();
          final rect = tester.getRect(byKey(key));
          expect(inside(dialog, rect), isTrue, reason: '$key: $rect');
          expect(byKey(key).hitTestable(), findsOneWidget, reason: key);
        }
        // No word of a level is wider than its column.
        for (final seat in [3, 2, 1]) {
          final level = tester.renderObject<RenderParagraph>(
            byKey('report-level-$seat'),
          );
          expect(
            level.getMinIntrinsicWidth(double.infinity),
            lessThanOrEqualTo(level.constraints.maxWidth),
          );
        }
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

  // Story 5 of E03: a seat that waits, a stand-in bot and each line and
  // sheet of a Bluetooth table, with the longest names.
  for (final size in [const Size(568, 320), smallPhoneSize, phoneSize]) {
    for (final locale in ['en', 'de']) {
      final at = '${size.width.toInt()} x ${size.height.toInt()} ($locale)';
      const wide = 'WWWWWWWWWWWWWWWW';
      const long = 'Maximilian-Josef';
      const rules = BotSpec(botId: 'heuristic', level: 1, seed: 1);
      const strong = BotSpec(botId: SearchBot.id, level: 3, seed: 1);
      const mixes = <List<SeatHolder>>[
        [
          HumanHolder('Berta'),
          HumanHolder(wide, waiting: true),
          HumanHolder(long, waiting: true),
          HumanHolder(long, waiting: true),
        ],
        [
          HumanHolder('Berta'),
          HumanHolder(long, waiting: true),
          BotHolder(rules, standInFor: long),
          BotHolder(rules, standInFor: wide),
        ],
        [
          HumanHolder('Berta'),
          HumanHolder('Anna', waiting: true),
          BotHolder(rules, standInFor: 'Anna'),
          BotHolder(rules, standInFor: 'Anna'),
        ],
      ];

      /// The height of the font of the text [key] on the screen, with every
      /// scale.
      double shownSize(WidgetTester tester, Finder text) {
        final paragraph = tester.renderObject<RenderParagraph>(text);
        final scale = tester.getRect(text).height / paragraph.size.height;
        return paragraph.textScaler.scale(paragraph.text.style!.fontSize!) *
            scale;
      }

      Future<void> pump(
        WidgetTester tester,
        SeatView view,
        List<SeatHolder> holders,
        FakeMatchTable table,
        double font, {
        BotReport? botReport,
      }) async {
        tester.platformDispatcher.textScaleFactorTestValue = font;
        addTearDown(tester.platformDispatcher.clearTextScaleFactorTestValue);
        await pumpTableMatch(
          tester,
          view,
          holders: holders,
          table: table,
          locale: Locale(locale),
          size: size,
          botReport: botReport,
        );
        expect(tester.takeException(), isNull);
      }

      testWidgets('E03-REQ-49, E03-REQ-50: a seat that waits, a stand-in bot '
          'and the line of the table lie on nothing else at $at, and no '
          'text of a seat is smaller than 14', (tester) async {
        await tester.runAsync(loadPhoneFont);
        for (final font in [1.0, 2.0]) {
          for (final (index, holders) in mixes.indexed) {
            for (final call in [TichuCall.none, TichuCall.grandTichu]) {
              for (final (name, plays) in [
                ('the largest trick', fullTricks.values.first),
                ('no trick', const <String>[]),
              ]) {
                for (final turn in [0, 1, 2]) {
                  for (final linked in [true, false]) {
                    if (turn == 0 && linked) continue;
                    final view = seatView(
                      hand: 'Dog Mah 2j 3s 5s 7p 9r Tj Ts Qs Kp Ap Phx Dra',
                      turn: turn,
                      trick: [
                        for (final (i, cards) in plays.indexed)
                          trickPlay((turn + 1 + i) % seatCount, cards),
                      ],
                      wish: 9,
                      calls: List.filled(seatCount, call),
                      totals: [-1320, -1180],
                      roundIndex: 12,
                      cardCounts: [14, 14, 14, 14],
                      tricks: [
                        for (var i = 0; i < 24; i++)
                          finishedTrick([trickPlay(i % 4, 'As')]),
                      ],
                    );
                    await pump(
                      tester,
                      view,
                      holders,
                      FakeMatchTable(isHost: linked, linked: linked),
                      font,
                    );
                    final reason =
                        'mix $index, ${call.name}, $name, turn $turn, '
                        'linked $linked, font $font';
                    // The partner at turn: the mark of the turn at a name
                    // on 2 lines. Its stand-in bot is not waited for.
                    final atTurn = holders[turn];
                    final awaited = atTurn is HumanHolder && atTurn.waiting;
                    final lines = [
                      if (!linked)
                        'table-no-link'
                      else if (awaited) ...[
                        'table-waits-for',
                        'table-seat-bot-hint',
                      ],
                    ];
                    final states = [
                      for (var seat = 1; seat < seatCount; seat++) ...[
                        if (holders[seat] is HumanHolder) 'seat-$seat-waits',
                        if (call != TichuCall.none) 'seat-$seat-call',
                      ],
                    ];
                    checkFree(tester, [
                      ...seats,
                      ...states,
                      ...lines,
                      'won-1',
                      'won-2',
                      'won-3',
                      'score-wish',
                      if (plays.isNotEmpty) 'trick-points',
                      if (call == TichuCall.none)
                        'call-tichu'
                      else
                        'seat-0-call',
                      if (turn == 0) 'play',
                      if (turn == 0 && plays.isNotEmpty) 'pass',
                    ], reason);
                    for (final key in lines) {
                      expect(
                        shownSize(tester, byKey(key)),
                        greaterThanOrEqualTo(size.height < 360 ? 14 : 16),
                        reason: '$key, $reason',
                      );
                      if (key == 'table-waits-for') continue;
                      expect(
                        tester
                            .renderObject<RenderParagraph>(byKey(key))
                            .didExceedMaxLines,
                        isFalse,
                        reason: '$key, $reason',
                      );
                    }
                    for (var seat = 1; seat < seatCount; seat++) {
                      for (final text
                          in find
                              .descendant(
                                of: byKey('seat-$seat'),
                                matching: find.byType(RichText),
                              )
                              .evaluate()) {
                        expect(
                          shownSize(tester, find.byWidget(text.widget)),
                          greaterThanOrEqualTo(13.99),
                          reason:
                              '${(text.widget as RichText).text.toPlainText()} '
                              'of seat $seat, $reason',
                        );
                      }
                    }
                  }
                }
              }
            }
          }
        }
      });

      testWidgets('E03-REQ-49: the line of the table lies on nothing else '
          'beside the questions to the player at $at', (tester) async {
        await tester.runAsync(loadPhoneFont);
        final questions = {
          for (final decided in [false, true])
            seatView(
              phase: Phase.grandTichu,
              hand: '2j 5s 7p 9r Tj Qs Ap Dra',
              cardCounts: [8, 8, 8, 8],
              grandTichuDecided: [decided, false, true, true],
            ): [
              if (!decided) ...['prompt', 'grand-tichu-yes', 'grand-tichu-no'],
            ],
          for (final given in [false, true])
            seatView(
              phase: Phase.exchange,
              hand: given
                  ? 'Dog Mah 2j 3s 5s 7p 9r Tj Ts Qs Kp'
                  : 'Dog Mah 2j 3s 5s 7p 9r Tj Ts Qs Kp Ap Phx Dra',
              exchanged: [given, false, true, true],
            ): [
              if (!given) ...[
                'prompt',
                'give-cards',
                'slot-1',
                'slot-2',
                'slot-3',
              ],
            ],
          seatView(
            phase: Phase.dragonGift,
            hand: '2j 4p 8s 8r Tj Ts Qj As Ap',
            turn: 0,
            trick: [trickPlay(3, 'Ts'), trickPlay(0, 'Dra')],
            passes: [1, 2, 3],
            cardCounts: [9, 7, 8, 6],
          ): [
            'dragon-1',
            'dragon-3',
          ],
        };
        for (final font in [1.0, 2.0]) {
          for (final MapEntry(key: view, value: keys) in questions.entries) {
            for (final linked in [true, false]) {
              if (linked && view.phase == Phase.dragonGift) continue;
              await pump(
                tester,
                view,
                mixes.first,
                FakeMatchTable(isHost: linked, linked: linked),
                font,
              );
              checkFree(tester, [
                ...seats,
                ...keys,
                if (linked) ...[
                  'table-waits-for',
                  'table-seat-bot-hint',
                ] else
                  'table-no-link',
              ], '${view.phase}, linked $linked, font $font');
            }
          }
        }
      });

      testWidgets('E03-REQ-53, E03-REQ-56, E03-REQ-57: the sheets of a table '
          'fit $at', (tester) async {
        await tester.runAsync(loadPhoneFont);
        final screen = Offset.zero & size;
        void inView(List<String> keys, {bool button = false}) {
          expect(tester.takeException(), isNull);
          for (final key in keys) {
            final rect = tester.getRect(byKey(key));
            expect(screen.expandToInclude(rect), screen, reason: '$key: $rect');
            if (!button) continue;
            expect(byKey(key).hitTestable(), findsOneWidget, reason: key);
            expect(rect.height, TableLayout.buttonHeight, reason: key);
          }
        }

        for (final font in [1.0, 2.0]) {
          final play = seatView(hand: '3s 5s 7p', turn: 1);
          for (final holders in [mixes[0], mixes[1]]) {
            await pump(
              tester,
              play,
              holders,
              FakeMatchTable(isHost: true),
              font,
            );
            for (var seat = 1; seat < seatCount; seat++) {
              await tester.tap(byKey('seat-$seat'));
              await tester.pumpAndSettle();
              inView(['seat-$seat-information']);
              if (holders[seat] is HumanHolder) {
                inView([
                  for (final level in appBotLevels) 'stand-in-${level.level}',
                ], button: true);
                final sheet = tester.getRect(byKey('seat-$seat-information'));
                for (final level in appBotLevels) {
                  final button = tester.getRect(
                    byKey('stand-in-${level.level}'),
                  );
                  expect(sheet.expandToInclude(button), sheet);
                }
              }
              await tester.tapAt(const Offset(2, 2));
              await tester.pumpAndSettle();
            }
          }
          for (final host in [true, false]) {
            await pump(
              tester,
              play,
              mixes.first,
              FakeMatchTable(isHost: host),
              font,
            );
            await leaveMatch(tester);
            inView(['leave-question']);
            inView(['leave-yes', 'leave-stay'], button: true);
          }
          await pump(
            tester,
            states['round end']!,
            const [
              HumanHolder('Berta'),
              BotHolder(strong),
              BotHolder(strong),
              BotHolder(strong),
            ],
            FakeMatchTable(
              isHost: true,
              waitingPlayers: const [TablePlayer(id: 'c', name: wide)],
            ),
            font,
          );
          await tester.tap(byKey('table-give-seat'));
          await tester.pumpAndSettle();
          inView(['give-seat-title']);
          inView([
            for (var seat = 1; seat < seatCount; seat++) 'give-seat-$seat',
          ], button: true);
        }
      });

      testWidgets('E03-REQ-54, E03-REQ-57: the lines of a table on the round '
          'result and on the match result fit $at', (tester) async {
        await tester.runAsync(loadPhoneFont);
        for (final font in [1.0, 2.0]) {
          for (final linked in [true, false]) {
            await pump(
              tester,
              states['round end']!,
              const [
                HumanHolder('Berta'),
                HumanHolder(wide, waiting: true),
                BotHolder(rules),
                BotHolder(rules),
              ],
              FakeMatchTable(
                isHost: linked,
                linked: linked,
                waitingPlayers: const [TablePlayer(id: 'c', name: wide)],
              ),
              font,
            );
            checkFree(tester, [
              if (linked) ...[
                'table-waits-for',
                'table-seat-bot',
                'table-player-waits',
                'table-give-seat',
              ] else
                'table-no-link',
              'back-home',
              'tricks-button',
              'next-round',
            ], 'round result, linked $linked, font $font');
            // Something of the result stays in view above the lines.
            expect(
              tester.getSize(find.byType(SingleChildScrollView)).height,
              greaterThan(90),
            );
          }
          await pump(
            tester,
            states['match end']!,
            const [
              HumanHolder('Berta'),
              BotHolder(strong),
              BotHolder(strong),
              BotHolder(strong),
            ],
            FakeMatchTable(
              isHost: true,
              drops: 12,
              rejoins: 11,
              seatedAfter: const Duration(seconds: 138),
            ),
            font,
            // The session of a host always has a bot report.
            botReport: botReportOf(const [
              Duration(seconds: 1),
              Duration(seconds: 1),
              Duration(seconds: 1),
            ]),
          );
          checkFree(tester, const [
            'winner',
            'bot-report',
            'back-home',
            'table-drops',
            'table-seated-after',
          ], 'match result, font $font');
          for (final key in ['table-drops', 'table-seated-after']) {
            expect(shownSize(tester, byKey(key)), greaterThanOrEqualTo(14));
          }
          // The counts leave the buttons their size.
          for (final key in ['bot-report', 'back-home']) {
            expect(
              // On the screen, with the scale of the row.
              tester.getRect(byKey(key)).height,
              greaterThanOrEqualTo(43.99),
              reason: '$key, font $font',
            );
          }
        }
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

  // Story 4 of E03: the screens and sheets of the Bluetooth table, with the
  // font of a phone, the largest font of the phone and the longest names.
  group('the Bluetooth table', () {
    const sizes = [Size(568, 320), phoneSize];
    // 16 wide characters: the longest name of a player.
    const anna = 'WWWWWWWWWWWWWWWW';
    const berta = 'MMMMMMMMMMMMMMMM';
    const carl = 'Maximilian-Josef';
    late FakeRadio radio;
    late FakePeripheralPort peripheral;
    late FakeCentralPort central;
    late List<TablePhone> others;

    setUp(() {
      radio = FakeRadio();
      peripheral = radio.peripheral('this-phone');
      central = radio.central('this-phone');
      others = [];
    });

    bool inside(Rect outer, Rect inner) =>
        outer.expandToInclude(inner) == outer;

    /// Starts the app with the stored name [name], with the largest font
    /// of the phone.
    Future<void> pumpApp(
      WidgetTester tester, {
      required String locale,
      required Size size,
      String? name = anna,
      String? savedMatch,
      RejoinRecord? rejoin,
    }) async {
      tester.platformDispatcher.textScaleFactorTestValue = 2;
      addTearDown(tester.platformDispatcher.clearTextScaleFactorTestValue);
      tester.view.physicalSize = size;
      tester.view.devicePixelRatio = 1;
      addTearDown(tester.view.reset);
      await tester.pumpWidget(const SizedBox());
      await settle(tester);
      final storage = playerStorage('aaaa000000000000', name);
      if (rejoin != null) await storeRejoin(storage, rejoin);
      if (savedMatch != null) {
        await storage.write(savedSoloMatchKey, savedMatch);
      }
      await tester.pumpWidget(
        TichuApp(
          key: UniqueKey(),
          newSession: (_, _) => throw StateError('not started'),
          storage: storage,
          locale: Locale(locale),
          bluetooth: BluetoothParts(
            peripheral: peripheral,
            central: central,
            keepScreenOn: (on) async {},
          ),
        ),
      );
      await tester.pumpAndSettle();
    }

    Future<void> tap(WidgetTester tester, String key) async {
      await tester.tap(byKey(key));
      await tester.pumpAndSettle();
      await settle(tester);
    }

    Future<void> pumpTables(
      WidgetTester tester, {
      required String locale,
      required Size size,
      String? name = anna,
    }) async {
      await pumpApp(tester, locale: locale, size: size, name: name);
      await tap(tester, 'play-with-friends');
    }

    Future<TablePhone> hostOf(
      WidgetTester tester,
      String deviceId,
      String name,
    ) async {
      final host = TablePhone(
        radio,
        deviceId,
        name: name,
        playerId: 'bbbb00000000000${others.length}',
      );
      others.add(host);
      await host.openOn(tester);
      await host.createOn(tester);
      return host;
    }

    Future<TablePhone> joinerOf(
      WidgetTester tester,
      String hostDeviceId,
      String deviceId,
      String name,
    ) async {
      final joiner = TablePhone(
        radio,
        deviceId,
        name: name,
        playerId: 'bbbb00000000000${others.length}',
      );
      others.add(joiner);
      await joiner.openOn(tester);
      await joiner.joinOn(tester, hostDeviceId);
      return joiner;
    }

    Future<void> end(WidgetTester tester) async {
      await tester.pumpWidget(const SizedBox());
      await settle(tester);
      for (final phone in others) {
        await phone.closeOn(tester);
      }
      others.clear();
      await settle(tester);
    }

    /// Every widget of [keys] lies in the screen, in full, where a finger
    /// reaches it.
    void expectInView(WidgetTester tester, Size size, List<String> keys) {
      expect(tester.takeException(), isNull);
      for (final key in keys) {
        final rect = tester.getRect(byKey(key));
        expect(inside(Offset.zero & size, rect), isTrue, reason: '$key: $rect');
        expect(byKey(key).hitTestable(), findsOneWidget, reason: key);
      }
    }

    /// No line of the text [key] is cut or scaled down.
    void expectWhole(WidgetTester tester, String key) {
      final text = tester.renderObject<RenderParagraph>(byKey(key));
      expect(text.didExceedMaxLines, isFalse, reason: key);
      // The rectangle on the screen is as wide as the paragraph: no
      // `FittedBox` has made the text smaller.
      expect(
        tester.getRect(byKey(key)).width,
        closeTo(text.size.width, 0.01),
        reason: key,
      );
    }

    for (final size in sizes) {
      for (final locale in ['en', 'de']) {
        final at = '${size.width.toInt()} x ${size.height.toInt()} ($locale)';

        testWidgets('the home screen with "Play with friends" fits $at', (
          tester,
        ) async {
          await tester.runAsync(loadPhoneFont);
          TableSnapshot? match;
          newSoloSession((
            bots: {for (final place in botSeatPlaces) place: rulesBotLevel},
            targetPoints: soloTargetPoints,
          ), (snapshot) => match = snapshot).dispose();
          for (final (saved, keys) in [
            (null, ['new-match', 'play-with-friends', 'link-test']),
            (
              'no table snapshot',
              [
                'save-unreadable',
                'new-match',
                'play-with-friends',
                'link-test',
              ],
            ),
            (
              jsonEncode(match!.toJson()),
              [
                'continue-match',
                'saved-standing',
                'new-match',
                'play-with-friends',
                'link-test',
              ],
            ),
          ]) {
            await pumpApp(
              tester,
              locale: locale,
              size: size,
              savedMatch: saved,
            );
            expectInView(tester, size, keys);
            var bottom = 0.0;
            for (final key in keys) {
              final rect = tester.getRect(byKey(key));
              expect(rect.top, greaterThanOrEqualTo(bottom), reason: key);
              bottom = rect.bottom;
            }
            // The text of the button is not cut.
            final label = find.descendant(
              of: byKey('play-with-friends'),
              matching: find.byType(Text),
            );
            expect(
              inside(
                tester.getRect(byKey('play-with-friends')),
                tester.getRect(label),
              ),
              isTrue,
            );
          }
          await end(tester);
        });

        testWidgets('the list of tables fits $at', (tester) async {
          await tester.runAsync(loadPhoneFont);
          // The longest text of a problem, with "Try again".
          central.permissionDenied = true;
          await pumpTables(tester, locale: locale, size: size);
          expectInView(tester, size, [
            'tables-title',
            'tables-problem',
            'table-create',
            'table-try-again',
            'tables-back',
          ]);
          expectWhole(tester, 'tables-title');
          for (final key in [
            'table-create',
            'table-try-again',
            'tables-back',
          ]) {
            expect(tester.getSize(byKey(key)), const Size(184, 44));
          }
          final sheet = tester.getRect(find.byType(ListView));
          expect(
            inside(sheet, tester.getRect(byKey('tables-problem'))),
            isTrue,
          );
          await end(tester);

          // No table, and then 3 tables with the longest names, after a
          // table that refused the phone.
          central.permissionDenied = false;
          await pumpTables(tester, locale: locale, size: size);
          expectInView(tester, size, ['tables-none', 'table-create']);
          final full = await hostOf(tester, 'host-1', berta);
          for (final (i, name) in ['Carl', 'Dora', 'Emil'].indexed) {
            await joinerOf(tester, 'host-1', 'phone-$i', name);
          }
          await hostOf(tester, 'host-2', carl);
          await hostOf(tester, 'host-3', anna);
          await settle(tester);
          expect(full.controller.seating!.emptySeats, isEmpty);
          await tap(tester, 'table-host-1');
          expectInView(tester, size, [
            'tables-problem',
            'table-host-1',
            'table-host-2',
            'table-create',
            'tables-back',
          ]);
          for (final id in ['host-1', 'host-2', 'host-3']) {
            // A row is a tap target, and its name is not cut.
            final row = tester.getRect(byKey('table-$id'));
            expect(row.height, greaterThanOrEqualTo(44));
            final name = find.descendant(
              of: byKey('table-$id'),
              matching: find.byType(Text),
            );
            expect(inside(row, tester.getRect(name)), isTrue, reason: id);
            expect(
              tester.renderObject<RenderParagraph>(name).didExceedMaxLines,
              isFalse,
            );
          }
          // The third table is in reach with the list.
          await tester.ensureVisible(byKey('table-host-3'));
          await tester.pump();
          expectInView(tester, size, ['table-host-3']);
          await end(tester);
        });

        testWidgets('the name sheet and "Connecting" fit $at', (tester) async {
          await tester.runAsync(loadPhoneFont);
          final host = await hostOf(tester, 'host-1', berta);
          await pumpTables(tester, locale: locale, size: size, name: null);
          await tap(tester, 'table-host-1');
          expectInView(tester, size, [
            'name-sheet',
            'name-field',
            'name-confirm',
          ]);
          expect(tester.getSize(byKey('name-confirm')).height, 44);
          // The upper half: a keyboard covers the lower one.
          expect(
            tester.getRect(byKey('name-sheet')).bottom,
            lessThanOrEqualTo(size.height / 2),
          );
          final button = tester.getRect(byKey('name-confirm'));
          final label = find.descendant(
            of: byKey('name-confirm'),
            matching: find.byType(Text),
          );
          expect(inside(button, tester.getRect(label)), isTrue);
          // The longest name is in the field in full.
          await tester.enterText(byKey('name-field'), anna);
          await tester.pump();
          expect(tester.takeException(), isNull);
          final field = tester.getRect(byKey('name-field'));
          final typed = tester.getRect(
            find.descendant(
              of: byKey('name-field'),
              matching: find.byType(EditableText),
            ),
          );
          expect(inside(field, typed), isTrue);
          expect(typed.width, greaterThan(190));

          host.peripheral.reachable = false;
          await tap(tester, 'name-confirm');
          expectInView(tester, size, [
            'table-wait-name',
            'table-wait',
            'table-back',
          ]);
          expectWhole(tester, 'table-wait-name');
          expectWhole(tester, 'table-wait');
          expect(tester.getSize(byKey('table-back')), const Size(184, 44));
          await end(tester);
        });

        testWidgets('the open table of the host and its sheets fit $at', (
          tester,
        ) async {
          await tester.runAsync(loadPhoneFont);
          await pumpTables(tester, locale: locale, size: size);
          await tap(tester, 'table-create');
          await joinerOf(tester, 'this-phone', 'phone-b', berta);
          await joinerOf(tester, 'this-phone', 'phone-c', carl);
          await settle(tester);
          // The longest name of a level at the empty seat.
          await tap(tester, 'table-seat-3');
          await tap(tester, 'seat-level-3');

          const side = [
            'table-hint',
            'table-target',
            'table-start',
            'table-leave',
          ];
          expectInView(tester, size, [
            for (var seat = 0; seat < seatCount; seat++) 'table-seat-$seat',
            ...side,
          ]);
          expectWhole(tester, 'table-hint');
          for (final key in ['table-target', 'table-start', 'table-leave']) {
            expect(
              tester.getSize(byKey(key)),
              const Size(184, 44),
              reason: key,
            );
          }
          // No seat lies on another seat or on the column of buttons, and
          // each is a tap target.
          final seats = [
            for (var seat = 0; seat < seatCount; seat++)
              tester.getRect(byKey('table-seat-$seat')),
          ];
          final column = tester.getRect(byKey('table-target')).left;
          for (final (i, seat) in seats.indexed) {
            expect(seat.height, greaterThanOrEqualTo(44));
            expect(seat.right, lessThanOrEqualTo(column), reason: '$i');
            for (final other in seats.skip(i + 1)) {
              expect(seat.overlaps(other), isFalse, reason: '$i: $seat $other');
            }
            for (final line in ['name', 'team']) {
              final text = tester.getRect(byKey('table-seat-$i-$line'));
              expect(inside(seat, text), isTrue, reason: '$i $line');
            }
          }
          // The longest names are not cut and not scaled down.
          for (var seat = 0; seat < seatCount; seat++) {
            expectWhole(tester, 'table-seat-$seat-name');
            expectWhole(tester, 'table-seat-$seat-team');
          }

          // The menu of the target points.
          await tap(tester, 'table-target');
          expectInView(tester, size, [
            for (final points in targetPointsChoices) 'table-target-$points',
          ]);
          await tap(tester, 'table-target-2000');
          expectInView(tester, size, ['table-target']);
          final target = tester.getRect(byKey('table-target'));
          expect(
            inside(target, tester.getRect(byKey('table-target-text'))),
            isTrue,
          );

          // The sheet of an empty seat: the bot with its limits, the 4
          // levels and the 2 players to swap with.
          await tap(tester, 'table-seat-3');
          expectInView(tester, size, [
            'seat-sheet-title',
            'seat-sheet-plays',
            'seat-sheet-information',
            'seat-sheet-limits',
            for (var level = 0; level < 4; level++) 'seat-level-$level',
          ]);
          for (final seat in [0, 1, 2]) {
            await tester.ensureVisible(byKey('seat-swap-$seat'));
            await tester.pump();
            expectInView(tester, size, ['seat-swap-$seat']);
            final button = tester.getRect(byKey('seat-swap-$seat'));
            for (final text in tester.widgetList(
              find.descendant(
                of: byKey('seat-swap-$seat'),
                matching: find.byType(Text),
              ),
            )) {
              expect(
                inside(button, tester.getRect(find.byWidget(text))),
                isTrue,
                reason: '$seat',
              );
            }
          }
          await tester.tapAt(const Offset(4, 4));
          await tester.pumpAndSettle();
          expect(byKey('seat-sheet'), findsNothing);

          // The sheet of a player: 3 seats to swap with.
          await tap(tester, 'table-seat-1');
          expectInView(tester, size, [
            'seat-sheet-title',
            'seat-swap-0',
            'seat-swap-2',
            'seat-swap-3',
          ]);
          await end(tester);
        });

        testWidgets('the open table of a joiner and its sheet fit $at', (
          tester,
        ) async {
          await tester.runAsync(loadPhoneFont);
          final host = await hostOf(tester, 'host-1', berta);
          await joinerOf(tester, 'host-1', 'phone-c', carl);
          host.controller
            ..setLevel(3, searchStrongBotLevel)
            ..setTargetPoints(2000);
          await pumpTables(tester, locale: locale, size: size);
          await tap(tester, 'table-host-1');
          // The link is down: the column has its most lines.
          host.peripheral.reachable = false;
          radio.breakConnection(central);
          await settle(tester);

          expectInView(tester, size, [
            for (var seat = 0; seat < seatCount; seat++) 'table-seat-$seat',
            'table-target-text',
            'table-host-starts',
            'table-not-linked',
            'table-leave',
          ]);
          for (final key in [
            'table-target-text',
            'table-host-starts',
            'table-not-linked',
          ]) {
            expectWhole(tester, key);
          }
          final seats = [
            for (var seat = 0; seat < seatCount; seat++)
              tester.getRect(byKey('table-seat-$seat')),
          ];
          for (final (i, seat) in seats.indexed) {
            for (final other in seats.skip(i + 1)) {
              expect(seat.overlaps(other), isFalse, reason: '$i: $seat $other');
            }
          }

          await tap(tester, 'table-seat-3');
          expectInView(tester, size, [
            'seat-sheet-title',
            'seat-sheet-plays',
            'seat-sheet-information',
            'seat-sheet-limits',
            'seat-sheet-close',
          ]);
          // The cross lies on no text.
          final cross = tester.getRect(byKey('seat-sheet-close'));
          for (final key in [
            'seat-sheet-title',
            'seat-sheet-plays',
            'seat-sheet-information',
            'seat-sheet-limits',
          ]) {
            expectWhole(tester, key);
            expect(cross.overlaps(tester.getRect(byKey(key))), isFalse);
          }
          await end(tester);
        });

        testWidgets('a table whose match runs fits $at', (tester) async {
          await tester.runAsync(loadPhoneFont);
          final host = await hostOf(tester, 'host-1', berta);
          await joinerOf(tester, 'host-1', 'phone-c', carl);
          host.controller.startMatch();
          await settle(tester);
          await pumpTables(tester, locale: locale, size: size);
          await tap(tester, 'table-host-1');
          expectInView(tester, size, ['table-waiting', 'table-leave']);
          expectWhole(tester, 'table-waiting');
          await end(tester);
        });

        testWidgets('E03-REQ-51: the rejoin offer and the search for the '
            'table fit $at', (tester) async {
          await tester.runAsync(loadPhoneFont);
          await hostOf(tester, 'host-2', carl);
          await pumpApp(
            tester,
            locale: locale,
            size: size,
            rejoin: const RejoinRecord(deviceId: 'gone', name: berta),
          );
          await settle(tester);
          await tester.pumpAndSettle();
          expectInView(tester, size, [
            'rejoin-offer',
            'rejoin-no',
            'rejoin-back',
          ]);
          await tap(tester, 'rejoin-back');
          expectInView(tester, size, [
            'tables-rejoin',
            'table-host-2',
            'table-create',
            'tables-back',
          ]);
          expectWhole(tester, 'tables-rejoin');
          await end(tester);
        });

        testWidgets('E03-REQ-45: the texts of a closed table and the match '
            'result of a table fit $at', (tester) async {
          await tester.runAsync(loadPhoneFont);
          tester.platformDispatcher.textScaleFactorTestValue = 2;
          addTearDown(tester.platformDispatcher.clearTextScaleFactorTestValue);
          for (final reason in TableClosedReason.values) {
            final session = await pumpTableMatch(
              tester,
              seatView(
                hand: '2j 3j 4j 5j 6j 7j 8j 9j Tj Jj Qj Kj Aj Dra',
                turn: 1,
                trick: [trickPlay(3, '5s')],
              ),
              locale: Locale(locale),
              size: size,
            );
            session.fail(TableClosed(reason));
            await tester.pumpAndSettle();
            expectInView(tester, size, ['failure', 'failure-home']);
            expectWhole(tester, 'failure');
            expect(tester.getSize(byKey('failure-home')).height, 44);
          }
          await pumpTableMatch(
            tester,
            matchEndView(),
            locale: Locale(locale),
            size: size,
          );
          expectInView(tester, size, ['winner', 'bot-levels', 'back-home']);
          expect(byKey('play-again'), findsNothing);
        });
      }
    }
  });
}

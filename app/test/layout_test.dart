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
          // first cards: every card that can be marked is marked.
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
            for (final key in ['level-title', 'level-information']) {
              final text = tester.renderObject<RenderParagraph>(byKey(key));
              expect(text.didExceedMaxLines, isFalse, reason: key);
              expect(text.size.width, greaterThan(100), reason: key);
              // In one line, as on the mock-up.
              expect(text.size.height, lessThan(26), reason: key);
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
              // the card.
              for (final level in levels.where((level) => level.hasLimits)) {
                final id = 'level-${level.level}';
                // The entries of each menu. The last one is the widest
                // value of its limit: the test leaves it in the card.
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

            Rect? before;
            for (final level in levels) {
              final id = 'level-${level.level}';
              final card = tester.getRect(byKey(id));
              expect(inside(screen, card), isTrue, reason: '$id: $card');
              // The cards lie side by side and have the same size.
              if (before != null) {
                expect(card.left, greaterThan(before.right), reason: id);
                expect(card.top, before.top, reason: id);
                expect(card.size, before.size, reason: id);
              }
              before = card;
              // Nothing in the card needs scrolling.
              final scrollable = tester.state<ScrollableState>(
                find.descendant(
                  of: byKey(id),
                  matching: find.byType(Scrollable),
                ),
              );
              expect(scrollable.position.maxScrollExtent, 0, reason: id);
              var bottom = card.top;
              for (final key in ['$id-name', '$id-plays']) {
                final rect = tester.getRect(byKey(key));
                expect(inside(card, rect), isTrue, reason: '$key: $rect');
                expect(rect.top, greaterThanOrEqualTo(bottom), reason: key);
                bottom = rect.bottom;
                final text = tester.renderObject<RenderParagraph>(byKey(key));
                expect(text.didExceedMaxLines, isFalse, reason: key);
              }
              // E02-REQ-22: the 2 limits of a search level lie between
              // the texts and the seats, with room for a finger and with
              // their whole label and value.
              if (level.hasLimits) {
                for (final limit in ['deals', 'time']) {
                  final key = '$id-$limit';
                  final rect = tester.getRect(byKey(key));
                  expect(inside(card, rect), isTrue, reason: '$key: $rect');
                  expect(rect.top, greaterThanOrEqualTo(bottom), reason: key);
                  bottom = rect.bottom;
                  expect(rect.height, greaterThanOrEqualTo(28), reason: key);
                  expect(rect.width, greaterThanOrEqualTo(100), reason: key);
                  expect(byKey(key).hitTestable(), findsOneWidget);
                  for (final part in ['$key-label', '$key-value']) {
                    final text = tester.renderObject<RenderParagraph>(
                      byKey(part),
                    );
                    expect(text.didExceedMaxLines, isFalse, reason: part);
                    expect(text.size.height, lessThan(26), reason: part);
                  }
                }
              }
              for (final place in botSeatPlaces) {
                final key = '$id-seat-$place';
                final rect = tester.getRect(byKey(key));
                expect(inside(card, rect), isTrue, reason: '$key: $rect');
                expect(rect.top, greaterThanOrEqualTo(bottom), reason: key);
                bottom = rect.bottom;
                // Room for a finger.
                expect(rect.height, greaterThanOrEqualTo(28), reason: key);
                expect(rect.width, greaterThanOrEqualTo(100), reason: key);
                expect(byKey(key).hitTestable(), findsOneWidget);
                // The whole name of the seat.
                final label = tester.renderObject<RenderParagraph>(
                  find
                      .descendant(
                        of: byKey(key),
                        matching: find.byType(RichText),
                      )
                      .last,
                );
                expect(label.didExceedMaxLines, isFalse, reason: key);
              }
            }
          }
        });
      }
    }
  }

  testWidgets('the level screen with a large font of the phone throws '
      'nothing: a card scrolls when it is too low', (tester) async {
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

  // INV-2, E01-REQ-33: a panel clips what does not fit, so a cut text
  // throws nothing. The check needs the font of a phone: the test font is
  // far wider.
  for (final size in [phoneSize, smallPhoneSize, const Size(568, 320)]) {
    for (final locale in ['en', 'de']) {
      testWidgets('the bot information is in full view at '
          '${size.width.toInt()} x ${size.height.toInt()} ($locale)', (
        tester,
      ) async {
        await tester.runAsync(loadPhoneFont);
        for (final name in ['grand tichu', 'playing', 'passes']) {
          await pumpMatch(
            tester,
            states[name]!,
            locale: Locale(locale),
            size: size,
          );
          for (var seat = 1; seat < seatCount; seat++) {
            final text = find.byKey(Key('seat-$seat-information'));
            final paragraph = tester.renderObject<RenderParagraph>(text);
            expect(
              paragraph.didExceedMaxLines,
              isFalse,
              reason: '$name, seat $seat',
            );
            final panel = tester.getRect(find.byKey(Key('seat-$seat')));
            final rect = tester.getRect(text);
            expect(
              panel.contains(rect.topLeft) && panel.contains(rect.bottomRight),
              isTrue,
              reason: '$name, seat $seat: $rect is not in $panel',
            );
            // Not shrunk below a size that a player can read.
            expect(
              paragraph.getTransformTo(null).getMaxScaleOnAxis(),
              greaterThanOrEqualTo(0.8),
              reason: '$name, seat $seat',
            );
          }
          await tester.tap(find.byKey(const Key('leave')));
          await tester.pumpAndSettle();
        }
      });
    }
  }

  // E01-REQ-42: a play at each seat, a straight of 14 cards at one of them
  // and 14 cards in the hand of the player.
  const longStraight = 'Mah 2j 3s 4p 5r 6j 7s 8p 9r Tj Js Qp Kr Aj';
  const shortPlays = ['2s 3j 4s 5p 6r', '3p 4j 5s 6p 7r', '4r 5j 6s 7p 8r'];
  SeatView playAtEachSeat(int longSeat, {bool allLong = false}) {
    var short = 0;
    return seatView(
      hand: 'Dog Mah 2j 3s 5s 7p 9r Tj Ts Qs Kp Ap Phx Dra',
      turn: 0,
      trick: [
        // The seat with the long play is the last one: its play is on top.
        for (final seat in [
          for (var seat = 0; seat < seatCount; seat++)
            if (seat != longSeat) seat,
          longSeat,
        ])
          trickPlay(
            seat,
            seat == longSeat || allLong ? longStraight : shortPlays[short++],
          ),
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
      cardCounts: [14, 9, 9, 9],
      tricks: [
        for (var i = 0; i < 12; i++) finishedTrick([trickPlay(1, 'As')]),
      ],
    );
  }

  /// Checks the places of what lies in front of the seats: on the screen,
  /// on no seat panel, not on each other, not on the hand, and each one
  /// nearer to its own seat panel than to any other.
  void checkPlaces(WidgetTester tester, Size size, String reason) {
    final screen = Offset.zero & size;
    final panels = [
      for (var seat = 0; seat < seatCount; seat++)
        tester.getRect(byKey('seat-$seat')),
    ];
    final hand = tester.getRect(byKey('hand'));
    final places = <int, Rect>{};
    for (var seat = 0; seat < seatCount; seat++) {
      final play = byKey('play-seat-$seat');
      final passed = byKey('passed-seat-$seat');
      final key = play.evaluate().isNotEmpty
          ? 'play-seat-$seat'
          : 'passed-seat-$seat';
      expect(byKey(key), findsOneWidget, reason: '$reason, seat $seat');
      expect(
        play.evaluate().length + passed.evaluate().length,
        1,
        reason: '$reason, seat $seat',
      );
      final rect = tester.getRect(byKey(key));
      places[seat] = rect;
      expect(rect.isEmpty, isFalse, reason: '$reason, seat $seat');
      expect(
        screen.contains(rect.topLeft) && screen.contains(rect.bottomRight),
        isTrue,
        reason: '$reason, seat $seat: $rect is not on the screen',
      );
      expect(nearestSeat(tester, key), seat, reason: reason);
      for (var other = 0; other < seatCount; other++) {
        expect(
          rect.overlaps(panels[other]),
          isFalse,
          reason: '$reason: seat $seat lies on the panel of seat $other',
        );
      }
      expect(
        rect.overlaps(hand),
        isFalse,
        reason: '$reason: seat $seat lies on the hand',
      );
      // Each card of the play lies inside the place of the play, at a
      // width that a player can read.
      for (final face
          in find
              .descendant(of: byKey(key), matching: find.byType(CardFace))
              .evaluate()) {
        final card = tester.getRect(find.byWidget(face.widget));
        expect(
          rect.inflate(0.5).contains(card.topLeft) &&
              rect.inflate(0.5).contains(card.bottomRight),
          isTrue,
          reason: '$reason, seat $seat: $card is not in $rect',
        );
        expect(
          card.width,
          greaterThanOrEqualTo(19.9),
          reason: '$reason, seat $seat',
        );
      }
    }
    for (var a = 0; a < seatCount; a++) {
      for (var b = a + 1; b < seatCount; b++) {
        expect(
          places[a]!.overlaps(places[b]!),
          isFalse,
          reason: '$reason: seat $a lies on seat $b',
        );
      }
    }
  }

  for (final size in [phoneSize, smallPhoneSize, const Size(568, 320)]) {
    for (final locale in ['en', 'de']) {
      final name =
          '${size.width.toInt()} x ${size.height.toInt()} '
          '($locale)';
      testWidgets('E01-REQ-42: a play at each seat, one of them a straight '
          'of 14 cards, lies at its own seat at $name', (tester) async {
        for (var longSeat = 0; longSeat < seatCount; longSeat++) {
          final session = await pumpMatch(
            tester,
            playAtEachSeat(longSeat),
            locale: Locale(locale),
            size: size,
          );
          expect(handCards(tester), hasLength(14));
          expect(playAtSeat(tester, longSeat), hasLength(14));
          expect(isTopPlay(tester, longSeat), isTrue);
          checkPlaces(tester, size, 'long play at seat $longSeat');
          expect(tester.takeException(), isNull);

          // The same with the longest text in the line of the messages.
          session.answer = (_) => RejectReason.wrongType;
          await tapHandCard(tester, '3s');
          await tester.tap(find.byKey(const Key('play')));
          await tester.pumpAndSettle();
          expect(find.byKey(const Key('rejection')), findsOneWidget);
          checkPlaces(tester, size, 'rejection, long play at seat $longSeat');
          expect(tester.takeException(), isNull);

          await tester.tap(find.byKey(const Key('leave')));
          await tester.pumpAndSettle();
        }
      });

      testWidgets('E01-REQ-42: 4 plays of 14 cards fit $name', (tester) async {
        await pumpMatch(
          tester,
          playAtEachSeat(1, allLong: true),
          locale: Locale(locale),
          size: size,
        );
        for (var seat = 0; seat < seatCount; seat++) {
          expect(playAtSeat(tester, seat), hasLength(14));
        }
        checkPlaces(tester, size, '4 long plays');
        expect(tester.takeException(), isNull);
      });

      testWidgets('E01-REQ-42: "passed" at 3 seats and a play at the fourth '
          'lie at their seats at $name', (tester) async {
        await tester.runAsync(loadPhoneFont);
        for (var playSeat = 0; playSeat < seatCount; playSeat++) {
          await pumpMatch(
            tester,
            seatView(
              hand: 'Dog Mah 2j 3s 5s 7p 9r Tj Ts Qs Kp Ap Phx Dra',
              phase: Phase.dragonGift,
              turn: playSeat,
              trick: [trickPlay(playSeat, 'Dra')],
              passes: [
                for (var i = 1; i < seatCount; i++) (playSeat + i) % seatCount,
              ],
              cardCounts: [14, 9, 9, 9],
            ),
            locale: Locale(locale),
            size: size,
          );
          for (var seat = 0; seat < seatCount; seat++) {
            expect(
              byKey('passed-seat-$seat'),
              seat == playSeat ? findsNothing : findsOneWidget,
            );
            if (seat == playSeat) continue;
            // The whole word shows.
            final paragraph = tester.renderObject<RenderParagraph>(
              byKey('passed-seat-$seat'),
            );
            expect(paragraph.didExceedMaxLines, isFalse, reason: '$seat');
          }
          checkPlaces(tester, size, 'play at seat $playSeat');
          expect(tester.takeException(), isNull);
          await tester.tap(find.byKey(const Key('leave')));
          await tester.pumpAndSettle();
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
        // The button with its number is in full view.
        final button = find.descendant(
          of: byKey('tricks-button'),
          matching: find.byType(Text),
        );
        expect(tester.widget<Text>(button).data, endsWith(': 23'));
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

        // Part 2: the list is beside the overview and shows the newest
        // trick first; the older ones come with scrolling.
        final list = tester.getRect(byKey('tricks-list'));
        final overview = tester.getRect(byKey('overview'));
        expect(list.overlaps(overview), isFalse);
        expect(panel.expandToInclude(list), panel, reason: '$list');
        expect(panel.expandToInclude(overview), panel, reason: '$overview');
        expect(byKey('trick-row-23-taken').hitTestable(), findsOneWidget);
        await tester.dragUntilVisible(
          byKey('trick-row-1'),
          byKey('tricks-list'),
          const Offset(0, 120),
        );
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);
        // The trick with 6 plays of 14 cards: each play inside the list.
        for (var play = 1; play <= 6; play++) {
          final rect = tester.getRect(byKey('trick-row-1-play-$play'));
          expect(rect.left, greaterThanOrEqualTo(list.left), reason: '$play');
          expect(rect.right, lessThanOrEqualTo(list.right), reason: '$play');
          expect(
            find.descendant(
              of: byKey('trick-row-1-play-$play'),
              matching: find.byType(CardFace),
            ),
            findsNWidgets(14),
          );
        }
        for (final key in ['trick-row-1-taken', 'trick-row-3-taken']) {
          await tester.dragUntilVisible(
            byKey(key).hitTestable(),
            byKey('tricks-list'),
            const Offset(0, -40),
          );
          final text = tester.renderObject<RenderParagraph>(byKey(key));
          expect(text.didExceedMaxLines, isFalse, reason: key);
        }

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
      await tester.tap(find.byKey(const Key('leave')));
      await tester.pumpAndSettle();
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
      await tester.tap(find.byKey(const Key('leave')));
      await tester.pumpAndSettle();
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

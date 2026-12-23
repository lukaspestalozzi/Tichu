import 'dart:math' as math;

import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart' hide Card;
import 'package:tichu_app/match/moments.dart';
import 'package:tichu_app/match/trick_on_table.dart';
import 'package:tichu_engine/tichu_engine.dart';

import 'support.dart';

const _hand = '2j 3s 5s 6s 7p 8p 9r Tj Ts Qs Kp Ap Phx Dra';

List<TichuCall> _calls(Map<int, TichuCall> calls) => [
  for (var seat = 0; seat < seatCount; seat++) calls[seat] ?? TichuCall.none,
];

Future<void> _tap(WidgetTester tester, String key) async {
  await tester.tap(byKey(key));
  await tester.pumpAndSettle();
}

/// The room between two rectangles.
double _gap(Rect a, Rect b) => Offset(
  [a.left - b.right, b.left - a.right, 0.0].reduce(math.max),
  [a.top - b.bottom, b.top - a.bottom, 0.0].reduce(math.max),
).distance;

void main() {
  group('E05-REQ-31 a call asks first', () {
    for (final (grand, language, title, points, yes) in [
      (
        false,
        'en',
        'Call Tichu?',
        '100 points if you go out first, minus 100 if not.',
        'Call Tichu',
      ),
      (
        true,
        'de',
        'Grosses Tichu ansagen?',
        '200 Punkte, wenn du zuerst fertig bist, sonst 200 Minuspunkte.',
        'Grosses Tichu ansagen',
      ),
    ]) {
      testWidgets(title, (tester) async {
        final session = await pumpMatch(
          tester,
          grand
              ? seatView(
                  phase: Phase.grandTichu,
                  hand: '2j 5s 7p 9r Tj Qs Ap Dra',
                  grandTichuDecided: [false, true, true, true],
                )
              : seatView(hand: _hand, turn: 1),
          locale: Locale(language),
        );
        final button = grand ? 'grand-tichu-yes' : 'call-tichu';
        await _tap(tester, button);
        expect(find.text(title), findsOneWidget);
        expect(find.text(points), findsOneWidget);
        expect(session.sent, isEmpty);

        // "No" and a tap beside the sheet send nothing.
        await _tap(tester, 'confirm-no');
        expect(byKey('confirm-call'), findsNothing);
        await _tap(tester, button);
        await tester.tapAt(const Offset(5, 5));
        await tester.pumpAndSettle();
        expect(byKey('confirm-call'), findsNothing);
        expect(session.sent, isEmpty);

        await _tap(tester, button);
        expect(
          find.descendant(of: byKey('confirm-yes'), matching: find.text(yes)),
          findsOneWidget,
        );
        await _tap(tester, 'confirm-yes');
        expect(session.sent, [
          grand ? const GrandTichuDecision(true) : const CallTichu(),
        ]);
      });
    }
  });

  group('E05-REQ-32 the moment of a call', () {
    testWidgets('the word and the name show for 1.5 s, one call after the '
        'other, and block no tap', (tester) async {
      final session = await pumpMatch(tester, seatView(hand: _hand, turn: 0));
      expect(byKey('call-moment'), findsNothing);
      session.publish(
        sessionView(
          seatView(
            hand: _hand,
            turn: 0,
            calls: _calls({1: TichuCall.tichu, 0: TichuCall.tichu}),
          ),
        ),
      );
      await tester.pump();
      expect(textOf(tester, 'call-moment'), 'Tichu');
      expect(textOf(tester, 'call-moment-seat'), 'called by you');
      expect(byKey('first-lead'), findsNothing);
      await tapHandCard(tester, '2j');
      expect(isRaised(tester, '2j'), isTrue);

      await tester.pump(Moments.duration);
      expect(textOf(tester, 'call-moment-seat'), 'called by Right');
      await tester.pump(Moments.duration);
      expect(byKey('call-moment'), findsNothing);
      expect(textOf(tester, 'seat-1-call'), 'Tichu');
      expect(byKey('first-lead'), findsOneWidget);
    });

    testWidgets('a Grand Tichu of another seat waits for the answer of the '
        'player; a resumed match shows no old call', (tester) async {
      SeatView deal({required bool decided}) => seatView(
        phase: Phase.grandTichu,
        hand: '2j 5s 7p 9r Tj Qs Ap Dra',
        grandTichuDecided: [decided, true, true, false],
        calls: _calls({2: TichuCall.grandTichu}),
      );
      final session = await pumpMatch(
        tester,
        seatView(
          phase: Phase.grandTichu,
          hand: '2j 5s 7p 9r Tj Qs Ap Dra',
          grandTichuDecided: [false, true, false, false],
        ),
      );
      session.publish(sessionView(deal(decided: false)));
      await tester.pump();
      expect(byKey('call-moment'), findsNothing);
      session.publish(sessionView(deal(decided: true)));
      await tester.pump();
      expect(textOf(tester, 'call-moment'), 'Grand Tichu');
      expect(textOf(tester, 'call-moment-seat'), 'called by Partner');

      await tester.tap(byKey('leave'));
      await tester.pumpAndSettle();
      await pumpMatch(tester, deal(decided: true));
      expect(byKey('call-moment'), findsNothing);
    });
  });

  group('E05-REQ-33 the moment of a bomb', () {
    for (final size in const [
      Size(568, 320),
      Size(640, 360),
      Size(800, 360),
      Size(915, 412),
    ]) {
      for (final (language, word) in [('en', 'Bomb'), ('de', 'Bombe')]) {
        testWidgets('"$word" shows for 1.5 s, closest to its player and on '
            'no card of the bomb, at ${size.width.toInt()}', (tester) async {
          await tester.runAsync(loadPhoneFont);
          tester.platformDispatcher.textScaleFactorTestValue = 2;
          addTearDown(tester.platformDispatcher.clearTextScaleFactorTestValue);
          for (var seat = 0; seat < seatCount; seat++) {
            final lead = trickPlay((seat + 1) % seatCount, 'As');
            for (final bomb in ['7j 7s 7p 7r', '3s 4s 5s 6s 7s 8s 9s Ts']) {
              SeatView view(List<TrickPlay> trick) => seatView(
                hand: '2j 3s',
                turn: (seat + 1) % seatCount,
                trick: trick,
              );
              final session = await pumpMatch(
                tester,
                view([lead]),
                size: size,
                locale: Locale(language),
              );
              session.publish(sessionView(view([lead, trickPlay(seat, bomb)])));
              await tester.pump();
              final reason = '$bomb of seat $seat';
              expect(textOf(tester, 'bomb-moment'), word);
              final rect = tester.getRect(byKey('bomb-moment'));
              expect(
                rect.deflate(4).overlaps(tester.getRect(byKey('trick-play-1'))),
                isFalse,
                reason: reason,
              );
              final screen = Offset.zero & size;
              expect(screen.expandToInclude(rect), screen, reason: reason);
              final distances = [
                _gap(rect, tester.getRect(byKey('hand'))),
                for (var other = 1; other < seatCount; other++)
                  _gap(rect, tester.getRect(byKey('seat-$other-name'))),
              ];
              expect(
                distances.reduce(math.min),
                distances[seat],
                reason: '$reason: $distances',
              );
              await tester.pump(Moments.duration);
              expect(byKey('bomb-moment'), findsNothing);
              await tester.tap(byKey('leave'));
              await tester.pumpAndSettle();
            }
          }
        });
      }
    }

    testWidgets('a bomb takes the place of a call; the other calls come '
        'after it', (tester) async {
      final session = await pumpMatch(tester, seatView(hand: _hand, turn: 1));
      final calls = _calls({1: TichuCall.tichu, 2: TichuCall.tichu});
      session.publish(
        sessionView(seatView(hand: _hand, turn: 1, calls: calls)),
      );
      await tester.pump();
      expect(textOf(tester, 'call-moment-seat'), 'called by Right');
      session.publish(
        sessionView(
          seatView(
            hand: _hand,
            turn: 2,
            calls: calls,
            trick: [trickPlay(1, '4j 4s 4p 4r')],
          ),
        ),
      );
      await tester.pump();
      expect(byKey('bomb-moment'), findsOneWidget);
      expect(byKey('call-moment'), findsNothing);
      await tester.pump(Moments.duration);
      expect(byKey('bomb-moment'), findsNothing);
      expect(textOf(tester, 'call-moment-seat'), 'called by Partner');
      await tester.pump(Moments.duration);
      expect(byKey('call-moment'), findsNothing);
    });

    testWidgets('the end of the trick ends the moment; a bomb that ends the '
        'round shows too', (tester) async {
      final session = await pumpMatch(
        tester,
        seatView(hand: '2j 3s', turn: 1, trick: [trickPlay(3, 'As')]),
      );
      final bomb = trickPlay(1, '7j 7s 7p 7r');
      session.publish(
        sessionView(
          seatView(hand: '2j 3s', turn: 2, trick: [trickPlay(3, 'As'), bomb]),
        ),
      );
      await tester.pump();
      expect(byKey('bomb-moment'), findsOneWidget);
      session.publish(
        sessionView(
          seatView(
            hand: '2j 3s',
            turn: 1,
            tricks: [
              finishedTrick([trickPlay(3, 'As'), bomb]),
            ],
          ),
        ),
      );
      // The trick still lies on the table, and the word with it.
      await tester.pump();
      expect(byKey('bomb-moment'), findsOneWidget);
      await tester.pump(TrickOnTable.rest);
      expect(byKey('bomb-moment'), findsNothing);

      session.publish(
        sessionView(
          seatView(
            phase: Phase.roundEnd,
            tricks: [
              finishedTrick([trickPlay(3, 'As'), bomb]),
              finishedTrick([trickPlay(1, '9j 9s 9p 9r')]),
            ],
            cardCounts: [2, 0, 5, 0],
            finishOrder: [3, 1],
            result: const RoundResult(
              cardPoints: [0, 200],
              callPoints: [0, 0],
              doubleVictory: true,
            ),
          ),
        ),
      );
      // The last trick of the round gives the bomb its moment.
      await tester.pump();
      expect(byKey('result'), findsNothing);
      expect(byKey('bomb-moment'), findsOneWidget);
      await tester.pump(TrickOnTable.rest);
      await tester.pump(TrickOnTable.leave);
      expect(byKey('result'), findsOneWidget);
      expect(byKey('bomb-moment'), findsNothing);
    });
  });

  testWidgets('the first turn says who leads and why', (tester) async {
    final session = await pumpMatch(tester, seatView(hand: _hand, turn: 0));
    expect(textOf(tester, 'first-lead'), 'You hold the 1, so you lead');
    session.publish(sessionView(seatView(hand: _hand, turn: 3)));
    await tester.pump();
    expect(textOf(tester, 'first-lead'), 'Left holds the 1 and leads');
    session.publish(
      sessionView(seatView(hand: _hand, turn: 0, trick: [trickPlay(3, 'Mah')])),
    );
    await tester.pump();
    expect(byKey('first-lead'), findsNothing);
  });
}

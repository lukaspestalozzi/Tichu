import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart' hide Card;
import 'package:tichu_app/l10n/app_localizations.dart';
import 'package:tichu_app/match/match_screen.dart';
import 'package:tichu_app/match/trick_on_table.dart';
import 'package:tichu_app/match/trick_pile.dart';
import 'package:tichu_engine/tichu_engine.dart';

import 'support.dart';

/// The calls of the phone's vibration, from now on.
List<MethodCall> recordVibration(WidgetTester tester) {
  final calls = <MethodCall>[];
  tester.binding.defaultBinaryMessenger.setMockMethodCallHandler(
    SystemChannels.platform,
    (call) async {
      if (call.method == 'HapticFeedback.vibrate') calls.add(call);
      return null;
    },
  );
  return calls;
}

void main() {
  const hand = '2j 3s 9p';
  final king = trickPlay(1, 'Kp');
  final ace = trickPlay(2, 'As');

  Offset play(WidgetTester tester, int index) =>
      tester.getCenter(byKey('trick-play-$index'));

  final open = seatView(hand: hand, turn: 2, trick: [king]);
  final beaten = seatView(hand: hand, turn: 3, trick: [king, ace]);
  final finished = seatView(
    hand: hand,
    turn: 2,
    tricks: [
      finishedTrick([king, ace]),
    ],
  );
  final nextLead = seatView(
    hand: hand,
    turn: 3,
    trick: [trickPlay(2, '5s')],
    tricks: finished.tricks,
  );

  testWidgets('E05-REQ-35: a play moves from its seat to the middle, and the '
      'beaten play back to its player', (tester) async {
    final session = await pumpMatch(tester, open);
    final kingOnTop = play(tester, 0);
    session.publish(sessionView(beaten));
    await tester.pump();
    final partner = tester.getCenter(byKey('seat-2'));
    expect((play(tester, 1) - partner).distance, lessThan(30));
    expect(play(tester, 0), kingOnTop);
    await tester.pump(const Duration(milliseconds: 60));
    final onItsWay = play(tester, 1).dy;
    expect(onItsWay, greaterThan(partner.dy));
    await tester.pump(TrickPile.move);
    final atEnd = play(tester, 1);
    expect(atEnd.dy, greaterThan(onItsWay));
    // The King lies nearer to the seat on the right.
    expect(play(tester, 0).dx, greaterThan(kingOnTop.dx));
    await tester.pump(const Duration(seconds: 1));
    expect(play(tester, 1), atEnd);
  });

  testWidgets('E05-REQ-35: a trick that was there when the screen opened '
      'does not move', (tester) async {
    await tester.pumpWidget(
      MaterialApp(
        localizationsDelegates: AppLocalizations.localizationsDelegates,
        home: MatchScreen(
          session: FakeGameSession(sessionView(beaten)),
          onPlayAgain: (_) {},
        ),
      ),
    );
    await tester.pump();
    final places = [play(tester, 0), play(tester, 1)];
    await tester.pump(TrickPile.move);
    expect([play(tester, 0), play(tester, 1)], places);
  });

  testWidgets('E05-REQ-35: a play of the player comes out of the hand', (
    tester,
  ) async {
    final session = await pumpMatch(
      tester,
      seatView(hand: hand, turn: 0, trick: [trickPlay(3, '5s')]),
    );
    final card = tester.getRect(byKey('hand-9p'));
    session.publish(
      sessionView(
        seatView(
          hand: '2j 3s',
          turn: 1,
          trick: [trickPlay(3, '5s'), trickPlay(0, '9p')],
        ),
      ),
    );
    await tester.pump();
    expect(play(tester, 1).dy, greaterThan(card.top));
    await tester.pump(TrickPile.move);
    expect(play(tester, 1).dy, lessThan(card.top));
  });

  testWidgets('E05-REQ-36: a finished trick lies still for 1 s and goes to '
      'the seat that takes it', (tester) async {
    final session = await pumpMatch(tester, beaten);
    final place = play(tester, 1);
    session.publish(sessionView(finished));
    await tester.pump();
    await tester.pump(const Duration(milliseconds: 999));
    expect(play(tester, 1), place);
    expect(byKey('won-2'), findsNothing);
    await tester.pump(const Duration(milliseconds: 1));
    expect(byKey('trick-play-1'), findsNothing);
    expect(byKey('won-2'), findsNothing);
    await tester.pump(const Duration(milliseconds: 299));
    for (final index in [0, 1]) {
      expect(
        (tester.getCenter(byKey('leaving-play-$index')) -
                tester.getCenter(byKey('seat-2')))
            .distance,
        lessThan(30),
      );
    }
    await tester.pump(const Duration(milliseconds: 1));
    expect(find.byType(PilePlay), findsNothing);
    expect(byKey('won-2'), findsOneWidget);
  });

  testWidgets('E05-REQ-36: the next play ends the wait at once', (
    tester,
  ) async {
    final session = await pumpMatch(tester, beaten);
    session.publish(sessionView(finished));
    await tester.pump(const Duration(milliseconds: 200));
    session.publish(sessionView(nextLead));
    await tester.pump();
    expect(playAtSeat(tester, 2), ['5s']);
    expect(pilePlays(tester), hasLength(1));
    expect(byKey('leaving-play-1'), findsOneWidget);
    await tester.pump(TrickOnTable.leave);
    expect(byKey('leaving-play-1'), findsNothing);
    expect(playAtSeat(tester, 2), ['5s']);
  });

  testWidgets('E05-REQ-36: a led Dog sends the trick before it to its seat', (
    tester,
  ) async {
    final session = await pumpMatch(tester, beaten);
    session.publish(sessionView(finished));
    await tester.pump(const Duration(milliseconds: 200));
    session.publish(
      sessionView(
        seatView(
          hand: hand,
          turn: 0,
          tricks: [
            ...finished.tricks,
            finishedTrick([trickPlay(2, 'Dog')]),
          ],
        ),
      ),
    );
    await tester.pump();
    expect(playAtSeat(tester, 2), ['Dog']);
    expect(byKey('leaving-play-1'), findsOneWidget);
    await tester.pump(TrickOnTable.leave);
    expect(byKey('leaving-play-1'), findsNothing);
    expect(playAtSeat(tester, 2), ['Dog']);
  });

  testWidgets('E05-REQ-36: a Dragon trick goes to the seat that gets it', (
    tester,
  ) async {
    final plays = [king, trickPlay(2, 'Dra')];
    final session = await pumpMatch(
      tester,
      seatView(hand: hand, turn: 2, trick: plays),
    );
    session.publish(
      sessionView(
        seatView(
          hand: hand,
          turn: 2,
          tricks: [finishedTrick(plays, takenBy: 3)],
        ),
      ),
    );
    await tester.pump();
    await tester.pump(TrickOnTable.rest);
    await tester.pump(const Duration(milliseconds: 299));
    expect(
      (tester.getCenter(byKey('leaving-play-1')) -
              tester.getCenter(byKey('seat-3')))
          .distance,
      lessThan(40),
    );
  });

  testWidgets('E05-REQ-37: with less motion the cards change place at once', (
    tester,
  ) async {
    tester.platformDispatcher.accessibilityFeaturesTestValue =
        const FakeAccessibilityFeatures(disableAnimations: true);
    addTearDown(tester.platformDispatcher.clearAccessibilityFeaturesTestValue);
    final session = await pumpMatch(tester, open);
    session.publish(sessionView(beaten));
    await tester.pump();
    await tester.pump();
    final place = play(tester, 1);
    await tester.pump(const Duration(seconds: 1));
    expect(play(tester, 1), place);
    // The finished trick still lies there for 1 s, and then it is gone.
    session.publish(sessionView(finished));
    await tester.pump();
    await tester.pump(const Duration(milliseconds: 999));
    expect(play(tester, 1), place);
    await tester.pump(const Duration(milliseconds: 1));
    expect(find.byType(PilePlay), findsNothing);
    expect(byKey('won-2'), findsOneWidget);
  });

  testWidgets('E05-REQ-38: the phone vibrates one time when the turn comes '
      'to the player', (tester) async {
    final calls = recordVibration(tester);
    // The first new view after the start is the turn of the player.
    final session = await pumpMatch(tester, beaten);
    expect(calls, isEmpty);
    final own = seatView(hand: hand, turn: 0, trick: [king, ace], passes: [3]);
    session.publish(sessionView(own));
    await tester.pump();
    expect(calls, hasLength(1));
    // A new view in the same turn is no new turn, nor is the turn of
    // another seat.
    session.publish(sessionView(own));
    await tester.pump();
    session.publish(sessionView(finished));
    await tester.pump();
    expect(calls, hasLength(1));
    session.publish(
      sessionView(
        seatView(
          hand: hand,
          turn: 0,
          trick: nextLead.trick,
          tricks: finished.tricks,
          passes: [3],
        ),
      ),
    );
    await tester.pump();
    expect(calls, hasLength(2));
  });

  testWidgets('a new round clears the table at once', (tester) async {
    final session = await pumpMatch(tester, beaten);
    session.publish(sessionView(finished));
    await tester.pump();
    session.publish(
      sessionView(seatView(phase: Phase.grandTichu, hand: hand, roundIndex: 1)),
    );
    await tester.pump();
    expect(find.byType(PilePlay), findsNothing);
    await tester.pump(TrickOnTable.rest);
    expect(tester.takeException(), isNull);
  });
}

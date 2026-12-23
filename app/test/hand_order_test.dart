import 'dart:ui' show SemanticsAction;

import 'package:flutter_test/flutter_test.dart';
import 'package:tichu_engine/tichu_engine.dart';

import 'support.dart';

void main() {
  /// Draws [card] to the place of [target] and lets it go.
  Future<void> draw(WidgetTester tester, String card, String target) async {
    final way =
        tester.getCenter(byKey('hand-$target')) -
        tester.getCenter(byKey('hand-$card'));
    await tester.timedDrag(
      byKey('hand-$card'),
      Offset(way.dx, 0),
      const Duration(milliseconds: 300),
    );
    await tester.pumpAndSettle();
  }

  double leftOf(WidgetTester tester, String card) =>
      tester.getRect(byKey('hand-$card')).left;

  testWidgets('E05-REQ-45: a card that the player draws along the hand stays '
      'at its new place while the hand gets smaller, and a tap still selects '
      'it', (tester) async {
    final session = await pumpMatch(
      tester,
      seatView(hand: '2j 5s 9j 9s Kp Ap', turn: 0),
    );
    final places = [for (final card in handCards(tester)) leftOf(tester, card)];
    await draw(tester, 'Kp', '5s');
    expect(handCards(tester), ['2j', 'Kp', '5s', '9j', '9s', 'Ap']);
    // The row has no gap, and moving a card selects nothing.
    expect([
      for (final card in handCards(tester)) leftOf(tester, card),
    ], places);
    expect(session.sent, isEmpty);
    await draw(tester, '2j', 'Ap');
    expect(handCards(tester), ['Kp', '5s', '9j', '9s', 'Ap', '2j']);

    // A play takes 2 cards out of the middle.
    session.publish(sessionView(seatView(hand: '2j 5s Kp Ap', turn: 1)));
    await tester.pumpAndSettle();
    expect(handCards(tester), ['Kp', '5s', 'Ap', '2j']);
    final top = tester.getRect(byKey('hand-Kp')).top;
    await tapHandCard(tester, 'Kp');
    await tester.pump();
    expect(tester.getRect(byKey('hand-Kp')).top, lessThan(top));

    // The next round starts with a sorted hand.
    session.publish(
      sessionView(seatView(hand: '3j 4s Kp Ap', turn: 1, roundIndex: 1)),
    );
    await tester.pumpAndSettle();
    expect(handCards(tester), ['3j', '4s', 'Kp', 'Ap']);
  });

  testWidgets('E05-REQ-45: while the card is under the finger it lies on the '
      'others, and they make room', (tester) async {
    await pumpMatch(tester, seatView(hand: '2j 5s 9j Kp', turn: 0));
    final from = leftOf(tester, '2j');
    final other = leftOf(tester, '5s');
    final finger = await tester.startGesture(
      tester.getCenter(byKey('hand-2j')),
    );
    await finger.moveBy(const Offset(40, 0));
    await tester.pump();
    await tester.pump(const Duration(milliseconds: 200));
    expect(leftOf(tester, '2j'), closeTo(from + 40, 0.01));
    expect(leftOf(tester, '5s'), closeTo(from, 0.01));
    // It goes no farther than the end of the row, and it is under the
    // finger again when the finger comes back.
    await finger.moveBy(const Offset(2000, 0));
    await tester.pump();
    expect(
      tester.getRect(byKey('hand-2j')).right,
      lessThanOrEqualTo(tester.getRect(byKey('hand')).right),
    );
    expect(handCards(tester).last, '2j');
    await finger.moveBy(const Offset(-2000, 0));
    await tester.pump(const Duration(milliseconds: 200));
    await tester.pump(const Duration(milliseconds: 200));
    expect(leftOf(tester, '2j'), closeTo(from + 40, 0.01));
    await finger.up();
    await tester.pumpAndSettle();
    expect(handCards(tester), ['5s', '2j', '9j', 'Kp']);
    expect(leftOf(tester, '2j'), closeTo(other, 0.01));
  });

  testWidgets('E05-REQ-45: a card that comes from the exchange or from the '
      'second part of the deal goes behind the next weaker card, and it '
      'stays there when that card is played', (tester) async {
    final session = await pumpMatch(
      tester,
      seatView(phase: Phase.grandTichu, hand: '2j 5s 9j Kp'),
    );
    await draw(tester, 'Kp', '2j');
    expect(handCards(tester), ['Kp', '2j', '5s', '9j']);
    session.publish(sessionView(seatView(hand: '2j 5s 7s 9j Kp Ap', turn: 1)));
    await tester.pumpAndSettle();
    // The 7 behind the 5, and the ace behind the king.
    expect(handCards(tester), ['Kp', 'Ap', '2j', '5s', '7s', '9j']);
    session.publish(sessionView(seatView(hand: '2j 7s 9j Ap', turn: 1)));
    await tester.pumpAndSettle();
    expect(handCards(tester), ['Ap', '2j', '7s', '9j']);
  });

  testWidgets('E05-REQ-45: the row works on when the card under the finger '
      'leaves the hand', (tester) async {
    final session = await pumpMatch(
      tester,
      seatView(hand: '2j 5s 9j Kp', turn: 0),
    );
    final finger = await tester.startGesture(
      tester.getCenter(byKey('hand-2j')),
    );
    await finger.moveBy(const Offset(40, 0));
    await tester.pump();
    session.publish(sessionView(seatView(hand: '5s 9j Kp', turn: 1)));
    await tester.pumpAndSettle();
    await finger.up();
    await draw(tester, 'Kp', '5s');
    expect(handCards(tester), ['Kp', '5s', '9j']);
  });

  testWidgets('E05-REQ-45: the card stays under the finger when the turn '
      'comes to the player', (tester) async {
    final session = await pumpMatch(
      tester,
      seatView(hand: '2j 5s Kp', turn: 3),
    );
    final from = leftOf(tester, '2j');
    final finger = await tester.startGesture(
      tester.getCenter(byKey('hand-2j')),
    );
    await finger.moveBy(const Offset(40, 0));
    // "Pass" and "Play" come on the screen.
    session.publish(
      sessionView(
        seatView(hand: '2j 5s Kp', turn: 0, trick: [trickPlay(3, '4j')]),
      ),
    );
    await tester.pump();
    await finger.moveBy(const Offset(60, 0));
    await tester.pump();
    expect(leftOf(tester, '2j'), closeTo(from + 100, 0.01));
    await finger.up();
    await tester.pumpAndSettle();
    expect(handCards(tester), ['5s', 'Kp', '2j']);
  });

  testWidgets('E05-REQ-45: a second finger moves no card, also after the '
      'first one is gone', (tester) async {
    await pumpMatch(tester, seatView(hand: '2j 5s 9j Kp', turn: 0));
    final first = await tester.startGesture(
      tester.getCenter(byKey('hand-2j')),
      pointer: 1,
    );
    final second = await tester.startGesture(
      tester.getCenter(byKey('hand-Kp')),
      pointer: 2,
    );
    await first.moveBy(const Offset(20, 0));
    await tester.pump();
    final place = leftOf(tester, 'Kp');
    await second.moveBy(const Offset(-60, 0));
    await first.up();
    await second.moveBy(const Offset(-60, 0));
    await tester.pump();
    expect(leftOf(tester, 'Kp'), place);
    await second.up();
    await tester.pumpAndSettle();
    expect(handCards(tester), ['2j', '5s', '9j', 'Kp']);
  });

  testWidgets('E05-REQ-45: a move in the exchange keeps the gap of a chosen '
      'card; a screen reader hears no scroll action', (tester) async {
    final handle = tester.ensureSemantics();
    await pumpMatch(
      tester,
      seatView(phase: Phase.exchange, hand: '2j 5s 9j Kp Ap'),
    );
    await tapHandCard(tester, '5s');
    await tester.pumpAndSettle();
    await draw(tester, 'Ap', '2j');
    expect(handCards(tester), ['Ap', '2j', '9j', 'Kp']);
    final step = leftOf(tester, '2j') - leftOf(tester, 'Ap');
    expect(
      leftOf(tester, '9j') - leftOf(tester, '2j'),
      closeTo(2 * step, 0.01),
    );
    final data = tester.getSemantics(byKey('hand-Ap')).getSemanticsData();
    expect(data.hasAction(SemanticsAction.tap), isTrue);
    expect(data.hasAction(SemanticsAction.scrollLeft), isFalse);
    expect(data.hasAction(SemanticsAction.scrollRight), isFalse);
    handle.dispose();
  });
}

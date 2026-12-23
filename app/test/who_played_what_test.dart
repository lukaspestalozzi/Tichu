import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart' hide Card;
import 'package:tichu_app/match/card_face.dart';
import 'package:tichu_app/match/match_controller.dart';
import 'package:tichu_app/match/match_screen.dart';
import 'package:tichu_app/match/memory_helper.dart';
import 'package:tichu_engine/tichu_engine.dart';

import 'support.dart';

/// The cards of the hand that the player has selected.
/// Matches a rectangle that holds [point].
Matcher rectContains(Offset point) => predicate<Rect>(
  (rect) => rect.contains(point),
  'a rectangle that holds $point',
);

List<String> raisedCards(WidgetTester tester) => [
  for (final card in handCards(tester))
    if (isRaised(tester, card)) card,
];

/// The cards in the widget with [key], in the text form of the engine.
List<String> cardsIn(WidgetTester tester, String key) => [
  for (final face in tester.widgetList<CardFace>(
    find.descendant(of: byKey(key), matching: find.byType(CardFace)),
  ))
    '${face.card}',
];

/// Opens the memory helper.
Future<void> openHelper(WidgetTester tester) async {
  await tester.tap(byKey('tricks-button'));
  await tester.pumpAndSettle();
  expect(byKey('tricks-panel'), findsOneWidget);
}

/// The cards of the overview with [status].
Set<String> overviewCards(WidgetTester tester, OverviewStatus status) => {
  for (final card in fullDeck())
    if (overviewStatus(tester, '$card') == status) '$card',
};

void main() {
  group('E01-REQ-42 plays at the seats', () {
    // Seat 1 leads the 5, seat 2 plays the 7, seat 3 the 9, the player
    // passes, seat 1 plays the Jack and seat 2 passes. Seat 3 is at turn.
    SeatView openTrick() => seatView(
      hand: '2j 9j Kp',
      turn: 3,
      trick: [
        trickPlay(1, '5s'),
        trickPlay(2, '7p'),
        trickPlay(3, '9s'),
        trickPlay(1, 'Js'),
      ],
      passes: [2],
      cardCounts: [3, 12, 13, 13],
    );

    testWidgets('the last play of each seat lies in front of that seat, the '
        'highest play is marked, and "passed" shows at the seat that '
        'passed', (tester) async {
      await pumpMatch(tester, openTrick());

      // Seat 1 played twice: only its last play shows, as the top play.
      expect(playAtSeat(tester, 1), ['Js']);
      expect(isTopPlay(tester, 1), isTrue);
      expect(isFadedPlay(tester, 1), isFalse);
      // The play of seat 3 lies under the top play: faded, with no mark.
      expect(playAtSeat(tester, 3), ['9s']);
      expect(isTopPlay(tester, 3), isFalse);
      expect(isFadedPlay(tester, 3), isTrue);
      // One play has the mark, and no other.
      expect(byKey('top-play'), findsOneWidget);
      // Seat 2 passed since its play: "passed" on its 7, which stays.
      expect(playAtSeat(tester, 2), ['7p']);
      expect(isFadedPlay(tester, 2), isTrue);
      expect(textOf(tester, 'passed-seat-2'), 'passed');
      // The pass of the player was before the top play: it is over.
      expect(playAtSeat(tester, 0), isNull);
      expect(byKey('passed-seat-0'), findsNothing);
      expect(byKey('passed-seat-1'), findsNothing);
      expect(byKey('passed-seat-3'), findsNothing);

      // The cards of the trick that show are these 3 and no other: the 5
      // of seat 1 lies under its Jack.
      final hand = handCards(tester).toSet();
      final faces = tester.widgetList<CardFace>(find.byType(CardFace));
      expect({for (final face in faces) '${face.card}'}.difference(hand), {
        'Js',
        '9s',
        '7p',
      });

      // Each one lies at its own seat: seat 3 on the left, seat 2 at the
      // top and seat 1 on the right.
      expect(nearestSeat(tester, 'play-seat-3'), 3);
      expect(nearestSeat(tester, 'passed-seat-2'), 2);
      expect(nearestSeat(tester, 'play-seat-1'), 1);
      final left = tester.getRect(byKey('play-seat-3'));
      final top = tester.getRect(byKey('passed-seat-2'));
      final right = tester.getRect(byKey('play-seat-1'));
      expect(
        left.left,
        greaterThanOrEqualTo(tester.getRect(byKey('seat-3')).right),
      );
      expect(
        top.top,
        greaterThanOrEqualTo(tester.getRect(byKey('seat-2')).bottom),
      );
      expect(
        right.right,
        lessThanOrEqualTo(tester.getRect(byKey('seat-1')).left),
      );
      expect(left.right, lessThan(top.left));
      expect(top.right, lessThan(right.left));
      // All of it is above the hand of the player.
      final hands = tester.getRect(byKey('hand'));
      for (final rect in [left, top, right]) {
        expect(rect.bottom, lessThanOrEqualTo(hands.top));
      }
      expect(tester.takeException(), isNull);
    });

    testWidgets('the cards of a seat stay in front of it for the whole '
        'trick: a seat that passes keeps its last play, with "passed" on '
        'it only until the next play', (tester) async {
      // Seat 1 leads the 5, seat 2 plays the 7, seat 3 the 9. The player
      // and seat 1 pass.
      final plays = [
        trickPlay(1, '5s'),
        trickPlay(2, '7p'),
        trickPlay(3, '9s'),
      ];
      final session = await pumpMatch(
        tester,
        seatView(
          hand: '2j 9j Kp',
          turn: 2,
          trick: plays,
          passes: [0, 1],
          cardCounts: [3, 13, 13, 13],
        ),
      );
      expect(cardsIn(tester, 'play-seat-1'), ['5s']);
      expect(textOf(tester, 'passed-seat-1'), 'passed');
      expect(
        tester.getRect(byKey('play-seat-1')),
        rectContains(tester.getCenter(byKey('passed-seat-1'))),
      );
      // The player has no play in this trick: only the word.
      expect(byKey('play-seat-0'), findsNothing);
      expect(textOf(tester, 'passed-seat-0'), 'passed');

      // Seat 2 plays the Jack: every seat may play again. The 5 of seat 1
      // still lies in front of it.
      session.publish(
        sessionView(
          seatView(
            hand: '2j 9j Kp',
            turn: 3,
            trick: [...plays, trickPlay(2, 'Js')],
            cardCounts: [3, 13, 12, 13],
          ),
        ),
      );
      await tester.pump();
      expect(cardsIn(tester, 'play-seat-1'), ['5s']);
      expect(byKey('passed-seat-1'), findsNothing);
      expect(byKey('passed-seat-0'), findsNothing);
      expect(cardsIn(tester, 'play-seat-2'), ['Js']);
    });

    testWidgets('the play of the player lies above the hand, at the panel '
        'of the player', (tester) async {
      final session = await pumpMatch(
        tester,
        seatView(
          hand: '2j 3s Kp',
          turn: 1,
          trick: [trickPlay(3, '5s 5j'), trickPlay(0, '9j 9s')],
          cardCounts: [3, 14, 14, 12],
        ),
      );
      expect(playAtSeat(tester, 0), ['9j', '9s']);
      expect(isTopPlay(tester, 0), isTrue);
      expect(isFadedPlay(tester, 3), isTrue);
      expect(nearestSeat(tester, 'play-seat-0'), 0);
      expect(nearestSeat(tester, 'play-seat-3'), 3);
      final own = tester.getRect(byKey('play-seat-0'));
      expect(own.bottom, lessThanOrEqualTo(tester.getRect(byKey('hand')).top));
      expect(
        own.left,
        greaterThanOrEqualTo(tester.getRect(byKey('seat-0')).right),
      );
      // The buttons keep their place beside the play.
      expect(own.right, lessThanOrEqualTo(tester.getRect(byKey('pass')).left));
      expect(byKey('play').hitTestable(), findsOneWidget);

      // Seat 1 plays higher: the play of the player fades, the mark moves.
      session.publish(
        sessionView(
          seatView(
            hand: '2j 3s Kp',
            turn: 2,
            trick: [
              trickPlay(3, '5s 5j'),
              trickPlay(0, '9j 9s'),
              trickPlay(1, 'Qj Qs'),
            ],
            cardCounts: [3, 12, 14, 12],
          ),
        ),
      );
      await tester.pump();
      expect(isTopPlay(tester, 0), isFalse);
      expect(isFadedPlay(tester, 0), isTrue);
      expect(isTopPlay(tester, 1), isTrue);
      expect(byKey('top-play'), findsOneWidget);

      // The player passes: "passed" on the pair, which stays.
      session.publish(
        sessionView(
          seatView(
            hand: '2j 3s Kp',
            turn: 3,
            trick: [
              trickPlay(3, '5s 5j'),
              trickPlay(0, '9j 9s'),
              trickPlay(1, 'Qj Qs'),
            ],
            passes: [2, 0],
            cardCounts: [3, 12, 14, 12],
          ),
        ),
      );
      await tester.pump();
      expect(playAtSeat(tester, 0), ['9j', '9s']);
      expect(textOf(tester, 'passed-seat-0'), 'passed');
      expect(textOf(tester, 'passed-seat-2'), 'passed');
      expect(nearestSeat(tester, 'passed-seat-0'), 0);
      expect(
        tester.getRect(byKey('passed-seat-0')).bottom,
        lessThanOrEqualTo(tester.getRect(byKey('hand')).top),
      );
      expect(tester.takeException(), isNull);
    });

    testWidgets('a Dragon trick that waits for its gift still lies at the '
        'seats; a finished trick clears the table', (tester) async {
      final session = await pumpMatch(
        tester,
        seatView(
          phase: Phase.dragonGift,
          hand: '2j 3s Kp',
          turn: 2,
          trick: [trickPlay(1, 'As'), trickPlay(2, 'Dra')],
          passes: [3, 0, 1],
          cardCounts: [3, 13, 13, 14],
        ),
        locale: const Locale('de'),
      );
      expect(playAtSeat(tester, 2), ['Dra']);
      expect(isTopPlay(tester, 2), isTrue);
      expect(nearestSeat(tester, 'play-seat-2'), 2);
      for (final seat in [3, 0, 1]) {
        expect(textOf(tester, 'passed-seat-$seat'), 'gepasst');
      }

      session.publish(
        sessionView(
          seatView(
            hand: '2j 3s Kp',
            turn: 2,
            tricks: [
              finishedTrick([
                trickPlay(1, 'As'),
                trickPlay(2, 'Dra'),
              ], takenBy: 1),
            ],
            cardCounts: [3, 13, 13, 14],
          ),
        ),
      );
      await tester.pump();
      for (var seat = 0; seat < seatCount; seat++) {
        expect(playAtSeat(tester, seat), isNull);
        expect(byKey('passed-seat-$seat'), findsNothing);
      }
      expect(byKey('top-play'), findsNothing);
      expect(textOf(tester, 'after-trick'), 'Drachenstich: Partner → Rechts');
    });

    testWidgets('the cards of a play show in full: a full house and a '
        'straight with the Phoenix', (tester) async {
      await pumpMatch(
        tester,
        seatView(
          hand: '2j 3s',
          turn: 0,
          trick: [
            trickPlay(1, '5s 5p 5r 9s 9p'),
            trickPlay(2, '6j 6s 6p Tj Ts'),
            trickPlay(3, '4j 5j 6r 7j 8j Phx'),
          ],
          cardCounts: [2, 9, 9, 8],
        ),
      );
      expect(playAtSeat(tester, 1), ['5s', '5p', '5r', '9s', '9p']);
      expect(playAtSeat(tester, 2), ['6j', '6s', '6p', 'Tj', 'Ts']);
      // The Phoenix as the 9, at the upper end.
      expect(playAtSeat(tester, 3), ['4j', '5j', '6r', '7j', '8j', 'Phx']);
      expect(isTopPlay(tester, 3), isTrue);
      for (final seat in [1, 2, 3]) {
        expect(nearestSeat(tester, 'play-seat-$seat'), seat);
      }
      expect(tester.takeException(), isNull);
    });

    testWidgets('the cards of a play lie in the order of the table: the Mah '
        'Jong as the 1, the Phoenix at the rank that it stands for', (
      tester,
    ) async {
      await pumpMatch(
        tester,
        seatView(
          hand: '2j 3s',
          turn: 0,
          trick: [
            // The Phoenix as the 4, between the 3 and the 5.
            trickPlay(1, 'Mah 2s 3p 5r 6s Phx'),
            // The lower reading: the Phoenix as the 6 under the 7.
            trickPlay(2, '7j 8s 9p Tj Js Phx', phoenixAs: 6),
            // A full house with the Phoenix in the pair of Kings.
            trickPlay(3, 'Qj Qs Qp Kr Phx'),
          ],
          cardCounts: [2, 8, 8, 9],
          tricks: [
            finishedTrick([
              trickPlay(0, '4j 4s'),
              trickPlay(1, '9j Phx'),
              trickPlay(2, 'Mah 2j 3s 4p 5r'),
            ]),
          ],
        ),
      );
      expect(playAtSeat(tester, 1), ['Mah', '2s', '3p', 'Phx', '5r', '6s']);
      expect(playAtSeat(tester, 2), ['Phx', '7j', '8s', '9p', 'Tj', 'Js']);
      expect(playAtSeat(tester, 3), ['Qj', 'Qs', 'Qp', 'Kr', 'Phx']);
      // The same order in the memory helper.
      await openHelper(tester);
      expect(cardsIn(tester, 'trick-row-1-play-2'), ['9j', 'Phx']);
      expect(cardsIn(tester, 'trick-row-1-play-3'), [
        'Mah',
        '2j',
        '3s',
        '4p',
        '5r',
      ]);
      expect(tester.takeException(), isNull);
    });

    testWidgets('a 10 under the next card of a tight play keeps both of its '
        'digits in view', (tester) async {
      await tester.runAsync(loadPhoneFont);
      await pumpMatch(
        tester,
        seatView(
          hand: '2j 3s',
          turn: 0,
          trick: [trickPlay(3, 'Mah 2j 3s 4p 5r 6j 7s 8p 9r Tj Js Qp Kr Aj')],
          cardCounts: [2, 9, 9, 0],
          finishOrder: [3],
        ),
        size: const Size(568, 320),
      );
      final play = byKey('play-seat-3');
      Finder faceOf(String rank) => find.descendant(
        of: play,
        matching: find.widgetWithText(CardFace, rank),
      );
      final ten = find.descendant(of: faceOf('10'), matching: find.text('10'));
      final jack = tester.getRect(faceOf('J'));
      expect(tester.getRect(faceOf('10')).right, greaterThan(jack.left));
      expect(tester.getRect(ten).right, lessThanOrEqualTo(jack.left));
      // The last card of the play has nothing on it: its rank is not
      // shrunk.
      final ace = find.descendant(of: faceOf('A'), matching: find.text('A'));
      expect(
        tester.getRect(ace).height,
        greaterThan(tester.getRect(ten).height),
      );
      expect(tester.takeException(), isNull);
    });
  });

  group('E01-REQ-43 memory helper', () {
    // 2 finished tricks: a Dragon trick that seat 1 gave to the player,
    // and a trick of seat 3. Seat 2 has led the next trick.
    final tricks = [
      finishedTrick([
        trickPlay(3, '5s 5j'),
        trickPlay(0, '9j 9s'),
        trickPlay(1, 'Dra'),
      ], takenBy: 0),
      finishedTrick([trickPlay(2, 'Dog')]),
      finishedTrick([
        trickPlay(0, '4j'),
        trickPlay(1, '8p'),
        trickPlay(3, 'Ar'),
      ]),
    ];
    SeatView withTricks({int count = 3}) => seatView(
      hand: '2j 3s Kp Phx',
      turn: 3,
      trick: [trickPlay(2, 'Qj Qs')],
      tricks: tricks.sublist(0, count),
      cardCounts: [4, 12, 11, 11],
    );

    testWidgets('the button names the number of finished tricks and opens '
        'the tricks of the round in order, each play with its seat and '
        'cards and the seat that took the trick', (tester) async {
      await pumpMatch(tester, withTricks(count: 2));
      expect(tricksButtonText(tester), 'Tricks: 2');
      expect(byKey('tricks-panel'), findsNothing);
      await openHelper(tester);
      expect(find.text('Memory helper'), findsOneWidget);

      // Both tricks, the older one first.
      expect(byKey('trick-row-1'), findsOneWidget);
      expect(byKey('trick-row-2'), findsOneWidget);
      expect(byKey('trick-row-3'), findsNothing);
      expect(byKey('tricks-empty'), findsNothing);
      expect(
        tester.getRect(byKey('trick-row-1')).bottom,
        lessThanOrEqualTo(tester.getRect(byKey('trick-row-2')).top),
      );
      expect(
        find.descendant(
          of: byKey('trick-row-1'),
          matching: find.text('Trick 1'),
        ),
        findsOneWidget,
      );
      expect(
        find.descendant(
          of: byKey('trick-row-2'),
          matching: find.text('Trick 2'),
        ),
        findsOneWidget,
      );

      // Trick 1: 3 plays in order, each with its seat and its cards.
      String seatOf(String key) => tester
          .widget<Text>(
            find.descendant(of: byKey(key), matching: find.byType(Text)).first,
          )
          .data!;
      expect(seatOf('trick-row-1-play-1'), 'Left');
      expect(cardsIn(tester, 'trick-row-1-play-1'), ['5j', '5s']);
      expect(seatOf('trick-row-1-play-2'), 'You');
      expect(cardsIn(tester, 'trick-row-1-play-2'), ['9j', '9s']);
      expect(seatOf('trick-row-1-play-3'), 'Right');
      expect(cardsIn(tester, 'trick-row-1-play-3'), ['Dra']);
      expect(byKey('trick-row-1-play-4'), findsNothing);
      expect(
        tester.getRect(byKey('trick-row-1-play-1')).left,
        lessThan(tester.getRect(byKey('trick-row-1-play-2')).left),
      );
      // The Dragon trick went to the player, not to its winner.
      expect(textOf(tester, 'trick-row-1-taken'), 'taken by: You');

      // Trick 2: the led Dog.
      expect(seatOf('trick-row-2-play-1'), 'Partner');
      expect(cardsIn(tester, 'trick-row-2-play-1'), ['Dog']);
      expect(byKey('trick-row-2-play-2'), findsNothing);
      expect(textOf(tester, 'trick-row-2-taken'), 'taken by: Partner');
      expect(tester.takeException(), isNull);
    });

    testWidgets('all 56 cards in a fixed order: a card of a finished trick '
        'or of the open trick is marked as played, a card of the own hand '
        'has its own mark, any other card is plain', (tester) async {
      await pumpMatch(tester, withTricks(count: 2));
      await openHelper(tester);

      for (final card in fullDeck()) {
        expect(byKey('overview-$card'), findsOneWidget, reason: '$card');
      }
      // In the finished tricks: 5s 5j 9j 9s Dra Dog. In the open trick: Qj
      // Qs.
      expect(overviewCards(tester, OverviewStatus.played), {
        '5s',
        '5j',
        '9j',
        '9s',
        'Dra',
        'Dog',
        'Qj',
        'Qs',
      });
      expect(overviewCards(tester, OverviewStatus.own), {
        '2j',
        '3s',
        'Kp',
        'Phx',
      });
      expect(overviewCards(tester, OverviewStatus.plain), hasLength(56 - 12));
      // A card that nobody has shown: the Ace of seat 3 is still in a
      // hand.
      expect(overviewStatus(tester, 'Ar'), OverviewStatus.plain);
      expect(overviewStatus(tester, 'Mah'), OverviewStatus.plain);

      // The order is fixed: one row for each suit, from 2 to Ace, and a row
      // with the 4 special cards.
      Rect at(String card) => tester.getRect(byKey('overview-$card'));
      for (final suit in ['j', 's', 'p', 'r']) {
        const ranks = '23456789TJQKA';
        for (var i = 1; i < ranks.length; i++) {
          final before = at('${ranks[i - 1]}$suit');
          final card = at('${ranks[i]}$suit');
          expect(card.top, before.top, reason: '${ranks[i]}$suit');
          expect(card.left, greaterThanOrEqualTo(before.right));
        }
      }
      expect(at('2j').bottom, lessThanOrEqualTo(at('2s').top));
      expect(at('2s').bottom, lessThanOrEqualTo(at('2p').top));
      expect(at('2p').bottom, lessThanOrEqualTo(at('2r').top));
      expect(at('2r').bottom, lessThanOrEqualTo(at('Mah').top));
      expect(at('2j').left, at('2r').left);
      expect(at('Mah').top, at('Dra').top);
      expect(at('Mah').right, lessThanOrEqualTo(at('Dog').left));
      expect(at('Dog').right, lessThanOrEqualTo(at('Phx').left));
      expect(at('Phx').right, lessThanOrEqualTo(at('Dra').left));

      // A screen reader hears the mark too.
      final handle = tester.ensureSemantics();
      expect(find.bySemanticsLabel('Dragon, played'), findsOneWidget);
      expect(find.bySemanticsLabel('Pagoda K, in your hand'), findsOneWidget);
      expect(find.bySemanticsLabel('Star A'), findsOneWidget);
      handle.dispose();
    });

    testWidgets('with no finished trick the helper says so, and the cards '
        'of the open trick are marked', (tester) async {
      await pumpMatch(tester, withTricks(count: 0));
      expect(tricksButtonText(tester), 'Tricks: 0');
      await openHelper(tester);
      expect(
        textOf(tester, 'tricks-empty'),
        'No trick is finished in this round yet.',
      );
      expect(byKey('trick-row-1'), findsNothing);
      expect(overviewCards(tester, OverviewStatus.played), {'Qj', 'Qs'});
      expect(overviewCards(tester, OverviewStatus.own), hasLength(4));
    });

    testWidgets('before the first card of a round no card is marked as '
        'played, and the helper opens in every phase', (tester) async {
      await pumpMatch(
        tester,
        seatView(
          phase: Phase.exchange,
          hand: 'Dog Mah 2j 3s 5s 7p 9r Tj Ts Qs Kp Ap Phx Dra',
        ),
      );
      await openHelper(tester);
      expect(byKey('tricks-empty'), findsOneWidget);
      expect(overviewCards(tester, OverviewStatus.played), isEmpty);
      expect(overviewCards(tester, OverviewStatus.own), hasLength(14));
      expect(overviewCards(tester, OverviewStatus.plain), hasLength(42));
    });

    testWidgets('the player closes the helper and is back at the table; '
        'the helper follows the match while it is open', (tester) async {
      final session = await pumpMatch(tester, withTricks(count: 2));
      await openHelper(tester);
      expect(byKey('trick-row-3'), findsNothing);
      expect(overviewStatus(tester, 'Ar'), OverviewStatus.plain);

      // A trick ends while the helper is open.
      session.publish(
        sessionView(
          seatView(
            hand: '2j 3s Kp Phx',
            turn: 3,
            tricks: tricks,
            cardCounts: [3, 11, 11, 10],
          ),
        ),
      );
      await tester.pump();
      expect(byKey('trick-row-3'), findsOneWidget);
      expect(textOf(tester, 'trick-row-3-taken'), 'taken by: Left');
      expect(overviewStatus(tester, 'Ar'), OverviewStatus.played);
      expect(overviewStatus(tester, '4j'), OverviewStatus.played);
      // The open trick is over: its Queens are not in a finished trick of
      // this hand-made view any more.
      expect(overviewStatus(tester, 'Qj'), OverviewStatus.plain);

      await tester.tap(byKey('tricks-close'));
      await tester.pumpAndSettle();
      expect(byKey('tricks-panel'), findsNothing);
      expect(find.byType(MatchScreen), findsOneWidget);
      expect(handCards(tester), ['2j', '3s', 'Kp', 'Phx']);
      expect(tricksButtonText(tester), 'Tricks: 3');
      expect(session.sent, isEmpty);
      expect(session.disposed, isFalse);

      // The back button of the phone closes the helper, not the match.
      await openHelper(tester);
      await tester.binding.handlePopRoute();
      await tester.pumpAndSettle();
      expect(byKey('tricks-panel'), findsNothing);
      expect(find.byType(MatchScreen), findsOneWidget);
      expect(session.disposed, isFalse);
    });

    testWidgets('a trick that ends while the helper is open comes into '
        'sight, also when the list is longer than the helper', (tester) async {
      // 9 tricks of one play each do not fit a small phone.
      const singles = ['2j', '3j', '4j', '5j', '6j', '7j', '8j', '9j', 'Tj'];
      List<FinishedTrick> many(int count) => [
        for (var i = 0; i < count; i++)
          finishedTrick([trickPlay(i % 4, singles[i])]),
      ];
      SeatView round(int count) => seatView(
        hand: 'Kp Phx',
        turn: 3,
        tricks: many(count),
        cardCounts: [2, 10, 10, 10],
      );
      final session = await pumpMatch(
        tester,
        round(8),
        size: const Size(568, 320),
      );
      await openHelper(tester);
      final list = tester.getRect(byKey('tricks-list'));
      expect(list, rectContains(tester.getCenter(byKey('trick-row-8'))));

      session.publish(sessionView(round(9)));
      await tester.pumpAndSettle();
      expect(list, rectContains(tester.getCenter(byKey('trick-row-9'))));
    });

    testWidgets('the first trick of a round ends while the helper is open', (
      tester,
    ) async {
      final session = await pumpMatch(
        tester,
        seatView(hand: 'Kp Phx', turn: 3, trick: [trickPlay(2, 'Qj')]),
      );
      await openHelper(tester);
      expect(byKey('tricks-empty'), findsOneWidget);
      session.publish(
        sessionView(
          seatView(
            hand: 'Kp Phx',
            turn: 2,
            tricks: [
              finishedTrick([trickPlay(2, 'Qj')]),
            ],
            cardCounts: [2, 14, 13, 14],
          ),
        ),
      );
      await tester.pumpAndSettle();
      expect(byKey('tricks-empty'), findsNothing);
      expect(byKey('trick-row-1'), findsOneWidget);
    });

    testWidgets('the helper shows the tricks of the round with the result '
        'of the round', (tester) async {
      await pumpMatch(
        tester,
        seatView(
          phase: Phase.roundEnd,
          hand: '2j',
          cardCounts: [1, 0, 0, 0],
          finishOrder: [1, 3, 2],
          tricks: tricks,
          result: const RoundResult(
            cardPoints: [40, 60],
            callPoints: [0, 0],
            doubleVictory: false,
          ),
          totals: [40, 60],
        ),
      );
      expect(byKey('result'), findsOneWidget);
      expect(tricksButtonText(tester), 'Tricks: 3');
      await openHelper(tester);
      for (final row in [1, 2, 3]) {
        expect(byKey('trick-row-$row'), findsOneWidget);
      }
      expect(overviewStatus(tester, 'Ar'), OverviewStatus.played);
      expect(overviewStatus(tester, '2j'), OverviewStatus.own);
    });

    testWidgets('German texts (INV-7)', (tester) async {
      await pumpMatch(tester, withTricks(), locale: const Locale('de'));
      expect(tricksButtonText(tester), 'Stiche: 3');
      await openHelper(tester);
      expect(find.text('Merkhilfe'), findsOneWidget);
      expect(find.text('Schliessen'), findsOneWidget);
      expect(find.text('Stich 1'), findsOneWidget);
      expect(textOf(tester, 'trick-row-1-taken'), 'geht an: Du');
      expect(textOf(tester, 'trick-row-3-taken'), 'geht an: Links');
      expect(find.text('gespielt'), findsOneWidget);
      expect(find.text('in deiner Hand'), findsOneWidget);
      final handle = tester.ensureSemantics();
      expect(find.bySemanticsLabel('Drache, gespielt'), findsOneWidget);
      expect(find.bySemanticsLabel('Phönix, in deiner Hand'), findsOneWidget);
      handle.dispose();
      await tester.tap(byKey('tricks-close'));
      await tester.pumpAndSettle();
      expect(byKey('tricks-panel'), findsNothing);
      expect(find.byType(MatchScreen), findsOneWidget);
    });

    testWidgets('German: the helper with no finished trick', (tester) async {
      await pumpMatch(tester, withTricks(count: 0), locale: const Locale('de'));
      await openHelper(tester);
      expect(
        textOf(tester, 'tricks-empty'),
        'In dieser Runde ist noch kein Stich fertig.',
      );
    });
  });

  group('E01-REQ-48 automatic selection', () {
    Future<FakeGameSession> pump(
      WidgetTester tester,
      String hand,
      String top,
    ) => pumpMatch(
      tester,
      seatView(hand: hand, turn: 0, trick: [trickPlay(3, top)]),
    );

    testWidgets('one play left: a tap on one card selects the whole play, '
        'and a card that the player takes back stays out', (tester) async {
      final session = await pump(tester, '2j 9j 9s Kp Kr Ap', '5s 5j');
      await tapHandCard(tester, 'Kp');
      expect(raisedCards(tester), ['Kp', 'Kr']);
      await tapHandCard(tester, 'Kr');
      expect(raisedCards(tester), ['Kp']);
      await tapHandCard(tester, 'Kr');
      await tester.tap(byKey('play'));
      await tester.pumpAndSettle();
      expect(session.sent, [PlayCards(parseCards('Kp Kr'))]);
    });

    testWidgets('several plays left: only the tapped card, until one play '
        'is left', (tester) async {
      await pump(tester, '9j 9s 9p Jj Js Ap', '5s 5j 5p 3j 3s');
      // The full house 9 9 9 J J is the only play.
      await tapHandCard(tester, 'Jj');
      expect(raisedCards(tester), ['9j', '9s', '9p', 'Jj', 'Js']);
      await tester.tap(byKey('leave'));
      await tester.pumpAndSettle();

      await pump(tester, '2j Kp Kr Ks', '5s 5j');
      await tapHandCard(tester, 'Kp');
      expect(raisedCards(tester), ['Kp']);
      await tapHandCard(tester, 'Ks');
      expect(raisedCards(tester), ['Ks', 'Kp']);
    });

    testWidgets('the Phoenix is another way to a pair: nothing is selected '
        'for the player', (tester) async {
      await pump(tester, '2j Kp Kr Phx', '5s 5j');
      await tapHandCard(tester, 'Kp');
      expect(raisedCards(tester), ['Kp']);
    });

    testWidgets('a full house with 2 readings of the Phoenix is one play', (
      tester,
    ) async {
      await pump(tester, '2j 9j 9s Kp Kr Phx', '5s 5j 5p 3j 3s');
      await tapHandCard(tester, '9j');
      expect(raisedCards(tester), ['9j', '9s', 'Kp', 'Kr', 'Phx']);
    });

    testWidgets('a lead: the single card is a play of its own, so a tap '
        'selects only the card', (tester) async {
      await pumpMatch(tester, seatView(hand: '2j Kp Kr', turn: 0));
      await tapHandCard(tester, 'Kp');
      expect(raisedCards(tester), ['Kp']);
    });
  });

  group('E01-REQ-44 playable cards', () {
    testWidgets('a pair is led: the single cards are dim; after a tap on '
        'one card of the pair only its partner stays bright', (tester) async {
      final session = await pumpMatch(
        tester,
        seatView(
          hand: '2j 3s 9j 9s Kp Ap',
          turn: 0,
          trick: [trickPlay(3, '5s 5j')],
          cardCounts: [6, 14, 14, 12],
        ),
      );
      // The legal moves of the session hold one play: the pair of 9.
      expect(session.view.legalMoves, [
        const Pass(),
        PlayCards(parseCards('9j 9s')),
      ]);
      expect(dimCards(tester), ['2j', '3s', 'Kp', 'Ap']);
      expect(isDim(tester, '9j'), isFalse);
      expect(isDim(tester, '9s'), isFalse);

      // The tap selects the whole pair (E01-REQ-48). The player takes the
      // partner back.
      await tapHandCard(tester, '9j');
      await tapHandCard(tester, '9s');
      expect(raisedCards(tester), ['9j']);
      // The selected card keeps its look; its partner is the one bright
      // card that is left.
      expect(isDim(tester, '9j'), isFalse);
      expect(isDim(tester, '9s'), isFalse);
      expect(dimCards(tester), ['2j', '3s', 'Kp', 'Ap']);

      await tapHandCard(tester, '9s');
      expect(raisedCards(tester), ['9j', '9s']);
      expect(dimCards(tester), ['2j', '3s', 'Kp', 'Ap']);

      // The play goes to the session as before.
      await tester.tap(byKey('play'));
      await tester.pumpAndSettle();
      expect(session.sent, [PlayCards(parseCards('9j 9s'))]);
    });

    testWidgets('2 pairs beat the led pair: the cards of both are bright, '
        'and a tap on one card dims the other pair', (tester) async {
      await pumpMatch(
        tester,
        seatView(
          hand: '2j 9j 9s Kp Kr Ap',
          turn: 0,
          trick: [trickPlay(3, '5s 5j')],
          cardCounts: [6, 14, 14, 12],
        ),
      );
      expect(dimCards(tester), ['2j', 'Ap']);
      await tapHandCard(tester, 'Kp');
      expect(dimCards(tester), ['2j', '9j', '9s', 'Ap']);
      expect(isDim(tester, 'Kr'), isFalse);
      // The taps that take the pair out of the selection bring the first
      // look back.
      await tapHandCard(tester, 'Kp');
      await tapHandCard(tester, 'Kr');
      expect(raisedCards(tester), isEmpty);
      expect(dimCards(tester), ['2j', 'Ap']);
    });

    testWidgets('a dim card can still be selected, and "Play" sends any '
        'selection: the reason of the engine reaches the player '
        '(INV-1)', (tester) async {
      final session = await pumpMatch(
        tester,
        seatView(
          hand: '2j 3s 9j 9s Kp Ap',
          turn: 0,
          trick: [trickPlay(3, '5s 5j')],
          cardCounts: [6, 14, 14, 12],
        ),
      );
      session.answer = (_) => RejectReason.wrongType;
      expect(isDim(tester, 'Kp'), isTrue);
      await tapHandCard(tester, 'Kp');
      expect(raisedCards(tester), ['Kp']);
      expect(isDim(tester, 'Kp'), isFalse);
      // The selection fits no legal play: every other card is dim.
      expect(dimCards(tester), ['2j', '3s', '9j', '9s', 'Ap']);
      expect(tester.widget<ButtonStyleButton>(byKey('play')).enabled, isTrue);
      await tester.tap(byKey('play'));
      await tester.pumpAndSettle();
      expect(session.sent, [PlayCards(parseCards('Kp'))]);
      expect(
        textOf(tester, 'rejection'),
        'Wrong combination: it must have the same type and the same number '
        'of cards as the one on the table.',
      );
      // A second dim card joins the selection all the same.
      await tapHandCard(tester, '2j');
      expect(raisedCards(tester), ['2j', 'Kp']);
      expect(dimCards(tester), ['3s', '9j', '9s', 'Ap']);
    });

    testWidgets('when the player can only pass, every hand card is dim and '
        '"Pass" is the marked button', (tester) async {
      // The player is at turn: no card of the hand beats 2 Aces.
      final session = await pumpMatch(
        tester,
        seatView(
          hand: '2j 3s 9j 9s Kp Ap',
          turn: 0,
          trick: [trickPlay(3, 'As Ar')],
          cardCounts: [6, 14, 14, 12],
        ),
      );
      expect(session.view.legalMoves, [const Pass()]);
      expect(dimCards(tester), ['2j', '3s', '9j', '9s', 'Kp', 'Ap']);
      expect(tester.widget(byKey('pass')), isA<FilledButton>());
      expect(tester.widget(byKey('play')), isA<OutlinedButton>());
      // A selected card keeps its raised look; "Play" still answers with
      // the reason.
      await tapHandCard(tester, 'Ap');
      expect(raisedCards(tester), ['Ap']);
      expect(dimCards(tester), ['2j', '3s', '9j', '9s', 'Kp']);
      await tapHandCard(tester, 'Ap');
      expect(raisedCards(tester), isEmpty);

      // With a legal play, "Play" is the marked button again.
      session.publish(
        sessionView(
          seatView(
            hand: '2j 3s 9j 9s Kp Ap',
            turn: 0,
            trick: [trickPlay(3, '5s 5j')],
            cardCounts: [6, 14, 14, 12],
          ),
        ),
      );
      await tester.pump();
      expect(tester.widget(byKey('pass')), isA<OutlinedButton>());
      expect(tester.widget(byKey('play')), isA<FilledButton>());
      expect(dimCards(tester), ['2j', '3s', 'Kp', 'Ap']);
    });

    testWidgets('when the player has no legal move in the trick, no card '
        'is dim', (tester) async {
      // Another seat is at turn, and the player holds no bomb.
      final session = await pumpMatch(
        tester,
        seatView(
          hand: '2j 3s 9j 9s Kp Ap',
          turn: 1,
          trick: [trickPlay(3, '5s 5j')],
          cardCounts: [6, 14, 14, 12],
        ),
      );
      expect(session.view.legalMoves.whereType<PlayCards>(), isEmpty);
      expect(dimCards(tester), isEmpty);
      // A selection for later changes nothing.
      await tapHandCard(tester, '9j');
      expect(raisedCards(tester), ['9j']);
      expect(dimCards(tester), isEmpty);

      // "Pass" is not the marked button while the player cannot pass.
      expect(tester.widget(byKey('pass')), isA<OutlinedButton>());

      // The Dragon trick of another seat, and the end of a trick with
      // another seat at the lead.
      session.publish(
        sessionView(
          seatView(
            phase: Phase.dragonGift,
            hand: '2j 3s 9j 9s Kp Ap',
            turn: 1,
            trick: [trickPlay(1, 'Dra')],
            passes: [2, 3, 0],
          ),
        ),
      );
      await tester.pump();
      expect(dimCards(tester), isEmpty);
      await tester.tap(byKey('leave'));
      await tester.pumpAndSettle();

      // The other phases: Grand Tichu and the exchange.
      await pumpMatch(
        tester,
        seatView(
          phase: Phase.grandTichu,
          hand: '2j 5s 7p 9r Tj Qs Ap Dra',
          cardCounts: [8, 8, 8, 8],
          grandTichuDecided: [false, true, true, true],
        ),
      );
      expect(dimCards(tester), isEmpty);
      await tester.tap(byKey('leave'));
      await tester.pumpAndSettle();
      await pumpMatch(
        tester,
        seatView(
          phase: Phase.exchange,
          hand: 'Dog Mah 2j 3s 5s 7p 9r Tj Ts Qs Kp Ap Phx Dra',
        ),
      );
      expect(dimCards(tester), isEmpty);
      await tapHandCard(tester, '2j');
      expect(dimCards(tester), isEmpty);
    });

    testWidgets('a lead: every card is bright, and a selection dims the '
        'cards that form no play with it', (tester) async {
      final session = await pumpMatch(
        tester,
        seatView(hand: 'Mah 2j 3s 4p 5r 9j 9s Kp', turn: 0),
      );
      // A lead with the Mah Jong: the legal moves hold each of its plays
      // once for each wish.
      expect(
        session.view.legalMoves.whereType<PlayCards>().where(
          (move) => move.wish != null,
        ),
        isNotEmpty,
      );
      expect(dimCards(tester), isEmpty);

      // The 9 of Jade: alone, or in the pair of 9.
      await tapHandCard(tester, '9j');
      expect(dimCards(tester), ['Mah', '2j', '3s', '4p', '5r', 'Kp']);

      // The Mah Jong: alone, or in the straight from 1 to 5.
      await tapHandCard(tester, '9j');
      await tapHandCard(tester, 'Mah');
      expect(dimCards(tester), ['9j', '9s', 'Kp']);
      // With the 5 the straight is the only play that is left: the tap
      // selects it (E01-REQ-48), and the player takes 3 cards back.
      await tapHandCard(tester, '5r');
      expect(raisedCards(tester), ['Mah', '2j', '3s', '4p', '5r']);
      for (final card in ['2j', '3s', '4p']) {
        await tapHandCard(tester, card);
      }
      expect(raisedCards(tester), ['Mah', '5r']);
      expect(dimCards(tester), ['9j', '9s', 'Kp']);
      // The King fits no play with these 2 cards.
      await tapHandCard(tester, 'Kp');
      expect(dimCards(tester), ['2j', '3s', '4p', '9j', '9s']);
    });

    testWidgets('a bomb out of turn: only its cards are bright', (
      tester,
    ) async {
      final session = await pumpMatch(
        tester,
        seatView(
          hand: '2j 9j 9s 9p 9r Kp',
          turn: 2,
          trick: [trickPlay(1, 'As')],
          cardCounts: [6, 13, 14, 14],
        ),
      );
      expect(session.view.legalMoves, [PlayCards(parseCards('9j 9s 9p 9r'))]);
      expect(dimCards(tester), ['2j', 'Kp']);
    });

    testWidgets('an open wish that the player can fulfil: the cards of the '
        'plays with the wished rank are bright', (tester) async {
      await pumpMatch(
        tester,
        seatView(
          hand: '2j 7s 9j Kp Ap',
          turn: 0,
          trick: [trickPlay(3, '5s')],
          wish: 9,
          cardCounts: [5, 14, 14, 13],
        ),
      );
      expect(dimCards(tester), ['2j', '7s', 'Kp', 'Ap']);
    });

    testWidgets('a new view takes the dim cards of the view before it '
        'away', (tester) async {
      final session = await pumpMatch(
        tester,
        seatView(
          hand: '2j 3s 9j 9s Kp Ap',
          turn: 0,
          trick: [trickPlay(3, '5s 5j')],
          cardCounts: [6, 14, 14, 12],
        ),
      );
      expect(dimCards(tester), hasLength(4));
      // The player passed, and seat 1 is at turn.
      session.publish(
        sessionView(
          seatView(
            hand: '2j 3s 9j 9s Kp Ap',
            turn: 1,
            trick: [trickPlay(3, '5s 5j')],
            passes: [0],
            cardCounts: [6, 14, 14, 12],
          ),
        ),
      );
      await tester.pump();
      expect(dimCards(tester), isEmpty);
      // The player leads the next trick: every card is a legal lead.
      session.publish(
        sessionView(
          seatView(
            hand: '2j 3s 9j 9s Kp Ap',
            turn: 0,
            tricks: [
              finishedTrick([trickPlay(3, '5s 5j')]),
            ],
            cardCounts: [6, 14, 14, 12],
          ),
        ),
      );
      await tester.pump();
      expect(dimCards(tester), isEmpty);
    });

    test('the dim cards come from the legal moves alone, and a lead with 14 '
        'cards and a few thousand legal plays takes far less than one '
        'frame', () {
      // The Mah Jong, 2 cards of each rank from 2 to 7 and the Phoenix: many
      // straights and runs of pairs, and each play with the Mah Jong once
      // for each wish.
      final view = sessionView(
        seatView(hand: 'Mah 2j 2s 3j 3s 4j 4s 5j 5s 6j 6s 7j 7s Phx', turn: 0),
      );
      final plays = view.legalMoves.whereType<PlayCards>().toList();
      expect(plays.length, greaterThan(2000));
      final controller = MatchController(FakeGameSession(view));
      addTearDown(controller.dispose);

      // The set of the controller against the definition, for no card, each
      // card and each pair of cards selected.
      Set<Card> expected(Set<Card> selected) {
        final bright = <Card>{
          for (final play in plays)
            if (play.cards.toSet().containsAll(selected)) ...play.cards,
        };
        return {
          for (final card in view.view.hand)
            if (!bright.contains(card) && !selected.contains(card)) card,
        };
      }

      final hand = view.view.hand;
      expect(controller.dimmedCards, isEmpty);
      var dimmedSets = 0;
      for (var i = 0; i < hand.length; i++) {
        controller.tapCard(hand[i]);
        expect(controller.dimmedCards, expected({hand[i]}), reason: '$i');
        for (var j = i + 1; j < hand.length; j++) {
          controller.tapCard(hand[j]);
          final dimmed = controller.dimmedCards;
          expect(dimmed, expected({hand[i], hand[j]}), reason: '$i $j');
          if (dimmed.isNotEmpty) dimmedSets++;
          // The same set until the next change: it is computed once.
          expect(identical(controller.dimmedCards, dimmed), isTrue);
          controller.tapCard(hand[j]);
        }
        controller.tapCard(hand[i]);
      }
      expect(dimmedSets, greaterThan(10));
      expect(controller.selected, isEmpty);

      // The time of one computation, each one after a change of the
      // selection.
      const runs = 400;
      for (var i = 0; i < 50; i++) {
        controller.tapCard(hand[i % hand.length]);
        controller.dimmedCards;
      }
      final watch = Stopwatch()..start();
      for (var i = 0; i < runs; i++) {
        controller.tapCard(hand[i % hand.length]);
        controller.dimmedCards;
      }
      watch.stop();
      final microseconds = watch.elapsedMicroseconds / runs;
      // ignore: avoid_print
      print(
        'dim cards: ${plays.length} legal plays, '
        '${microseconds.toStringAsFixed(0)} µs for one computation',
      );
      // One frame is about 16 ms.
      expect(microseconds, lessThan(4000));
    });
  });
}

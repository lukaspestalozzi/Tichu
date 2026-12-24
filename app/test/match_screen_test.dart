import 'dart:async';

import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart' hide Card;
import 'package:tichu_app/app.dart';
import 'package:tichu_app/bot_levels.dart';
import 'package:tichu_app/l10n/app_localizations.dart';
import 'package:tichu_app/match/card_face.dart';
import 'package:tichu_app/match/match_screen.dart';
import 'package:tichu_app/match/moments.dart';
import 'package:tichu_app/match/texts.dart';
import 'package:tichu_app/storage.dart';
import 'package:tichu_bots/tichu_bots.dart';
import 'package:tichu_engine/tichu_engine.dart';
import 'package:tichu_table/tichu_table.dart'
    show
        BotHolder,
        HumanHolder,
        SeatHolder,
        TableClosed,
        TableClosedReason,
        TablePlayer;

import 'support.dart';

/// A hand of 14 cards with no bomb.
const String fullHand = 'Dog Mah 2j 3s 5s 7p 9r Tj Ts Qs Kp Ap Phx Dra';

Finder byKey(String key) => find.byKey(Key(key));

/// Taps the button with [key] and lets the answer of the session arrive.
Future<void> tapButton(WidgetTester tester, String key) async {
  await tester.tap(byKey(key));
  await tester.pumpAndSettle();
}

/// True when the button with [key] can be tapped.
bool isEnabled(WidgetTester tester, String key) =>
    tester.widget<ButtonStyleButton>(byKey(key)).enabled;

void main() {
  final en = lookupAppLocalizations(const Locale('en'));
  final de = lookupAppLocalizations(const Locale('de'));

  group('E01-REQ-28 solo start', () {
    testWidgets('"New match" opens the match screen: the player at seat 0, '
        'a bot at the seats 1 to 3', (tester) async {
      await pumpMatch(
        tester,
        seatView(
          phase: Phase.grandTichu,
          hand: '2j 5s 7p 9r Tj Qs Ap Dra',
          cardCounts: [8, 8, 8, 8],
          grandTichuDecided: [false, false, false, false],
        ),
      );

      expect(find.byType(MatchScreen), findsOneWidget);
      // The next seat in play order sits on the right, the partner
      // opposite, seat 3 on the left.
      expect(labelOf(tester, 'seat-1-name'), 'Right');
      expect(labelOf(tester, 'seat-2-name'), 'Partner');
      expect(labelOf(tester, 'seat-3-name'), 'Left');
      final left = tester.getCenter(byKey('seat-3'));
      final top = tester.getCenter(byKey('seat-2'));
      final right = tester.getCenter(byKey('seat-1'));
      final own = tester.getCenter(byKey('hand'));
      expect(left.dx, lessThan(top.dx));
      expect(top.dx, lessThan(right.dx));
      expect(top.dy, lessThan(left.dy));
      expect(own.dy, greaterThan(left.dy));
      expect(own.dy, greaterThan(right.dy));
    });
  });

  group('E01-REQ-29 own view', () {
    testWidgets('the hand of the player is face up; another seat shows '
        'its card count, its call and its finish place', (tester) async {
      await pumpMatch(
        tester,
        seatView(
          hand: '2j 3s 5s 7p 9r Tj Ts Qs Kp Ap Phx Dra',
          cardCounts: [12, 1, 0, 9],
          calls: [
            TichuCall.tichu,
            TichuCall.none,
            TichuCall.grandTichu,
            TichuCall.none,
          ],
          finishOrder: [2],
          turn: 0,
          trick: [trickPlay(3, 'Js Jp'), trickPlay(1, 'Kj Ks')],
          passes: [3],
          wish: 12,
          totals: [320, -180],
          roundIndex: 3,
        ),
      );

      // All cards of the hand lie in one row, from the weakest to the
      // strongest.
      expect(handCards(tester), [
        '2j',
        '3s',
        '5s',
        '7p',
        '9r',
        'Tj',
        'Ts',
        'Qs',
        'Kp',
        'Ap',
        'Phx',
        'Dra',
      ]);
      final tops = {
        for (final card in handCards(tester))
          tester.getTopLeft(byKey('hand-$card')).dy,
      };
      expect(tops, hasLength(1));

      expect(labelOf(tester, 'seat-1-count'), '1 card');
      expect(labelOf(tester, 'seat-2-count'), '0 cards');
      expect(labelOf(tester, 'seat-3-count'), '9 cards');
      expect(byKey('seat-0-count'), findsNothing);
      expect(textOf(tester, 'seat-0-call'), 'Tichu');
      expect(textOf(tester, 'seat-2-call'), 'Grand Tichu');
      expect(byKey('seat-1-call'), findsNothing);
      expect(textOf(tester, 'seat-2-place'), 'Place 1');
      expect(byKey('seat-1-place'), findsNothing);

      // The seat at turn, and the last action of each seat in the trick:
      // it lies in front of the seat (E01-REQ-42).
      expect(isAtTurn(tester, 0), isTrue);
      expect(isAtTurn(tester, 1), isFalse);
      expect(textOf(tester, 'passed-seat-3'), 'passes');
      expect(playAtSeat(tester, 1), ['Kj', 'Ks']);
      // Seat 3 passed on the Kings: its own pair still lies in front of it.
      expect(playAtSeat(tester, 3), ['Js', 'Jp']);

      // The score line: both totals and the open wish; the scores have the target.
      expect(textOf(tester, 'score-totals'), '320 : \u2212180');
      expect(await targetText(tester), 'Target 1000');
      expect(textOf(tester, 'score-wish'), 'Wish: Q');
      expect(find.text('Round 4'), findsOneWidget);

      // No hand card of another seat is in the widget tree: every card
      // face is a card of the own hand or a card of the open trick. The
      // seat on the left has passed since its play: its place says so, on
      // its pair.
      final own = parseCards('2j 3s 5s 7p 9r Tj Ts Qs Kp Ap Phx Dra').toSet();
      final played = parseCards('Js Jp Kj Ks').toSet();
      final faces = tester.widgetList<CardFace>(find.byType(CardFace));
      expect(faces.map((face) => face.card).toSet(), {...own, ...played});
    });

    testWidgets('E01-REQ-45: a match that resumes in the middle of a round '
        'names no giver', (tester) async {
      bool anyNamed() => tester
          .widgetList<CardFace>(
            find.descendant(of: byKey('hand'), matching: find.byType(CardFace)),
          )
          .any((face) => face.giver != null);
      // Tricks are finished, no trick is open, and the player has not
      // played a card yet.
      await pumpMatch(
        tester,
        seatView(
          hand: fullHand,
          received: '2j Kp Dra',
          turn: 0,
          tricks: [
            finishedTrick([trickPlay(1, '4j'), trickPlay(2, '8j')]),
          ],
          cardCounts: [14, 13, 13, 14],
        ),
      );
      expect(handCards(tester), hasLength(14));
      expect(anyNamed(), isFalse);

      // No name before the cards change hands either.
      await leaveMatch(tester);
      await pumpMatch(tester, seatView(phase: Phase.exchange, hand: fullHand));
      expect(anyNamed(), isFalse);
    });
  });

  group('E01-REQ-47 the giver of each exchange card', () {
    /// The name on each hand card that has one.
    Map<String, String> givers(WidgetTester tester) => {
      for (final card in handCards(tester))
        if (find.byKey(Key('giver-$card')).evaluate().isNotEmpty)
          card: tester
              .widget<Text>(
                find.descendant(
                  of: byKey('giver-$card'),
                  matching: find.byType(Text),
                ),
              )
              .data!,
    };
    // `received` holds the cards of the next seat (on the right), of the
    // partner and of the previous seat (on the left).
    const all = {'2j': 'Right', 'Kp': 'Partner', 'Dra': 'Left'};
    SeatView view({
      int turn = 1,
      String hand = fullHand,
      List<TrickPlay> trick = const [],
      List<FinishedTrick> tricks = const [],
      List<int> passes = const [],
    }) => seatView(
      hand: hand,
      received: '2j Kp Dra',
      turn: turn,
      trick: trick,
      tricks: tricks,
      passes: passes,
    );

    testWidgets('each card names its seat while the first trick runs, until '
        'the player plays a card', (tester) async {
      final session = await pumpMatch(tester, view());
      expect(givers(tester), all);

      // The bot leads 1 s after the exchange: the names stay, also after a
      // pass of the player.
      session.publish(sessionView(view(turn: 0, trick: [trickPlay(1, '4j')])));
      await tester.pump();
      expect(givers(tester), all);
      session.publish(
        sessionView(view(turn: 1, trick: [trickPlay(1, '4j')], passes: [0])),
      );
      await tester.pump();
      expect(givers(tester), all);

      session.publish(
        sessionView(
          view(
            hand: fullHand.replaceFirst('7p ', ''),
            trick: [trickPlay(1, '4j'), trickPlay(0, '7p')],
          ),
        ),
      );
      await tester.pump();
      expect(givers(tester), isEmpty);
    });

    testWidgets('a led Dog keeps the names, the end of the first trick '
        'takes them away', (tester) async {
      final dog = finishedTrick([trickPlay(1, 'Dog')]);
      final session = await pumpMatch(tester, view(turn: 3, tricks: [dog]));
      expect(givers(tester), all);
      session.publish(
        sessionView(
          view(
            turn: 3,
            tricks: [
              dog,
              finishedTrick([trickPlay(3, '4j')]),
            ],
          ),
        ),
      );
      await tester.pump();
      expect(givers(tester), isEmpty);
    });

    testWidgets('no name before the exchange; German names (INV-7) and the '
        'label for a screen reader', (tester) async {
      final semantics = tester.ensureSemantics();
      final session = await pumpMatch(
        tester,
        seatView(phase: Phase.exchange, hand: fullHand),
        locale: const Locale('de'),
      );
      expect(givers(tester), isEmpty);
      session.publish(sessionView(view()));
      await tester.pump();
      expect(givers(tester), {'2j': 'Rechts', 'Kp': 'Partner', 'Dra': 'Links'});
      expect(find.bySemanticsLabel(RegExp('von: Links')), findsOneWidget);
      semantics.dispose();
    });

    testWidgets('the names lie in the part of the card that is in view on a '
        'phone 568 wide', (tester) async {
      await tester.runAsync(loadPhoneFont);
      await pumpMatch(tester, view(), size: const Size(568, 320));
      final cards = handCards(tester);
      for (final card in all.keys) {
        final text = tester.getRect(
          find.descendant(
            of: byKey('giver-$card'),
            matching: find.byType(Text),
          ),
        );
        final next = cards.indexOf(card) + 1;
        if (next < cards.length) {
          expect(
            text.right,
            lessThanOrEqualTo(
              tester.getTopLeft(byKey('hand-${cards[next]}')).dx,
            ),
            reason: card,
          );
        }
        expect(text.height, greaterThan(9), reason: card);
      }
      expect(tester.takeException(), isNull);
    });
  });

  group('E01-REQ-42 the line after a trick', () {
    testWidgets('a led Dog', (tester) async {
      final session = await pumpMatch(
        tester,
        seatView(hand: '2j 9j Kp', turn: 3),
      );
      expect(byKey('after-trick'), findsNothing);
      final dog = finishedTrick([trickPlay(3, 'Dog')]);
      session.publish(
        sessionView(
          seatView(
            hand: '2j 9j Kp',
            turn: 1,
            cardCounts: [3, 14, 14, 13],
            tricks: [dog],
          ),
        ),
      );
      await trickGoes(tester);
      expect(textOf(tester, 'after-trick'), 'Left: played the Dog');
      // The Dog lies in front of no seat: its trick is over.
      expect(playAtSeat(tester, 3), isNull);

      // A Tichu call of another seat takes the text away only for its moment.
      session.publish(
        sessionView(
          seatView(
            hand: '2j 9j Kp',
            turn: 1,
            cardCounts: [3, 14, 14, 13],
            tricks: [dog],
            calls: [
              TichuCall.none,
              TichuCall.none,
              TichuCall.tichu,
              TichuCall.none,
            ],
          ),
        ),
      );
      await tester.pump();
      expect(byKey('after-trick'), findsNothing);
      await tester.pump(Moments.duration);
      expect(textOf(tester, 'after-trick'), 'Left: played the Dog');

      // The next play lies on the table: no text.
      session.publish(
        sessionView(
          seatView(
            hand: '2j 9j Kp',
            turn: 2,
            trick: [trickPlay(1, '5s')],
            tricks: [dog],
          ),
        ),
      );
      await tester.pump();
      expect(byKey('after-trick'), findsNothing);
    });

    testWidgets('the pass that ends a trick: the line names the seat that '
        'took the trick', (tester) async {
      final session = await pumpMatch(
        tester,
        seatView(hand: '2j 9j Kp', turn: 2, trick: [trickPlay(3, 'As')]),
      );
      // A pass in an open trick shows at its seat, not here.
      session.publish(
        sessionView(
          seatView(
            hand: '2j 9j Kp',
            turn: 2,
            trick: [trickPlay(3, 'As')],
            passes: [0, 1],
          ),
        ),
      );
      await tester.pump();
      expect(byKey('after-trick'), findsNothing);
      expect(textOf(tester, 'passed-seat-1'), 'passes');
      session.publish(
        sessionView(
          seatView(
            hand: '2j 9j Kp',
            turn: 3,
            tricks: [
              finishedTrick([trickPlay(3, 'As')]),
            ],
          ),
        ),
      );
      await trickGoes(tester);
      expect(textOf(tester, 'after-trick'), 'Left: took the trick');
      // The table is clear for the next lead.
      expect(byKey('passed-seat-1'), findsNothing);
      expect(playAtSeat(tester, 3), isNull);
    });

    testWidgets('the line names the seat that took the trick, also the '
        'player (de)', (tester) async {
      final session = await pumpMatch(
        tester,
        seatView(
          hand: '2j 9j',
          turn: 0,
          tricks: [
            finishedTrick([trickPlay(3, '5s'), trickPlay(0, 'Kp')]),
          ],
        ),
        locale: const Locale('de'),
      );
      expect(textOf(tester, 'after-trick'), 'Du: Stich gewonnen');
      // The line shows the last finished trick, not an earlier one.
      session.publish(
        sessionView(
          seatView(
            hand: '2j',
            turn: 2,
            tricks: [
              finishedTrick([trickPlay(3, '5s'), trickPlay(0, 'Kp')]),
              finishedTrick([trickPlay(0, '9j'), trickPlay(2, 'Qj')]),
            ],
          ),
        ),
      );
      await trickGoes(tester);
      expect(textOf(tester, 'after-trick'), 'Partner: Stich gewonnen');
    });

    testWidgets('the Dragon trick of another seat (de)', (tester) async {
      final session = await pumpMatch(
        tester,
        seatView(
          phase: Phase.dragonGift,
          hand: '2j 9j Kp',
          turn: 1,
          trick: [trickPlay(1, 'Dra')],
          passes: [2, 3, 0],
        ),
        locale: const Locale('de'),
      );
      // The trick waits for its gift: the Dragon still lies at its seat.
      expect(byKey('after-trick'), findsNothing);
      expect(playAtSeat(tester, 1), ['Dra']);
      session.publish(
        sessionView(
          seatView(
            hand: '2j 9j Kp',
            turn: 1,
            tricks: [
              finishedTrick([trickPlay(1, 'Dra')], takenBy: 0),
            ],
          ),
        ),
      );
      await trickGoes(tester);
      expect(textOf(tester, 'after-trick'), 'Drachenstich: Rechts → Du');
    });

    testWidgets('a Dragon trick that the player gave away', (tester) async {
      await pumpMatch(
        tester,
        seatView(
          hand: '2j 9j Kp',
          turn: 0,
          tricks: [
            finishedTrick([
              trickPlay(3, 'As'),
              trickPlay(0, 'Dra'),
            ], takenBy: 3),
          ],
        ),
      );
      expect(textOf(tester, 'after-trick'), 'Dragon trick: You → Left');
    });

    testWidgets('a rejection shows in place of the line', (tester) async {
      final session = await pumpMatch(
        tester,
        seatView(hand: '2j 9j Kp', turn: 3),
      );
      final dog = finishedTrick([trickPlay(3, 'Dog')]);
      session.publish(
        sessionView(seatView(hand: '2j 9j Kp', turn: 0, tricks: [dog])),
      );
      await trickGoes(tester);
      expect(byKey('after-trick'), findsOneWidget);
      session.answer = (_) => RejectReason.cannotPassOnLead;
      await tapHandCard(tester, '2j');
      await tapHandCard(tester, '9j');
      await tapButton(tester, 'play');
      expect(byKey('rejection'), findsOneWidget);
      expect(byKey('after-trick'), findsNothing);

      // The next action of the player takes the rejection away: the line
      // is back.
      await tapHandCard(tester, '9j');
      expect(byKey('rejection'), findsNothing);
      expect(textOf(tester, 'after-trick'), 'Left: played the Dog');
    });

    testWidgets('E05-REQ-42: the result of a round shows no played card, '
        'and its button "Tricks" opens the last trick', (tester) async {
      final session = await pumpMatch(
        tester,
        seatView(hand: '2j', turn: 2, trick: [trickPlay(1, '5s 5j')]),
      );
      final tricks = [
        finishedTrick([trickPlay(3, 'As')]),
        finishedTrick([trickPlay(1, '5s 5j'), trickPlay(2, 'Ks Kp')]),
      ];
      session.publish(
        sessionView(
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
        ),
      );
      // The last trick still lies there: the totals are those before it.
      await tester.pump();
      expect(byKey('result'), findsNothing);
      expect(textOf(tester, 'score-totals'), '0 : 0');
      await trickGoes(tester);
      expect(byKey('result'), findsOneWidget);
      expect(find.byType(CardFace), findsNothing);
      // The line after a trick belongs to the table, not to the result.
      expect(byKey('after-trick'), findsNothing);

      await tester.tap(byKey('tricks-button'));
      await tester.pumpAndSettle();
      expect(
        textOf(tester, 'look-taken'),
        'Partner: took the trick, 30 points',
      );
    });

    testWidgets('E05-REQ-42: no played card also when the screen starts at '
        'the end of a round, as after a resume, and at the end of a match; '
        'both lead home', (tester) async {
      for (final phase in [Phase.roundEnd, Phase.matchEnd]) {
        await pumpMatch(
          tester,
          seatView(
            phase: phase,
            hand: '2j',
            cardCounts: [1, 0, 0, 0],
            finishOrder: [2, 3, 1],
            tricks: [
              finishedTrick([
                trickPlay(3, 'As'),
                trickPlay(1, 'Dra'),
              ], takenBy: 0),
            ],
            result: const RoundResult(
              cardPoints: [75, 25],
              callPoints: [0, 0],
              doubleVictory: false,
            ),
            totals: phase == Phase.matchEnd ? [1075, 25] : [75, 25],
          ),
        );
        expect(byKey('result'), findsOneWidget);
        expect(find.byType(CardFace), findsNothing);
        await tester.tap(byKey('back-home'));
        await tester.pumpAndSettle();
        expect(find.byType(MatchScreen), findsNothing);
      }
    });
  });

  group('E01-REQ-30 player moves', () {
    testWidgets('Grand Tichu: yes or no', (tester) async {
      final view = seatView(
        phase: Phase.grandTichu,
        hand: '2j 5s 7p 9r Tj Qs Ap Dra',
        cardCounts: [8, 8, 8, 8],
        grandTichuDecided: [false, true, true, true],
      );
      final session = await pumpMatch(tester, view);
      expect(textOf(tester, 'prompt'), 'Your first 8 cards. Call Grand Tichu?');
      expect(handCards(tester), hasLength(8));
      // No Tichu call with 8 cards.
      expect(byKey('call-tichu'), findsNothing);

      await tapButton(tester, 'grand-tichu-no');
      expect(session.sent, [const GrandTichuDecision(false)]);

      await tapButton(tester, 'grand-tichu-yes');
      await tapButton(tester, 'confirm-yes');
      expect(session.sent.last, const GrandTichuDecision(true));

      // The answer is in: the screen waits for the other players.
      session.publish(
        sessionView(
          seatView(
            phase: Phase.grandTichu,
            hand: '2j 5s 7p 9r Tj Qs Ap Dra',
            cardCounts: [8, 8, 8, 8],
            grandTichuDecided: [true, false, true, true],
            calls: [
              TichuCall.grandTichu,
              TichuCall.none,
              TichuCall.none,
              TichuCall.none,
            ],
          ),
        ),
      );
      await tester.pump();
      expect(byKey('grand-tichu-yes'), findsNothing);
      expect(byKey('grand-tichu-no'), findsNothing);
      await tester.pump(Moments.duration);
      expect(textOf(tester, 'prompt'), 'Waiting for the other players');
      expect(textOf(tester, 'seat-0-call'), 'Grand Tichu');
    });

    testWidgets('exchange: 3 cards, each with its target seat', (tester) async {
      final session = await pumpMatch(
        tester,
        seatView(phase: Phase.exchange, hand: fullHand),
      );
      expect(textOf(tester, 'prompt'), 'One card for each player');
      expect(isEnabled(tester, 'give-cards'), isFalse);
      // The slots lie as the seats do: left, partner, right.
      expect(
        tester.getCenter(byKey('slot-3')).dx,
        lessThan(tester.getCenter(byKey('slot-2')).dx),
      );
      expect(
        tester.getCenter(byKey('slot-2')).dx,
        lessThan(tester.getCenter(byKey('slot-1')).dx),
      );
      Card? inSlot(int seat) {
        final faces = tester.widgetList<CardFace>(
          find.descendant(
            of: byKey('slot-$seat'),
            matching: find.byType(CardFace),
          ),
        );
        return faces.isEmpty ? null : faces.single.card;
      }

      // The first card goes to the seat on the left, the next one to the
      // partner, the third one to the seat on the right.
      await tapHandCard(tester, '2j');
      expect(inSlot(3), Card.parse('2j'));
      expect(handCards(tester), isNot(contains('2j')));
      expect(isEnabled(tester, 'give-cards'), isFalse);
      await tapHandCard(tester, 'Ap');
      expect(inSlot(2), Card.parse('Ap'));
      await tapHandCard(tester, '3s');
      expect(inSlot(1), Card.parse('3s'));
      expect(isEnabled(tester, 'give-cards'), isTrue);

      // A tap on a slot gives its card back; the next card goes there.
      await tester.tap(byKey('slot-2'));
      await tester.pump();
      expect(inSlot(2), isNull);
      expect(handCards(tester), contains('Ap'));
      expect(isEnabled(tester, 'give-cards'), isFalse);
      await tapHandCard(tester, 'Dra');
      expect(inSlot(2), Card.dragon);

      // With 3 full slots a tapped card replaces the card of the last slot.
      await tapHandCard(tester, 'Dog');
      expect(inSlot(2), Card.dog);
      expect(handCards(tester), contains('Dra'));
      expect(session.sent, isEmpty);

      // The move names the cards for the next seat in play order (right),
      // the partner and the previous seat (left).
      session.next = (_) => sessionView(
        seatView(
          phase: Phase.exchange,
          hand: fullHand,
          exchanged: [true, false, false, false],
        ),
      );
      await tapButton(tester, 'give-cards');
      expect(session.sent, [ExchangeCards(parseCards('3s Dog 2j'))]);
      expect(byKey('give-cards'), findsNothing);
      expect(byKey('slot-1'), findsNothing);
      expect(textOf(tester, 'prompt'), 'Waiting for the other players');
      expect(handCards(tester), hasLength(14));
    });

    testWidgets('Tichu: the button shows whenever the call is legal', (
      tester,
    ) async {
      // Before the exchange.
      final session = await pumpMatch(
        tester,
        seatView(phase: Phase.exchange, hand: fullHand),
      );
      await tapButton(tester, 'call-tichu');
      await tapButton(tester, 'confirm-yes');
      expect(session.sent, [const CallTichu()]);

      // In the first trick, also when another seat is at turn.
      session.publish(
        sessionView(
          seatView(hand: fullHand, turn: 2, trick: [trickPlay(1, '4j')]),
        ),
      );
      await tester.pump();
      await tapButton(tester, 'call-tichu');
      await tapButton(tester, 'confirm-yes');
      expect(session.sent, hasLength(2));
      expect(session.sent.last, const CallTichu());

      // Not after the call.
      session.publish(
        sessionView(
          seatView(
            hand: fullHand,
            turn: 2,
            trick: [trickPlay(1, '4j')],
            calls: [
              TichuCall.tichu,
              TichuCall.none,
              TichuCall.none,
              TichuCall.none,
            ],
          ),
        ),
      );
      await tester.pump();
      expect(byKey('call-tichu'), findsNothing);

      // Not after the first played card.
      session.publish(
        sessionView(
          seatView(hand: '2j 3s 5s', turn: 2, trick: [trickPlay(1, '4j')]),
        ),
      );
      await tester.pump();
      expect(byKey('call-tichu'), findsNothing);
    });

    testWidgets('play the selected cards', (tester) async {
      final session = await pumpMatch(
        tester,
        seatView(hand: '2j 3s 9j 9s Kp', turn: 0),
      );
      // The player leads: no pass, and no play with no card.
      expect(byKey('pass'), findsNothing);
      expect(isEnabled(tester, 'play'), isFalse);

      await tapHandCard(tester, '9j');
      await tapHandCard(tester, '9s');
      await tapHandCard(tester, 'Kp');
      expect(isRaised(tester, '9j'), isTrue);
      expect(isRaised(tester, 'Kp'), isTrue);
      expect(isRaised(tester, '2j'), isFalse);
      // A second tap takes a card out of the selection.
      await tapHandCard(tester, 'Kp');
      expect(isRaised(tester, 'Kp'), isFalse);
      expect(isEnabled(tester, 'play'), isTrue);

      await tapButton(tester, 'play');
      expect(session.sent, [PlayCards(parseCards('9j 9s'))]);
      expect(find.byType(AlertDialog), findsNothing);

      // The session accepted the move and has not published a view yet:
      // the screen does not show the move as done (AD-6).
      expect(handCards(tester), ['2j', '3s', '9j', '9s', 'Kp']);
      expect(byKey('rejection'), findsNothing);

      session.publish(
        sessionView(
          seatView(
            hand: '2j 3s Kp',
            turn: 1,
            trick: [trickPlay(0, '9j 9s')],
            cardCounts: [3, 14, 14, 14],
          ),
        ),
      );
      await tester.pump();
      expect(handCards(tester), ['2j', '3s', 'Kp']);
      // The play lies in front of the player, as the top play.
      expect(playAtSeat(tester, 0), ['9j', '9s']);
      expect(isTopPlay(tester, 0), isTrue);
      // The turn of another seat: no button.
      expect(byKey('play'), findsNothing);
      expect(byKey('pass'), findsNothing);
    });

    testWidgets('the selection stays when another seat wins a Dragon trick, '
        'and goes at a new round', (tester) async {
      final session = await pumpMatch(
        tester,
        seatView(hand: '2j 9j 9s Kp', turn: 1, trick: [trickPlay(3, 'As')]),
      );
      await tapHandCard(tester, '9j');
      await tapHandCard(tester, '9s');
      // Seat 1 plays the Dragon, all pass, and seat 1 gives the trick away.
      session.publish(
        sessionView(
          seatView(
            phase: Phase.dragonGift,
            hand: '2j 9j 9s Kp',
            turn: 1,
            trick: [trickPlay(3, 'As'), trickPlay(1, 'Dra')],
          ),
        ),
      );
      await tester.pump();
      expect(isRaised(tester, '9j'), isTrue);
      session.publish(sessionView(seatView(hand: '2j 9j 9s Kp', turn: 1)));
      await tester.pump();
      expect(isRaised(tester, '9j'), isTrue);
      expect(isRaised(tester, '9s'), isTrue);

      // The next round deals the same cards again: nothing is selected.
      session.publish(
        sessionView(seatView(hand: '2j 9j 9s Kp', turn: 1, roundIndex: 1)),
      );
      await tester.pump();
      expect(isRaised(tester, '9j'), isFalse);
      expect(isRaised(tester, '9s'), isFalse);
    });

    testWidgets('pass', (tester) async {
      final session = await pumpMatch(
        tester,
        seatView(hand: '2j 3s Kp', turn: 0, trick: [trickPlay(3, 'As')]),
      );
      expect(isEnabled(tester, 'pass'), isTrue);
      await tapButton(tester, 'pass');
      expect(session.sent, [const Pass()]);
    });

    testWidgets('a bomb out of turn is a normal play', (tester) async {
      final session = await pumpMatch(
        tester,
        seatView(hand: '8j 8s 8p 8r Kp', turn: 2, trick: [trickPlay(1, 'As')]),
      );
      expect(byKey('pass'), findsNothing);
      expect(isAtTurn(tester, 2), isTrue);

      await selectHandCards(tester, ['8j', '8s', '8p', '8r']);
      await tapButton(tester, 'play');
      expect(session.sent, [PlayCards(parseCards('8j 8s 8p 8r'))]);
    });

    testWidgets('the Mah Jong: no wish, or a wish from 2 to Ace', (
      tester,
    ) async {
      final session = await pumpMatch(
        tester,
        seatView(hand: 'Mah 2j 3s 4p 5r 9j', turn: 0),
      );

      await tapHandCard(tester, 'Mah');
      await tapButton(tester, 'play');
      expect(find.text('Which card do you wish for?'), findsOneWidget);
      // One button for each rank from 2 to Ace, and one for no wish.
      for (var rank = 2; rank <= Card.aceRank; rank++) {
        expect(byKey('wish-$rank'), findsOneWidget);
      }
      expect(
        find.descendant(of: byKey('wish-14'), matching: find.text('A')),
        findsOneWidget,
      );
      expect(session.sent, isEmpty);
      await tapButton(tester, 'wish-none');
      expect(session.sent, [
        PlayCards([Card.mahJong]),
      ]);

      await tapButton(tester, 'play');
      await tapButton(tester, 'wish-9');
      expect(session.sent.last, PlayCards([Card.mahJong], wish: 9));

      // A straight with the Mah Jong carries the wish too.
      await selectHandCards(tester, ['2j', '3s', '4p', '5r']);
      await tapButton(tester, 'play');
      await tapButton(tester, 'wish-14');
      expect(
        session.sent.last,
        PlayCards(parseCards('Mah 2j 3s 4p 5r'), wish: 14),
      );

      // The player closes the question: no move.
      await tapButton(tester, 'play');
      await tester.tapAt(const Offset(5, 5));
      await tester.pumpAndSettle();
      expect(find.byType(AlertDialog), findsNothing);
      expect(session.sent, hasLength(3));
    });

    testWidgets('no question about a wish for a play that is not legal', (
      tester,
    ) async {
      final session = await pumpMatch(
        tester,
        seatView(hand: 'Mah 2j 9j', turn: 0, trick: [trickPlay(3, 'As')]),
      );
      session.answer = (_) => RejectReason.tooLow;
      await tapHandCard(tester, 'Mah');
      await tapButton(tester, 'play');
      expect(find.byType(AlertDialog), findsNothing);
      expect(session.sent, [
        PlayCards([Card.mahJong]),
      ]);
    });

    testWidgets('the Dragon trick: to the seat on the left or on the '
        'right', (tester) async {
      final session = await pumpMatch(
        tester,
        seatView(
          phase: Phase.dragonGift,
          hand: '3s 5s 7p',
          turn: 0,
          trick: [trickPlay(3, 'As'), trickPlay(0, 'Dra')],
          passes: [1, 2, 3],
          cardCounts: [3, 5, 4, 9],
        ),
      );
      expect(textOf(tester, 'prompt'), 'Who gets the Dragon trick? 25 points');
      expect(
        find.descendant(
          of: byKey('dragon-3'),
          matching: find.text('Give to Left'),
        ),
        findsOneWidget,
      );
      expect(
        find.descendant(
          of: byKey('dragon-1'),
          matching: find.text('Give to Right'),
        ),
        findsOneWidget,
      );
      expect(
        tester.getCenter(byKey('dragon-3')).dx,
        lessThan(tester.getCenter(byKey('dragon-1')).dx),
      );
      // No button for the partner.
      expect(byKey('dragon-2'), findsNothing);
      expect(byKey('play'), findsNothing);

      await tapButton(tester, 'dragon-3');
      expect(session.sent, [const GiveDragonTrick(3)]);
      await tapButton(tester, 'dragon-1');
      expect(session.sent.last, const GiveDragonTrick(1));
    });

    testWidgets('another seat gives the Dragon trick: no button', (
      tester,
    ) async {
      await pumpMatch(
        tester,
        seatView(
          phase: Phase.dragonGift,
          hand: '3s 5s 7p',
          turn: 1,
          trick: [trickPlay(1, 'Dra')],
          passes: [2, 3, 0],
        ),
      );
      expect(byKey('dragon-1'), findsNothing);
      expect(byKey('dragon-3'), findsNothing);
      expect(byKey('prompt'), findsNothing);
    });

    testWidgets('start the next round', (tester) async {
      final session = await pumpMatch(
        tester,
        seatView(
          phase: Phase.roundEnd,
          cardCounts: [0, 0, 3, 0],
          finishOrder: [1, 0, 3],
          result: const RoundResult(
            cardPoints: [35, 65],
            callPoints: [0, 0],
            doubleVictory: false,
          ),
          totals: [35, 65],
          readyForNextRound: [false, true, true, true],
        ),
      );
      session.next = (_) => sessionView(
        seatView(
          phase: Phase.grandTichu,
          hand: '2j 5s 7p 9r Tj Qs Ap Dra',
          cardCounts: [8, 8, 8, 8],
          grandTichuDecided: [false, false, false, false],
          totals: [35, 65],
          roundIndex: 1,
        ),
      );
      await tapButton(tester, 'next-round');
      expect(session.sent, [const StartNextRound()]);
      expect(byKey('result'), findsNothing);
      expect(handCards(tester), hasLength(8));
      expect(find.text('Round 2'), findsOneWidget);
    });

    testWidgets('one move at a time: the buttons wait for the answer of '
        'the session', (tester) async {
      final session = await pumpMatch(
        tester,
        seatView(hand: '2j 3s Kp', turn: 0, trick: [trickPlay(3, '9s')]),
      );
      final hold = Completer<void>();
      session.hold = hold.future;
      await tapHandCard(tester, 'Kp');
      await tester.tap(byKey('play'));
      await tester.pump();
      expect(session.sent, hasLength(1));
      expect(isEnabled(tester, 'play'), isFalse);
      expect(isEnabled(tester, 'pass'), isFalse);

      hold.complete();
      await tester.pumpAndSettle();
      expect(isEnabled(tester, 'play'), isTrue);
      expect(isEnabled(tester, 'pass'), isTrue);
    });
  });

  group('E01-REQ-30 Phoenix with 2 readings', () {
    testWidgets('a full house of 2 pairs and the Phoenix: the screen asks, '
        'and the higher reading is the default', (tester) async {
      final session = await pumpMatch(
        tester,
        seatView(hand: '5j 5s 9j 9s Kp Phx', turn: 0),
      );
      final cards = ['5j', '5s', '9j', '9s', 'Phx'];
      await selectHandCards(tester, cards);

      await tapButton(tester, 'play');
      expect(find.text('What does the Phoenix stand for?'), findsOneWidget);
      expect(
        find.descendant(
          of: byKey('phoenix-higher'),
          matching: find.text('Phoenix as 9'),
        ),
        findsOneWidget,
      );
      expect(
        find.descendant(
          of: byKey('phoenix-lower'),
          matching: find.text('Phoenix as 5'),
        ),
        findsOneWidget,
      );
      expect(session.sent, isEmpty);
      // The higher reading has the focus: the enter key takes it.
      expect(
        tester.widget<FilledButton>(byKey('phoenix-higher')).autofocus,
        isTrue,
      );
      await tester.sendKeyEvent(LogicalKeyboardKey.enter);
      await tester.pumpAndSettle();
      expect(session.sent, [PlayCards(parseCards('5j 5s 9j 9s Phx'))]);
      expect((session.sent.single as PlayCards).phoenixAs, isNull);

      await tapButton(tester, 'play');
      await tapButton(tester, 'phoenix-higher');
      expect(session.sent.last, PlayCards(parseCards('5j 5s 9j 9s Phx')));

      await tapButton(tester, 'play');
      await tapButton(tester, 'phoenix-lower');
      expect(
        session.sent.last,
        PlayCards(parseCards('5j 5s 9j 9s Phx'), phoenixAs: 5),
      );

      // The player closes the question: no move.
      await tapButton(tester, 'play');
      await tester.tapAt(const Offset(5, 5));
      await tester.pumpAndSettle();
      expect(session.sent, hasLength(3));
    });

    testWidgets('a straight with the Phoenix at an end: top or bottom', (
      tester,
    ) async {
      final session = await pumpMatch(
        tester,
        seatView(hand: '4j 5s 6p 7r Kp Phx', turn: 0),
      );
      await selectHandCards(tester, ['4j', '5s', '6p', '7r', 'Phx']);
      await tapButton(tester, 'play');
      expect(
        find.descendant(
          of: byKey('phoenix-higher'),
          matching: find.text('Phoenix as 8'),
        ),
        findsOneWidget,
      );
      await tapButton(tester, 'phoenix-lower');
      expect(session.sent, [
        PlayCards(parseCards('4j 5s 6p 7r Phx'), phoenixAs: 3),
      ]);
    });

    testWidgets('a straight with the Mah Jong and the Phoenix: the reading '
        'and then the wish', (tester) async {
      final session = await pumpMatch(
        tester,
        seatView(hand: 'Mah 2j 3s 4p Kp Phx', turn: 0),
      );
      await selectHandCards(tester, ['Mah', '2j', '3s', '4p', 'Phx']);
      await tapButton(tester, 'play');
      // The Phoenix cannot stand below the Mah Jong: one reading, so the
      // screen asks for the wish only.
      expect(byKey('phoenix-higher'), findsNothing);
      await tapButton(tester, 'wish-7');
      expect(session.sent, [
        PlayCards(parseCards('Mah 2j 3s 4p Phx'), wish: 7),
      ]);
    });

    testWidgets('no question for cards with one reading', (tester) async {
      final session = await pumpMatch(
        tester,
        seatView(hand: '5j 5s 9j Kp Phx', turn: 0),
      );
      // A pair with the Phoenix.
      await tapHandCard(tester, '9j');
      await tapHandCard(tester, 'Phx');
      await tapButton(tester, 'play');
      expect(find.byType(AlertDialog), findsNothing);
      expect(session.sent, [PlayCards(parseCards('9j Phx'))]);

      // A triple with the Phoenix.
      await tapHandCard(tester, '9j');
      await tapHandCard(tester, '5j');
      await tapHandCard(tester, '5s');
      await tapButton(tester, 'play');
      expect(find.byType(AlertDialog), findsNothing);
      expect(session.sent.last, PlayCards(parseCards('5j 5s Phx')));
    });
  });

  group('E01-REQ-31 rejected move', () {
    testWidgets('a pair of 9 on a pair of 10: the screen shows the reason, '
        'the hand and the selection stay', (tester) async {
      final session = await pumpMatch(
        tester,
        seatView(
          hand: '2j 9j 9s Kp',
          turn: 0,
          trick: [trickPlay(3, 'Tj Ts')],
          cardCounts: [4, 14, 14, 12],
        ),
      );
      session.answer = (_) => RejectReason.tooLow;
      await tapHandCard(tester, '9j');
      await tapHandCard(tester, '9s');
      expect(byKey('rejection'), findsNothing);

      await tapButton(tester, 'play');

      expect(session.sent, [PlayCards(parseCards('9j 9s'))]);
      expect(textOf(tester, 'rejection'), en.rejectTooLow);
      expect(
        textOf(tester, 'rejection'),
        'Too low: the combination must be higher than the one on the table.',
      );
      expect(handCards(tester), ['2j', '9j', '9s', 'Kp']);
      expect(isRaised(tester, '9j'), isTrue);
      expect(isRaised(tester, '9s'), isTrue);
      expect(isRaised(tester, 'Kp'), isFalse);
      expect(isEnabled(tester, 'play'), isTrue);

      // The reason goes away with the next action of the player.
      await tapHandCard(tester, '9j');
      expect(byKey('rejection'), findsNothing);
    });

    for (final (locale, l10n) in [('en', en), ('de', de)]) {
      testWidgets('every reason shows its text ($locale)', (tester) async {
        final session = await pumpMatch(
          tester,
          seatView(hand: '2j 9j 9s Kp', turn: 0, trick: [trickPlay(3, 'Ts')]),
          locale: Locale(locale),
        );
        await tapHandCard(tester, '9j');
        for (final reason in RejectReason.values) {
          session.answer = (_) => reason;
          await tapButton(tester, 'play');
          expect(
            textOf(tester, 'rejection'),
            rejectReasonText(l10n, reason),
            reason: reason.name,
          );
        }
        expect(session.sent, hasLength(RejectReason.values.length));
      });
    }

    testWidgets('a rejected pass and a rejected Tichu call show the '
        'reason too', (tester) async {
      final session = await pumpMatch(
        tester,
        seatView(hand: fullHand, turn: 0, trick: [trickPlay(3, '4s')]),
      );
      session.answer = (_) => RejectReason.mustFulfilWish;
      await tapButton(tester, 'pass');
      expect(textOf(tester, 'rejection'), en.rejectMustFulfilWish);
      session.answer = (_) => RejectReason.tichuTooLate;
      await tapButton(tester, 'call-tichu');
      await tapButton(tester, 'confirm-yes');
      expect(textOf(tester, 'rejection'), en.rejectTichuTooLate);
    });
  });

  group('E05-REQ-29 bot information', () {
    for (final (language, level, information) in [
      (
        'en',
        'Bot, level Random.',
        'It sees only what a player in this seat sees.',
      ),
      (
        'de',
        'Bot, Stufe Zufall.',
        'Er sieht nur, was ein Spieler auf diesem Platz sieht.',
      ),
    ]) {
      testWidgets('a tap on a seat shows the level of its bot and what it may '
          'know (INV-2); a tap anywhere closes it ($language)', (tester) async {
        final session = await pumpMatch(
          tester,
          seatView(hand: fullHand, turn: 1),
          locale: Locale(language),
        );
        for (final seat in [1, 2, 3]) {
          final sheet = byKey('seat-$seat-information');
          expect(sheet, findsNothing);
          await tester.tap(byKey('seat-$seat-name'));
          await tester.pumpAndSettle();
          expect(
            find.descendant(
              of: sheet,
              matching: find.text('$level $information'),
            ),
            findsOneWidget,
          );
          await tester.tapAt(const Offset(300, 200));
          await tester.pumpAndSettle();
          expect(sheet, findsNothing);
        }
        expect(session.sent, isEmpty);
      });
    }
  });

  group('E01-REQ-34 result', () {
    testWidgets('the end of the match: the winning team, both totals and '
        'the way back to the home screen', (tester) async {
      final session = await pumpMatch(
        tester,
        seatView(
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
        ),
      );
      expect(textOf(tester, 'winner'), 'Your team wins the match');
      expect(textOf(tester, 'total-own'), '1040');
      expect(textOf(tester, 'total-other'), '615');
      // The result of the last round.
      expect(textOf(tester, 'card-points-own'), '200');
      expect(textOf(tester, 'card-points-other'), '0');
      expect(textOf(tester, 'call-points-own'), '100');
      expect(textOf(tester, 'call-points-other'), '\u2212200');
      expect(textOf(tester, 'round-own'), '300');
      expect(textOf(tester, 'round-other'), '\u2212200');
      expect(textOf(tester, 'double-victory'), 'Double victory for your team');
      expect(textOf(tester, 'call-result-0'), 'You: Tichu made');
      expect(textOf(tester, 'call-result-3'), 'Left: Grand Tichu failed');
      // No next round, no hand, no move.
      expect(byKey('next-round'), findsNothing);
      expect(byKey('hand'), findsNothing);
      expect(byKey('play'), findsNothing);

      await tapButton(tester, 'back-home');
      expect(find.byType(MatchScreen), findsNothing);
      expect(byKey('new-match'), findsOneWidget);
      expect(session.disposed, isTrue);
      expect(session.sent, isEmpty);
    });

    testWidgets('the other team wins', (tester) async {
      await pumpMatch(
        tester,
        seatView(
          phase: Phase.matchEnd,
          cardCounts: [4, 0, 0, 0],
          finishOrder: [1, 2, 3],
          result: const RoundResult(
            cardPoints: [20, 80],
            callPoints: [0, 0],
            doubleVictory: false,
          ),
          totals: [870, 1005],
        ),
      );
      expect(textOf(tester, 'winner'), 'The opponents win the match');
      expect(textOf(tester, 'total-own'), '870');
      expect(textOf(tester, 'total-other'), '1005');
      expect(byKey('double-victory'), findsNothing);
    });

    testWidgets('the end of a round: points, calls made and failed, and '
        '"Next round"', (tester) async {
      await pumpMatch(
        tester,
        seatView(
          phase: Phase.roundEnd,
          cardCounts: [0, 0, 3, 0],
          finishOrder: [1, 0, 3],
          calls: [
            TichuCall.tichu,
            TichuCall.tichu,
            TichuCall.grandTichu,
            TichuCall.none,
          ],
          result: const RoundResult(
            cardPoints: [35, 65],
            callPoints: [-300, 100],
            doubleVictory: false,
          ),
          totals: [-265, 165],
          roundIndex: 2,
        ),
      );
      expect(find.text('Round 3'), findsOneWidget);
      expect(byKey('winner'), findsNothing);
      expect(textOf(tester, 'card-points-own'), '35');
      expect(textOf(tester, 'card-points-other'), '65');
      expect(textOf(tester, 'round-own'), '\u2212265');
      expect(textOf(tester, 'round-other'), '165');
      expect(textOf(tester, 'total-own'), '\u2212265');
      expect(textOf(tester, 'total-other'), '165');
      expect(textOf(tester, 'call-result-0'), 'You: Tichu failed');
      expect(textOf(tester, 'call-result-1'), 'Right: Tichu made');
      expect(textOf(tester, 'call-result-2'), 'Partner: Grand Tichu failed');
      expect(byKey('call-result-3'), findsNothing);
      expect(byKey('double-victory'), findsNothing);
      expect(byKey('next-round'), findsOneWidget);
      expect(byKey('play-again'), findsNothing);
    });

    testWidgets('a double victory of the other team', (tester) async {
      await pumpMatch(
        tester,
        seatView(
          phase: Phase.roundEnd,
          cardCounts: [4, 0, 6, 0],
          finishOrder: [3, 1],
          result: const RoundResult(
            cardPoints: [0, 200],
            callPoints: [0, 0],
            doubleVictory: true,
          ),
          totals: [0, 200],
          readyForNextRound: [true, false, true, true],
        ),
      );
      expect(
        textOf(tester, 'double-victory'),
        'Double victory for the opponents',
      );
      // The player is ready and waits for the others.
      expect(byKey('next-round'), findsNothing);
      expect(find.text('Waiting for the other players'), findsOneWidget);
    });
  });

  group('E01-REQ-35 phone language', () {
    final view = seatView(
      hand: fullHand,
      turn: 0,
      trick: [trickPlay(3, '4s')],
      calls: [
        TichuCall.none,
        TichuCall.grandTichu,
        TichuCall.none,
        TichuCall.none,
      ],
      wish: 11,
      totals: [100, 200],
    );

    testWidgets('German texts on a phone set to German', (tester) async {
      await pumpMatch(tester, view, locale: const Locale('de'));
      expect(labelOf(tester, 'seat-1-name'), 'Rechts');
      expect(labelOf(tester, 'seat-3-name'), 'Links');
      expect(labelOf(tester, 'seat-1-count'), '14 Karten');
      expect(textOf(tester, 'seat-1-call'), 'Grosses Tichu');
      expect(isAtTurn(tester, 0), isTrue);
      expect(textOf(tester, 'score-totals'), '100 : 200');
      expect(await targetText(tester), 'Ziel 1000');
      // The Jack is "B" (Bube) on a German card.
      expect(textOf(tester, 'score-wish'), 'Wunsch: B');
      expect(find.text('Spielen'), findsOneWidget);
      expect(find.text('Passen'), findsOneWidget);
      expect(find.text('Tichu'), findsOneWidget);
      expect(find.text('Play'), findsNothing);
    });

    testWidgets('German texts for a phone set to Swiss German', (tester) async {
      await pumpMatch(tester, view, locale: const Locale('de', 'CH'));
      expect(find.text('Spielen'), findsOneWidget);
    });

    testWidgets('English texts on a phone set to French', (tester) async {
      await pumpMatch(tester, view, locale: const Locale('fr'));
      expect(labelOf(tester, 'seat-1-count'), '14 cards');
      expect(textOf(tester, 'score-wish'), 'Wish: J');
      expect(find.text('Play'), findsOneWidget);
      expect(find.text('Pass'), findsOneWidget);
      expect(find.text('Spielen'), findsNothing);
    });

    testWidgets('the first language of the phone decides', (tester) async {
      Future<void> pumpHome(List<Locale> locales) async {
        tester.platformDispatcher.localesTestValue = locales;
        addTearDown(tester.platformDispatcher.clearLocalesTestValue);
        await tester.pumpWidget(
          TichuApp(
            key: ValueKey(locales),
            newSession: (_, _) => throw StateError('not tapped'),
            storage: MemoryStorage(),
          ),
        );
        await tester.pumpAndSettle();
      }

      // French first, German second: every other phone is English.
      await pumpHome(const [Locale('fr'), Locale('de')]);
      expect(find.text('New match'), findsOneWidget);
      await pumpHome(const [Locale('de', 'CH'), Locale('en')]);
      expect(find.text('Neue Partie'), findsOneWidget);
      await pumpHome(const [Locale('en', 'GB'), Locale('de')]);
      expect(find.text('New match'), findsOneWidget);
    });

    testWidgets('the home screen follows the phone language', (tester) async {
      Future<void> pumpHome(Locale locale) async {
        await tester.pumpWidget(
          TichuApp(
            key: ValueKey(locale),
            locale: locale,
            newSession: (_, _) => throw StateError('not tapped'),
            storage: MemoryStorage(),
          ),
        );
        await tester.pumpAndSettle();
      }

      await pumpHome(const Locale('de'));
      expect(find.text('Neue Partie'), findsOneWidget);
      await pumpHome(const Locale('fr'));
      expect(find.text('New match'), findsOneWidget);
      await pumpHome(const Locale('en'));
      expect(find.text('New match'), findsOneWidget);
    });
  });

  group('a match that stops on an error', () {
    testWidgets('the screen says so, and no move is offered', (tester) async {
      final session = await pumpMatch(
        tester,
        seatView(hand: '2j 9j 9s Kp', turn: 0, trick: [trickPlay(3, '5s')]),
      );
      expect(byKey('failure'), findsNothing);
      expect(isEnabled(tester, 'pass'), isTrue);

      session.fail(StateError('boom'));
      await tester.pump();
      expect(
        textOf(tester, 'failure'),
        'The match stopped because of an error in the app.',
      );
      expect(find.textContaining('boom'), findsOneWidget);
      expect(byKey('pass'), findsNothing);
      expect(byKey('play'), findsNothing);
      // The way back to the home screen stays.
      await leaveMatch(tester);
      expect(byKey('new-match'), findsOneWidget);
    });
  });

  group('E03-REQ-45 the match of a Bluetooth table', () {
    const closed = TableClosed(TableClosedReason.endedByHost);
    const lost = TableClosed(TableClosedReason.lost);
    final playing = seatView(
      hand: '2j 9j 9s Kp',
      turn: 0,
      trick: [trickPlay(3, '5s')],
    );
    final matchEnd = seatView(
      phase: Phase.matchEnd,
      cardCounts: [0, 5, 0, 7],
      finishOrder: [0, 2],
      result: const RoundResult(
        cardPoints: [200, 0],
        callPoints: [0, 0],
        doubleVictory: true,
      ),
      totals: [1040, 615],
      roundIndex: 7,
    );
    final roundEnd = seatView(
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

    testWidgets('a match screen with no "Play again": the match result has '
        'the way home and no "Play again"', (tester) async {
      await pumpTableMatch(tester, matchEnd);
      expect(textOf(tester, 'winner'), 'Your team wins the match');
      expect(textOf(tester, 'total-own'), '1040');
      expect(byKey('play-again'), findsNothing);
      expect(find.text('Play again'), findsNothing);
      expect(byKey('back-home'), findsOneWidget);
      expect(tester.takeException(), isNull);

      await tapButton(tester, 'back-home');
      expect(find.byType(MatchScreen), findsNothing);
      expect(byKey('home'), findsOneWidget);
    });

    testWidgets('the round result of such a match is the one of every '
        'match', (tester) async {
      await pumpTableMatch(tester, roundEnd);
      expect(byKey('next-round'), findsOneWidget);
      expect(byKey('back-home'), findsOneWidget);
      expect(byKey('play-again'), findsNothing);
    });

    testWidgets('the host has closed the table during a round: the screen '
        'says so with a button home, shows no raw error and offers no '
        'move', (tester) async {
      final session = await pumpTableMatch(tester, playing);
      expect(isEnabled(tester, 'pass'), isTrue);

      session.fail(closed);
      await tester.pump();

      expect(textOf(tester, 'failure'), 'The host has closed the table.');
      expect(find.textContaining('TableClosed'), findsNothing);
      expect(find.textContaining('endedByHost'), findsNothing);
      expect(find.textContaining('error'), findsNothing);
      expect(byKey('pass'), findsNothing);
      expect(byKey('play'), findsNothing);
      expect(find.text('Home'), findsOneWidget);
      expect(tester.takeException(), isNull);

      await tapButton(tester, 'failure-home');
      expect(find.byType(MatchScreen), findsNothing);
      expect(byKey('home'), findsOneWidget);
      expect(session.disposed, isTrue);
    });

    testWidgets('a table that is lost has its own text', (tester) async {
      final session = await pumpTableMatch(tester, playing);
      session.fail(lost);
      await tester.pump();
      expect(
        textOf(tester, 'failure'),
        'The link to the table was lost. The match has ended.',
      );
      expect(find.textContaining('TableClosed'), findsNothing);
      expect(byKey('failure-home'), findsOneWidget);
    });

    testWidgets('INV-7: both texts and the button are German on a German '
        'phone', (tester) async {
      final session = await pumpTableMatch(
        tester,
        playing,
        locale: const Locale('de'),
      );
      session.fail(closed);
      await tester.pump();
      expect(
        textOf(tester, 'failure'),
        'Der Gastgeber hat den Tisch geschlossen.',
      );
      expect(find.text('Zum Start'), findsOneWidget);
      session.fail(lost);
      await tester.pump();
      expect(
        textOf(tester, 'failure'),
        'Die Verbindung zum Tisch ist verloren gegangen. Die Partie ist '
        'beendet.',
      );
    });

    testWidgets('the host goes home from the match result: the result '
        'stays, nothing covers it, and the way home works', (tester) async {
      final session = await pumpTableMatch(tester, matchEnd);
      session.fail(closed);
      await tester.pump();

      expect(textOf(tester, 'winner'), 'Your team wins the match');
      expect(textOf(tester, 'total-other'), '615');
      expect(byKey('failure'), findsNothing);
      expect(byKey('failure-home'), findsNothing);
      await tapButton(tester, 'back-home');
      expect(byKey('home'), findsOneWidget);
    });

    testWidgets('the host closes the table while a round result shows: no '
        '"Next round" that leads nowhere, but the text and the button '
        'home', (tester) async {
      final session = await pumpTableMatch(tester, roundEnd);
      expect(byKey('next-round'), findsOneWidget);
      session.fail(closed);
      await tester.pump();

      expect(byKey('next-round'), findsNothing);
      expect(textOf(tester, 'failure'), 'The host has closed the table.');
      expect(tester.takeException(), isNull);
      await tapButton(tester, 'failure-home');
      expect(byKey('home'), findsOneWidget);
    });

    testWidgets('an error of another kind keeps its text for a bug report, '
        'with no button', (tester) async {
      final session = await pumpTableMatch(tester, playing);
      session.fail(const FormatException('a bad snapshot'));
      await tester.pump();
      expect(
        textOf(tester, 'failure'),
        'The match stopped because of an error in the app.',
      );
      expect(find.textContaining('a bad snapshot'), findsOneWidget);
      expect(byKey('failure-home'), findsNothing);
    });

    testWidgets('E03-REQ-46, INV-2: a tap on a bot seat on the phone of a '
        'joiner names the level and what the bot may know, from the bot '
        'specification of the host', (tester) async {
      await pumpTableMatch(tester, playing);
      // The other player has the name that the host sent.
      expect(labelOf(tester, 'seat-2-name'), 'Berta');

      await tester.tap(byKey('seat-3'));
      await tester.pumpAndSettle();
      expect(
        find.descendant(
          of: byKey('seat-3-information'),
          matching: find.text(
            'Bot, level Search. It sees only what a player in this seat sees.',
          ),
        ),
        findsOneWidget,
      );
      await tester.tapAt(const Offset(400, 300));
      await tester.pumpAndSettle();

      await tester.tap(byKey('seat-1'));
      await tester.pumpAndSettle();
      expect(
        find.descendant(
          of: byKey('seat-1-information'),
          matching: find.text(
            'Bot, level Rules. It sees only what a player in this seat sees.',
          ),
        ),
        findsOneWidget,
      );
    });
  });

  tableGroups();

  group('leaving the match', () {
    testWidgets('the player leaves with no question, and the session is '
        'disposed (E01-REQ-38)', (tester) async {
      final session = await pumpMatch(
        tester,
        seatView(hand: fullHand, turn: 1),
      );
      await leaveMatch(tester);
      // The match is saved, so the app does not ask.
      expect(find.byType(AlertDialog), findsNothing);
      expect(find.byType(MatchScreen), findsNothing);
      expect(byKey('new-match'), findsOneWidget);
      expect(session.disposed, isTrue);
    });

    testWidgets('the back button of the phone leaves the match the same '
        'way', (tester) async {
      final session = await pumpMatch(
        tester,
        seatView(hand: fullHand, turn: 1),
      );
      expect(session.disposed, isFalse);
      await tester.binding.handlePopRoute();
      await tester.pumpAndSettle();
      expect(find.byType(AlertDialog), findsNothing);
      expect(find.byType(MatchScreen), findsNothing);
      expect(byKey('new-match'), findsOneWidget);
      expect(session.disposed, isTrue);
    });
  });
}

/// The match screen with a table (story 5 of E03).
void tableGroups() {
  const waits = [
    HumanHolder('Berta'),
    HumanHolder('Anna', waiting: true),
    BotHolder(BotSpec(botId: 'heuristic', level: 1, seed: 2)),
    BotHolder(BotSpec(botId: 'heuristic', level: 1, seed: 3)),
  ];
  const back = [HumanHolder('Berta'), HumanHolder('Anna'), ...tableBots];
  const standIn = [
    HumanHolder('Berta'),
    BotHolder(
      BotSpec(botId: 'heuristic', level: 1, seed: 1),
      standInFor: 'Anna',
    ),
    ...tableBots,
  ];
  final others = seatView(hand: fullHand, turn: 1);
  const result = RoundResult(
    cardPoints: [35, 65],
    callPoints: [0, 0],
    doubleVictory: false,
  );
  SeatView roundEnd({List<bool> ready = const [false, false, true, true]}) =>
      seatView(
        phase: Phase.roundEnd,
        cardCounts: [0, 0, 3, 0],
        finishOrder: [1, 0, 3],
        result: result,
        totals: [35, 65],
        readyForNextRound: ready,
      );
  final matchEnd = seatView(
    phase: Phase.matchEnd,
    cardCounts: [0, 0, 3, 0],
    finishOrder: [1, 0, 3],
    result: result,
    totals: [1035, 65],
  );

  group('E03-REQ-49 a seat waits for its player', () {
    testWidgets('the seat shows the name and "waits", until the player is '
        'back; the place of a finished seat stays', (tester) async {
      final session = await pumpTableMatch(
        tester,
        seatView(hand: fullHand, turn: 0, passes: [1]),
        holders: waits,
        table: FakeMatchTable(),
      );
      expect(labelOf(tester, 'seat-1-name'), 'Anna');
      expect(textOf(tester, 'seat-1-waits'), 'waits');
      // "waits" wins over "passes".
      expect(byKey('passed-seat-1'), findsNothing);
      expect(byKey('seat-2-waits'), findsNothing);
      // The table waits for the player of this phone, not for Anna.
      expect(byKey('table-waits-for'), findsNothing);

      session.publish(
        sessionView(
          seatView(hand: fullHand, turn: 0, finishOrder: [1]),
          holders: waits,
        ),
      );
      await tester.pump();
      expect(byKey('seat-1-waits'), findsNothing);
      expect(byKey('seat-1-place'), findsOneWidget);

      session.publish(sessionView(others, holders: back));
      await tester.pump();
      expect(byKey('seat-1-waits'), findsNothing);
      expect(byKey('table-waits-for'), findsNothing);
    });

    final grand = seatView(
      phase: Phase.grandTichu,
      hand: '2j 5s 7p 9r Tj Qs Ap Dra',
      cardCounts: [8, 8, 8, 8],
      grandTichuDecided: [true, false, true, true],
    );
    final exchange = seatView(
      phase: Phase.exchange,
      hand: fullHand,
      exchanged: [true, false, true, true],
    );
    for (final (what, view) in [
      ('the turn', others),
      (
        'a trick with the turn',
        seatView(hand: fullHand, turn: 1, trick: [trickPlay(3, '5s')]),
      ),
      ('a Grand Tichu answer', grand),
      (
        'a Grand Tichu answer of both',
        seatView(
          phase: Phase.grandTichu,
          hand: '2j 5s 7p 9r Tj Qs Ap Dra',
          cardCounts: [8, 8, 8, 8],
          grandTichuDecided: [false, false, true, true],
        ),
      ),
      ('an exchange', exchange),
      ('an exchange of both', seatView(phase: Phase.exchange, hand: fullHand)),
      ('a round result', roundEnd()),
    ]) {
      testWidgets('the table waits for $what of the seat: every phone reads '
          'one line with the name, and the host player what to '
          'tap', (tester) async {
        final joiner = await pumpTableMatch(
          tester,
          view,
          holders: waits,
          table: FakeMatchTable(),
        );
        expect(textOf(tester, 'table-waits-for'), 'The table waits for Anna.');
        expect(byKey('table-seat-bot-hint'), findsNothing);
        expect(byKey('table-seat-bot'), findsNothing);
        expect(find.text('Waiting for the other players'), findsNothing);
        joiner.publish(sessionView(view, holders: back));
        await tester.pump();
        expect(byKey('table-waits-for'), findsNothing);

        await pumpTableMatch(
          tester,
          view,
          holders: waits,
          table: FakeMatchTable(isHost: true),
        );
        expect(textOf(tester, 'table-waits-for'), 'The table waits for Anna.');
        if (view.phase == Phase.roundEnd) {
          // The result covers the seats.
          expect(byKey('table-seat-bot'), findsOneWidget);
        } else {
          expect(
            textOf(tester, 'table-seat-bot-hint'),
            'Tap the name to seat a bot.',
          );
        }
      });
    }

    testWidgets('the phone has no link: one line, until the link is back or '
        'the table is lost', (tester) async {
      final table = FakeMatchTable();
      final session = await pumpTableMatch(
        tester,
        others,
        holders: waits,
        table: table,
      );
      expect(byKey('table-no-link'), findsNothing);
      table
        ..linked = false
        ..changed();
      await tester.pump();
      expect(
        textOf(tester, 'table-no-link'),
        'No link to the table. The phone tries again.',
      );
      // One line at a time: this phone does not know who is away now.
      expect(byKey('table-waits-for'), findsNothing);
      table
        ..linked = true
        ..changed();
      await tester.pump();
      expect(byKey('table-no-link'), findsNothing);

      table.linked = false;
      session.fail(const TableClosed(TableClosedReason.lost));
      await tester.pump();
      expect(byKey('table-no-link'), findsNothing);
      expect(byKey('failure'), findsOneWidget);
    });

    testWidgets('the phone has no link while a round result shows: the same '
        'line', (tester) async {
      await pumpTableMatch(
        tester,
        roundEnd(),
        holders: waits,
        table: FakeMatchTable(linked: false),
      );
      expect(byKey('table-no-link'), findsOneWidget);
      expect(byKey('table-waits-for'), findsNothing);
    });
  });

  group('E03-REQ-56 a stand-in bot', () {
    testWidgets('the host player taps the waiting seat: the sheet names the '
        'player and each level; a tap closes the sheet and seats the '
        'bot', (tester) async {
      final table = FakeMatchTable(isHost: true);
      await pumpTableMatch(tester, others, holders: waits, table: table);
      await tapButton(tester, 'seat-1');
      final sheet = byKey('seat-1-information');
      for (final text in [
        'Anna',
        'The seat waits for its player.',
        'Random',
        'Rules',
        'Search',
        'Search, strong',
      ]) {
        expect(
          find.descendant(of: sheet, matching: find.text(text)),
          findsOneWidget,
          reason: text,
        );
      }
      expect(find.byType(FilledButton), findsNothing);
      expect(table.done, isEmpty);

      await tapButton(tester, 'stand-in-2');
      expect(sheet, findsNothing);
      expect(table.done, [(1, appBotLevels[2])]);
    });

    testWidgets('a tap beside the sheet seats no bot', (tester) async {
      final table = FakeMatchTable(isHost: true);
      await pumpTableMatch(tester, others, holders: waits, table: table);
      await tapButton(tester, 'seat-1');
      await tester.tapAt(const Offset(20, 340));
      await tester.pumpAndSettle();
      expect(byKey('seat-1-information'), findsNothing);
      expect(table.done, isEmpty);
    });

    testWidgets('a joiner gets the sheet with no button; so does the host '
        'player for a seat that does not wait', (tester) async {
      await pumpTableMatch(
        tester,
        others,
        holders: waits,
        table: FakeMatchTable(),
      );
      await tapButton(tester, 'seat-1');
      expect(textOf(tester, 'seat-1-away'), 'The seat waits for its player.');
      expect(byKey('stand-in-0'), findsNothing);

      await pumpTableMatch(
        tester,
        others,
        holders: back,
        table: FakeMatchTable(isHost: true),
      );
      for (final seat in [1, 2]) {
        await tapButton(tester, 'seat-$seat');
        expect(byKey('seat-$seat-information'), findsOneWidget);
        expect(byKey('seat-$seat-away'), findsNothing);
        expect(byKey('stand-in-0'), findsNothing);
        await tester.tapAt(const Offset(20, 340));
        await tester.pumpAndSettle();
      }
    });

    testWidgets('while a round result covers the seats, the host player '
        'reaches the sheet from the button "Seat a bot"', (tester) async {
      final table = FakeMatchTable(isHost: true);
      await pumpTableMatch(tester, roundEnd(), holders: waits, table: table);
      expect(find.text('Seat a bot'), findsOneWidget);
      await tapButton(tester, 'table-seat-bot');
      await tapButton(tester, 'stand-in-1');
      expect(table.done, [(1, appBotLevels[1])]);
    });

    testWidgets('E03-REQ-50: the seat of a stand-in bot shows "Bot for '
        'Anna", and its sheet the level and the information '
        '(INV-2)', (tester) async {
      final session = await pumpTableMatch(
        tester,
        others,
        holders: standIn,
        table: FakeMatchTable(isHost: true),
      );
      expect(labelOf(tester, 'seat-1-name'), 'Bot for Anna, at turn');
      expect(byKey('seat-1-waits'), findsNothing);
      expect(byKey('table-waits-for'), findsNothing);
      await tapButton(tester, 'seat-1');
      final sheet = byKey('seat-1-information');
      expect(
        find.descendant(of: sheet, matching: find.text('Bot for Anna')),
        findsOneWidget,
      );
      expect(
        find.descendant(
          of: sheet,
          matching: find.text(
            'Bot, level Rules. It sees only what a player in this seat sees.',
          ),
        ),
        findsOneWidget,
      );
      await tester.tapAt(const Offset(20, 340));
      await tester.pumpAndSettle();
      session.publish(sessionView(others, holders: back));
      await tester.pump();
      expect(labelOf(tester, 'seat-1-name'), 'Anna, at turn');
    });
  });

  group('E03-REQ-57 a player waits for a seat', () {
    const carl = TablePlayer(id: 'c', name: 'Carl');
    const dora = TablePlayer(id: 'd', name: 'Dora');

    testWidgets('the round result of the host names the oldest player; the '
        'sheet lists the bot seats with no stand-in, and a tap gives the '
        'seat', (tester) async {
      final table = FakeMatchTable(isHost: true);
      await pumpTableMatch(tester, roundEnd(), holders: standIn, table: table);
      expect(byKey('table-give-seat'), findsNothing);
      table
        ..waitingPlayers = [carl, dora]
        ..changed();
      await tester.pump();
      expect(textOf(tester, 'table-player-waits'), 'Carl waits for a seat.');
      expect(find.textContaining('Dora'), findsNothing);
      expect(tester.widget(byKey('table-give-seat')), isA<OutlinedButton>());

      await tapButton(tester, 'table-give-seat');
      expect(textOf(tester, 'give-seat-title'), 'Which seat for Carl?');
      expect(byKey('give-seat-0'), findsNothing);
      expect(byKey('give-seat-1'), findsNothing);
      expect(find.text('Partner: Rules'), findsOneWidget);
      expect(find.text('Left: Rules'), findsOneWidget);
      expect(table.done, isEmpty);
      await tapButton(tester, 'give-seat-3');
      expect(byKey('give-seat-sheet'), findsNothing);
      expect(table.done, [('c', 3)]);
    });

    testWidgets('a tap beside the sheet gives no seat, and the sheet, which '
        'asks, has no cross', (tester) async {
      final table = FakeMatchTable(isHost: true, waitingPlayers: [carl]);
      await pumpTableMatch(tester, roundEnd(), holders: back, table: table);
      await tapButton(tester, 'table-give-seat');
      expect(byKey('give-seat-sheet'), findsOneWidget);
      expect(find.byIcon(Icons.close), findsNothing);
      await tester.tapAt(const Offset(5, 5));
      await tester.pumpAndSettle();
      expect(byKey('give-seat-sheet'), findsNothing);
      expect(table.done, isEmpty);
    });

    testWidgets('no line and no button in the other phases', (tester) async {
      for (final view in [others, matchEnd]) {
        await pumpTableMatch(
          tester,
          view,
          holders: back,
          table: FakeMatchTable(isHost: true, waitingPlayers: [carl]),
        );
        expect(byKey('table-player-waits'), findsNothing);
        expect(byKey('table-give-seat'), findsNothing);
      }
    });

    testWidgets('no bot of the table is left: the line has no '
        'button', (tester) async {
      await pumpTableMatch(
        tester,
        roundEnd(),
        holders: const [
          HumanHolder('Berta'),
          HumanHolder('Anna'),
          HumanHolder('Emil'),
          HumanHolder('Fritz'),
        ],
        table: FakeMatchTable(isHost: true, waitingPlayers: [carl]),
      );
      expect(byKey('table-player-waits'), findsOneWidget);
      expect(byKey('table-give-seat'), findsNothing);
    });
  });

  group('E03-REQ-53 the question before a leave', () {
    for (final (host, title, yes) in [
      (true, 'End the table for all players?', 'End the table'),
      (false, 'Leave the table?', 'Leave'),
    ]) {
      testWidgets('${host ? 'host' : 'joiner'}: the menu, the back button '
          'and "Home" of a round result ask; "Stay" changes nothing', (
        tester,
      ) async {
        final session = await pumpTableMatch(
          tester,
          others,
          holders: back,
          table: FakeMatchTable(isHost: host),
        );
        Future<void> stay() async {
          await tester.pumpAndSettle();
          expect(find.text(title), findsOneWidget);
          expect(
            find.textContaining('You can come back'),
            host ? findsNothing : findsOneWidget,
          );
          // "Stay" is the one filled button of the sheet.
          expect(
            find.descendant(
              of: byKey('leave-question'),
              matching: find.byType(FilledButton),
            ),
            findsOneWidget,
          );
          expect(tester.widget(byKey('leave-stay')), isA<FilledButton>());
          await tapButton(tester, 'leave-stay');
          expect(byKey('leave-question'), findsNothing);
          expect(find.byType(MatchScreen), findsOneWidget);
          expect(session.disposed, isFalse);
        }

        await leaveMatch(tester);
        await stay();
        await tester.binding.handlePopRoute();
        await stay();
        session.publish(sessionView(roundEnd(), holders: back));
        await tester.pumpAndSettle();
        await tester.tap(byKey('back-home'));
        await stay();

        await tester.tap(byKey('back-home'));
        await tester.pumpAndSettle();
        expect(
          find.descendant(of: byKey('leave-yes'), matching: find.text(yes)),
          findsOneWidget,
        );
        await tapButton(tester, 'leave-yes');
        expect(find.byType(MatchScreen), findsNothing);
        expect(session.disposed, isTrue);
      });
    }

    testWidgets('no question at the match result and at a table that is '
        'closed or has failed, also with the back button', (tester) async {
      for (final host in [true, false]) {
        await pumpTableMatch(
          tester,
          matchEnd,
          holders: back,
          table: FakeMatchTable(isHost: host),
        );
        await tapButton(tester, 'back-home');
        expect(byKey('home'), findsOneWidget);
        expect(byKey('leave-question'), findsNothing);
      }
      for (final failure in [
        const TableClosed(TableClosedReason.endedByHost),
        const FormatException('a bad snapshot'),
      ]) {
        final session = await pumpTableMatch(
          tester,
          others,
          holders: back,
          table: FakeMatchTable(),
        );
        session.fail(failure);
        await tester.pump();
        await tester.binding.handlePopRoute();
        await tester.pumpAndSettle();
        expect(byKey('leave-question'), findsNothing);
        expect(find.byType(MatchScreen), findsNothing);
      }
    });
  });

  group('E03-REQ-54, OKR-6 the counts on the match result', () {
    testWidgets('the host reads the drops and the rejoins, also 0 and 0, and '
        'the seconds rounded up', (tester) async {
      await pumpTableMatch(
        tester,
        matchEnd,
        holders: back,
        table: FakeMatchTable(isHost: true),
      );
      expect(textOf(tester, 'table-drops'), 'Drops: 0, rejoins: 0');
      expect(byKey('table-seated-after'), findsNothing);

      for (final (time, seconds) in [
        (const Duration(seconds: 38), 38),
        (const Duration(milliseconds: 37001), 38),
      ]) {
        await pumpTableMatch(
          tester,
          matchEnd,
          holders: back,
          table: FakeMatchTable(
            isHost: true,
            drops: 2,
            rejoins: 1,
            seatedAfter: time,
          ),
        );
        expect(textOf(tester, 'table-drops'), 'Drops: 2, rejoins: 1');
        expect(
          textOf(tester, 'table-seated-after'),
          'Table full after $seconds s',
        );
      }
    });

    testWidgets('no such line on a joiner, at a round result and in a solo '
        'match', (tester) async {
      for (final (view, table) in [
        (matchEnd, FakeMatchTable()),
        (roundEnd(), FakeMatchTable(isHost: true)),
        (matchEnd, null),
      ]) {
        await pumpTableMatch(tester, view, holders: back, table: table);
        expect(byKey('table-drops'), findsNothing);
        expect(byKey('table-seated-after'), findsNothing);
      }
    });
  });

  testWidgets('INV-7: the match screen of a table is German on a German '
      'phone', (tester) async {
    const de = Locale('de');
    final table = FakeMatchTable(isHost: true);
    final session = await pumpTableMatch(
      tester,
      others,
      holders: waits,
      table: table,
      locale: de,
    );
    expect(textOf(tester, 'seat-1-waits'), 'wartet');
    expect(textOf(tester, 'table-waits-for'), 'Der Tisch wartet auf Anna.');
    expect(
      textOf(tester, 'table-seat-bot-hint'),
      'Tippe auf den Namen, um einen Bot zu setzen.',
    );
    await tapButton(tester, 'seat-1');
    expect(
      textOf(tester, 'seat-1-away'),
      'Der Platz wartet auf seinen Spieler.',
    );
    expect(find.text('Suche, stark'), findsOneWidget);
    await tapButton(tester, 'stand-in-0');
    session.publish(sessionView(others, holders: standIn));
    await tester.pump();
    expect(labelOf(tester, 'seat-1-name'), 'Bot für Anna, am Zug');
    await leaveMatch(tester);
    expect(find.text('Den Tisch für alle beenden?'), findsOneWidget);
    expect(find.text('Tisch beenden'), findsOneWidget);
    await tester.tap(find.text('Bleiben'));
    await tester.pumpAndSettle();
    table.waitingPlayers = [const TablePlayer(id: 'c', name: 'Carl')];
    session.publish(sessionView(roundEnd(), holders: waits));
    await tester.pumpAndSettle();
    expect(find.text('Bot setzen'), findsOneWidget);
    expect(
      textOf(tester, 'table-player-waits'),
      'Carl wartet auf einen Platz.',
    );
    await tester.tap(find.text('Platz geben'));
    await tester.pumpAndSettle();
    expect(textOf(tester, 'give-seat-title'), 'Welcher Platz für Carl?');
    await tester.tapAt(const Offset(5, 5));
    await tester.pumpAndSettle();
    table.seatedAfter = const Duration(seconds: 38);
    session.publish(sessionView(matchEnd, holders: back));
    await tester.pumpAndSettle();
    expect(textOf(tester, 'table-drops'), 'Abbrüche: 0, zurückgekehrt: 0');
    expect(textOf(tester, 'table-seated-after'), 'Tisch voll nach 38 s');
  });
}

/// The bots of a table at the seats 2 and 3.
const List<SeatHolder> tableBots = [
  BotHolder(BotSpec(botId: 'heuristic', level: 1, seed: 2)),
  BotHolder(BotSpec(botId: 'heuristic', level: 1, seed: 3)),
];

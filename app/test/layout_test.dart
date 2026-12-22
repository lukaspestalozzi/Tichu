import 'package:flutter/rendering.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart' hide Card;
import 'package:tichu_app/match/card_face.dart';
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

void main() {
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
          await tester.tap(find.byKey(const Key('leave-confirm')));
          await tester.pumpAndSettle();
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
      await tester.tap(find.byKey(const Key('leave')));
      await tester.pumpAndSettle();
      expect(tester.takeException(), isNull);
      await tester.tap(find.byKey(const Key('leave-confirm')));
      await tester.pumpAndSettle();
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
      await tester.tap(find.byKey(const Key('leave-confirm')));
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

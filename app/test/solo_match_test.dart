import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart' hide Card;
import 'package:tichu_app/app.dart';
import 'package:tichu_app/app_log.dart';
import 'package:tichu_app/match/card_face.dart';
import 'package:shared_preferences/shared_preferences.dart';
import 'package:tichu_app/match/match_screen.dart';
import 'package:tichu_app/solo.dart';
import 'package:tichu_app/storage.dart';
import 'package:tichu_bots/tichu_bots.dart';
import 'package:tichu_engine/tichu_engine.dart';
import 'package:tichu_table/tichu_table.dart'
    show BotHolder, HumanHolder, LocalGameSession, SessionView;

import 'support.dart';

Finder byKey(String key) => find.byKey(Key(key));

/// The seats that show a play in front of them.
List<int> seatsWithPlay(WidgetTester tester) => [
  for (var seat = 0; seat < seatCount; seat++)
    if (playAtSeat(tester, seat) != null) seat,
];

/// The seat whose move made [next] from [previous], for two views in a
/// row of the phases `playing` and `dragonGift`.
int moverOf(SeatView previous, SeatView next) {
  for (var seat = 0; seat < seatCount; seat++) {
    if (previous.calls[seat] != next.calls[seat]) return seat;
  }
  if (next.trick.length > previous.trick.length) return next.trick.last.seat;
  return previous.turn!;
}

bool isPaced(Phase phase) =>
    phase == Phase.playing || phase == Phase.dragonGift;

void main() {
  testWidgets('E01-REQ-28, E02-REQ-07: "New match" starts a solo match on a '
      'local game session', (tester) async {
    tester.view.physicalSize = phoneSize;
    tester.view.devicePixelRatio = 1;
    addTearDown(tester.view.reset);
    final logged = appLog.lines.length;

    // The app as it starts on a phone: the session of `newSoloSession` and
    // the storage on `shared_preferences`, here with nothing stored.
    SharedPreferences.setMockInitialValues({});
    await tester.pumpWidget(const TichuApp(locale: Locale('en')));
    expect(find.text('Tichu'), findsOneWidget);
    await tester.tap(byKey('new-match'));
    await tester.pumpAndSettle();
    await startMatch(tester);

    expect(find.byType(MatchScreen), findsOneWidget);
    expect(textOf(tester, 'seat-0-name'), 'You');
    for (final seat in [1, 2, 3]) {
      expect(textOf(tester, 'seat-$seat-name'), endsWith('· Bot'));
      expect(textOf(tester, 'seat-$seat-count'), '8 cards');
      expect(
        textOf(tester, 'seat-$seat-information'),
        'sees what a player in this seat sees',
      );
    }
    expect(handCards(tester), hasLength(8));
    expect(textOf(tester, 'score-target'), 'Target $soloTargetPoints');
    expect(textOf(tester, 'prompt'), 'Call Grand Tichu?');
    // The seed of the match is in the log of the app.
    expect(appLog.lines, hasLength(logged + 1));
    expect(appLog.lines.last, contains('solo match: seed '));
  });

  testWidgets('from "New match" through the first moves of the player on '
      'the local game session, with the bot pace (E01-REQ-28 to 32)', (
    tester,
  ) async {
    tester.view.physicalSize = phoneSize;
    tester.view.devicePixelRatio = 1;
    addTearDown(tester.view.reset);

    // The match with the seed 26: after the exchange the bot of seat 1
    // leads, the bots of the seats 2 and 3 follow, and then the player is
    // at turn with the Dragon in the hand.
    const seed = 26;
    final log = <String>[];
    final views = <SessionView>[];
    final times = <DateTime>[];
    late LocalGameSession session;
    void record() {
      views.add(session.view);
      times.add(tester.binding.clock.now());
    }

    await tester.pumpWidget(
      TichuApp(
        locale: const Locale('en'),
        storage: MemoryStorage(),
        newSession: (_, onSnapshot) {
          session = LocalGameSession.solo(
            seed: seed,
            log: log.add,
            onSnapshot: onSnapshot,
          );
          record();
          session.addListener(record);
          return session;
        },
      ),
    );
    await tester.tap(byKey('new-match'));
    await tester.pumpAndSettle();
    await startMatch(tester);

    // E01-REQ-28: seat 0 for the player. The session of this test seats a
    // random bot at each other seat, whatever the level screen says.
    expect(session.seat, 0);
    expect(session.botPace, const Duration(seconds: 1));
    expect(session.view.view.targetPoints, 1000);
    expect(session.view.holders, [
      const HumanHolder(''),
      for (var seat = 1; seat < seatCount; seat++)
        BotHolder(BotSpec(botId: RandomBot.id, seed: seed * 4 + seat)),
    ]);
    // The bots have answered "Grand Tichu?" at once; the screen shows the
    // first 8 cards of the player.
    expect(session.view.view.grandTichuDecided, [false, true, true, true]);
    expect(handCards(tester), [
      '5s',
      '7s',
      '8s',
      '8p',
      '8r',
      'Tr',
      'Ar',
      'Dra',
    ]);

    // The first move of the player: no Grand Tichu. The engine accepts it,
    // and the screen shows the 14 cards of the next view.
    await tester.tap(byKey('grand-tichu-no'));
    await tester.pump();
    expect(session.view.view.phase, Phase.exchange);
    expect(handCards(tester), [
      '2s',
      '3j',
      '3p',
      '5s',
      '6j',
      '6p',
      '7s',
      '8s',
      '8p',
      '8r',
      'Tr',
      'Qr',
      'Ar',
      'Dra',
    ]);
    expect(byKey('rejection'), findsNothing);
    expect(byKey('call-tichu'), findsOneWidget);

    // The exchange: 2s to the left, 3j to the partner, 3p to the right.
    await tapHandCard(tester, '2s');
    await tapHandCard(tester, '3j');
    await tapHandCard(tester, '3p');
    await tester.tap(byKey('give-cards'));
    await tester.pump();
    expect(session.view.view.given, parseCards('3p 3j 2s'));
    // The bots gave their cards at once: the first trick is open.
    expect(session.view.view.phase, Phase.playing);
    expect(session.view.view.received, parseCards('Phx Ks As'));
    expect(handCards(tester), [
      '5s',
      '6j',
      '6p',
      '7s',
      '8s',
      '8p',
      '8r',
      'Tr',
      'Qr',
      'Ks',
      'As',
      'Ar',
      'Phx',
      'Dra',
    ]);
    expect(textOf(tester, 'seat-1-turn'), 'at turn');
    expect(seatsWithPlay(tester), isEmpty);
    // The cards from the exchange are marked until the first play of any
    // seat (E01-REQ-45).
    bool isMarked(String card) => tester
        .widget<CardFace>(
          find.descendant(
            of: byKey('hand-$card'),
            matching: find.byType(CardFace),
          ),
        )
        .marked;
    expect([
      for (final card in handCards(tester))
        if (isMarked(card)) card,
    ], unorderedEquals(['Phx', 'Ks', 'As']));
    expect(tricksButtonText(tester), 'Tricks: 0');

    // E01-REQ-32: 3 bots in a row. Each bot move shows 1 s after the view
    // before it, not earlier.
    final firstTrick = views.length;
    await tester.pump(const Duration(milliseconds: 999));
    expect(views, hasLength(firstTrick));
    expect(seatsWithPlay(tester), isEmpty);
    await tester.pump(const Duration(milliseconds: 1));
    await tester.pump();
    expect(views, hasLength(firstTrick + 1));
    // E01-REQ-42: the play lies in front of its seat, as the top play.
    expect(seatsWithPlay(tester), [1]);
    expect(playAtSeat(tester, 1), [
      for (final card in views.last.view.trick.single.combination.cards)
        '$card',
    ]);
    expect(isTopPlay(tester, 1), isTrue);
    expect(textOf(tester, 'seat-1-count'), '13 cards');
    // E01-REQ-45: the first card of the round is played, and the player
    // still holds all 14 cards: no card is marked.
    expect(handCards(tester), hasLength(14));
    expect(handCards(tester).where(isMarked), isEmpty);

    await tester.pump(const Duration(milliseconds: 999));
    expect(views, hasLength(firstTrick + 1));
    await tester.pump(const Duration(milliseconds: 1));
    await tester.pump();
    expect(views, hasLength(firstTrick + 2));
    expect(seatsWithPlay(tester), [1, 2]);
    expect(isTopPlay(tester, 2), isTrue);
    expect(isTopPlay(tester, 1), isFalse);
    expect(isFadedPlay(tester, 1), isTrue);

    await tester.pump(const Duration(milliseconds: 999));
    expect(views, hasLength(firstTrick + 2));
    expect(seatsWithPlay(tester), [1, 2]);
    await tester.pump(const Duration(milliseconds: 1));
    await tester.pump();
    expect(views, hasLength(firstTrick + 3));
    expect(seatsWithPlay(tester), [1, 2, 3]);
    expect(isTopPlay(tester, 3), isTrue);
    expect(textOf(tester, 'seat-0-turn'), 'at turn');

    // The match waits for the player: no bot moves on.
    await tester.pump(const Duration(seconds: 5));
    expect(views, hasLength(firstTrick + 3));

    // The player plays the Dragon on the King. A move of the player is
    // shown at once.
    final beforePlay = tester.binding.clock.now();
    await tapHandCard(tester, 'Dra');
    await tester.tap(byKey('play'));
    await tester.pump();
    expect(tester.binding.clock.now(), beforePlay);
    expect(views, hasLength(firstTrick + 4));
    expect(handCards(tester), isNot(contains('Dra')));
    expect(handCards(tester), hasLength(13));
    expect(playAtSeat(tester, 0), ['Dra']);
    expect(isTopPlay(tester, 0), isTrue);
    expect(isFadedPlay(tester, 2), isTrue);
    expect(byKey('rejection'), findsNothing);
    // No Tichu call after the first played card.
    expect(byKey('call-tichu'), findsNothing);

    // The 3 bots pass, one in each second. Then the player gives the
    // Dragon trick away.
    for (var i = 0; i < 3; i++) {
      expect(byKey('passed-seat-${i + 1}'), findsNothing);
      await tester.pump(const Duration(seconds: 1));
      await tester.pump();
      if (i < 2) expect(textOf(tester, 'passed-seat-${i + 1}'), 'passed');
    }
    expect(session.view.view.phase, Phase.dragonGift);
    expect(textOf(tester, 'prompt'), 'Who gets the Dragon trick?');
    await tester.tap(byKey('dragon-3'));
    await tester.pump();
    expect(session.view.view.phase, Phase.playing);
    expect(session.view.view.won[3], parseCards('Mah 5j Kj Dra'));
    // The trick is finished: no play lies on the table, the line says who
    // got the trick, and the memory helper counts it (E01-REQ-41 to 43).
    expect(seatsWithPlay(tester), isEmpty);
    expect(session.view.view.tricks, hasLength(1));
    expect(session.view.view.tricks.single.takenBy, 3);
    expect(session.view.view.tricks.single.wonBy, 0);
    expect(textOf(tester, 'after-trick'), 'Dragon trick: You → Left');
    expect(tricksButtonText(tester), 'Tricks: 1');
    // The player leads the next trick.
    expect(textOf(tester, 'seat-0-turn'), 'at turn');

    // A rejected move: the player cannot pass on a lead. The button is
    // off, so the screen offers no illegal pass; an illegal play gets the
    // reason of the engine.
    expect(tester.widget<ButtonStyleButton>(byKey('pass')).enabled, isFalse);
    await tapHandCard(tester, '5s');
    await tapHandCard(tester, '7s');
    await tester.tap(byKey('play'));
    await tester.pump();
    expect(textOf(tester, 'rejection'), 'These cards are not a combination.');
    expect(handCards(tester), hasLength(13));

    // Every view came in order, and each bot move in a trick came at least
    // 1 s after the view before it.
    var pacedBotMoves = 0;
    for (var i = 1; i < views.length; i++) {
      expect(views[i].stateVersion, views[i - 1].stateVersion + 1);
      final previous = views[i - 1].view;
      if (!isPaced(previous.phase)) continue;
      if (moverOf(previous, views[i].view) == 0) continue;
      pacedBotMoves++;
      expect(
        times[i].difference(times[i - 1]),
        greaterThanOrEqualTo(const Duration(seconds: 1)),
        reason: 'view $i',
      );
    }
    expect(pacedBotMoves, 6);
    // No bot fault: the pace is no fault of a bot.
    expect(log, isEmpty);
  });
}

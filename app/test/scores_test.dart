import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart' hide Card;
import 'package:tichu_app/app.dart';
import 'package:tichu_app/bot_levels.dart';
import 'package:tichu_app/solo.dart';
import 'package:tichu_app/storage.dart';
import 'package:tichu_bots/tichu_bots.dart';
import 'package:tichu_engine/tichu_engine.dart';
import 'package:tichu_table/tichu_table.dart';

import 'support.dart';

const _none = [TichuCall.none, TichuCall.none, TichuCall.none, TichuCall.none];

void main() {
  SeatView withRounds(List<FinishedRound> rounds) => seatView(
    hand: '2j 3s',
    turn: 1,
    roundIndex: rounds.length,
    rounds: rounds,
    totals: [
      for (final team in [0, 1])
        rounds.fold(0, (sum, round) => sum + round.score[team]),
    ],
  );

  testWidgets('E05-REQ-40: the scores show the points and the calls of each '
      'finished round, the totals and the target', (tester) async {
    await pumpMatch(
      tester,
      withRounds(const [
        FinishedRound(score: [60, 40], calls: _none, first: 1),
        FinishedRound(
          score: [170, -170],
          calls: [
            TichuCall.tichu,
            TichuCall.grandTichu,
            TichuCall.none,
            TichuCall.none,
          ],
          first: 0,
        ),
      ]),
    );
    await tester.tap(byKey('scores-button'));
    await tester.pumpAndSettle();
    expect(textOf(tester, 'round-1-own'), '60');
    expect(textOf(tester, 'round-1-other'), '40');
    expect(textOf(tester, 'round-2-own'), '170');
    expect(textOf(tester, 'round-2-other'), '\u2212170');
    expect(byKey('round-3-own'), findsNothing);
    expect(
      find.text('You: Tichu made\nRight: Grand Tichu failed'),
      findsOneWidget,
    );
    expect(textOf(tester, 'total-own'), '230');
    expect(textOf(tester, 'total-other'), '\u2212130');
    expect(textOf(tester, 'score-target'), 'Target 1000');
    await tester.tap(byKey('scores-close'));
    await tester.pumpAndSettle();
    expect(byKey('scores-panel'), findsNothing);
  });

  for (final locale in ['en', 'de']) {
    testWidgets('E05-REQ-40: with many rounds the newest one and the totals '
        'are in sight on a small phone with large text ($locale)', (
      tester,
    ) async {
      await tester.runAsync(loadPhoneFont);
      tester.platformDispatcher.textScaleFactorTestValue = 2;
      addTearDown(tester.platformDispatcher.clearTextScaleFactorTestValue);
      await pumpMatch(
        tester,
        withRounds([
          for (var i = 0; i < 25; i++)
            const FinishedRound(
              score: [-100, 200],
              calls: [
                TichuCall.grandTichu,
                TichuCall.tichu,
                TichuCall.grandTichu,
                TichuCall.grandTichu,
              ],
              first: 1,
            ),
        ]),
        size: const Size(568, 320),
        locale: Locale(locale),
      );
      await tester.tap(byKey('scores-button'));
      await tester.pumpAndSettle();
      expect(tester.takeException(), isNull);
      expect(byKey('round-25-own').hitTestable(), findsOneWidget);
      expect(byKey('round-1-own').hitTestable(), findsNothing);
      expect(byKey('total-own').hitTestable(), findsOneWidget);
      await tester.dragUntilVisible(
        byKey('round-1-own').hitTestable(),
        byKey('scores-rounds'),
        const Offset(0, 100),
      );
      expect(tester.takeException(), isNull);
      await tester.tap(byKey('scores-close'));
      await tester.pumpAndSettle();
      // The menu fits too.
      await leaveMatch(tester);
      expect(tester.takeException(), isNull);
      expect(byKey('new-match'), findsOneWidget);
    });
  }

  testWidgets('E05-REQ-43: "Play again" starts a new match with the bots and '
      'the target points of the match that has ended', (tester) async {
    tester.view.physicalSize = phoneSize;
    tester.view.devicePixelRatio = 1;
    addTearDown(tester.view.reset);
    // Not the choice of the level screen: the bots of the match count.
    final holders = botHolders(
      searchBotLevel
          .withLimits(deals: 80, budget: const Duration(seconds: 2))
          .spec(1),
      rulesBotLevel.spec(2),
      randomBotLevel.spec(3),
    );
    final views = [
      sessionView(
        seatView(
          phase: Phase.matchEnd,
          cardCounts: [0, 5, 0, 7],
          finishOrder: [0, 2],
          result: const RoundResult(
            cardPoints: [200, 0],
            callPoints: [0, 0],
            doubleVictory: true,
          ),
          totals: [520, 100],
          targetPoints: 500,
        ),
        holders: holders,
      ),
      sessionView(seatView(hand: 'Mah 2j', turn: 0)),
    ];
    final matches = <NewMatch>[];
    final sessions = <FakeGameSession>[];
    await tester.pumpWidget(
      TichuApp(
        locale: const Locale('en'),
        storage: MemoryStorage(),
        newSession: (match, _) {
          final session = FakeGameSession(views[matches.length]);
          matches.add(match);
          sessions.add(session);
          return session;
        },
      ),
    );
    await tester.tap(byKey('new-match'));
    await tester.pumpAndSettle();
    await startMatch(tester);
    expect(textOf(tester, 'winner'), 'Your team wins the match');

    await tester.tap(byKey('play-again'));
    await tester.pumpAndSettle();
    expect(matches, hasLength(2));
    expect(matches.last.targetPoints, 500);
    for (final seat in [1, 2, 3]) {
      final spec = (holders[seat] as BotHolder).spec;
      expect(matches.last.bots[seat]!.spec(spec.seed), spec);
    }
    // The new match took the place of the old one.
    expect(byKey('result'), findsNothing);
    expect(handCards(tester), ['Mah', '2j']);
    expect(sessions.first.disposed, isTrue);
    expect(sessions.last.disposed, isFalse);
    await leaveMatch(tester);
    expect(byKey('new-match'), findsOneWidget);
    expect(sessions.last.disposed, isTrue);
  });

  test('E05-REQ-43: the level of a bot specification gives the same bot '
      'again', () {
    for (final level in appBotLevels) {
      final spec = level.hasLimits
          ? level
                .withLimits(deals: 80, budget: const Duration(seconds: 2))
                .spec(7)
          : level.spec(7);
      expect(BotLevel.of(spec, appBotLevels).spec(7), spec);
    }
    // A search bot that was saved with no limits keeps none.
    const old = BotSpec(botId: SearchBot.id, level: 2, seed: 7);
    expect(BotLevel.of(old, appBotLevels).spec(7), old);
  });
}
